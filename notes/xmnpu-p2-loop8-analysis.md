# xmnpu P-L2a loop8 根因与有界计数循环可行性分析（纯离线）

> tree: `tree-32da4e82a762abff`；任务：loop8/count-loop 根因分析、有界性/安全性、guard 约束草案。
> 状态：**纯离线分析**；未触设备、未调用 adb/runner、未 push、未改 guard、未改任何冻结 ELF/plan、未生成新 ELF/plan、未 commit。
> **2026-12-24 08:49 后补**：E2（即已登记 S1g）已由 lead 重新批准单窗并真机 **PASS**
> （`artifacts/xmnpu/p2gemm_static/evidence_s1g_20261224_084903/`；全 8 行 16,384 B
> 逐字节一致）。这只说明保留 word8 `d44` 时 A_SETUP 后的 `d02/13 0x6004` 计数读
> 不破坏静态 A/C 通路；**不改变“运行时计数 TMA 循环拒绝、loop8 继续冻结”的结论**。
> **2026-12-24 09:42 后补（E0）**：`notes/xmnpu-p2-loop8-e0.md`（227 行，sha256
> `d91a034d…`，tree-68568ca40b3dca2a）逐条复核了 Q1–Q5：`d44` 必需但精确条件/
> 副作用未解；`d4c/02` 谓词仅推断 `s250!=0`，零值/循环行为未证；`d02/13` 的
> 0/满/异常行为未证；stock copyKernel 有 VMEM 零迭代/计数先例，但 TMA 与
> d02/13 变量集交集为 0，不能外推。结论仍是 **loop8 与任何 TMA 运行时计数循环
> 冻结、未登记**；最小后续为纯 VMEM E1（tree-e567ae9465fb4ded），不触设备。
> 本任务唯一仓库写入：本文件 `notes/xmnpu-p2-loop8-analysis.md`（另在 `/tmp` 做只读解码/统计）。
> 结论：**当前证据下不能把任何运行时计数 TMA 循环登记为设备候选**；`loop8` 继续冻结（offline-only）。替代路线与实验要求见 §6/§7。

## 0. 结论摘要

1. **设备计数循环：拒绝（REJECT_DEVICE_COUNTED_LOOP）。** `loop8`（ELF `940297cf…`、plan `ce79ab0e…`）不能被登记或执行；至少存在四个独立阻断项：
   - word 8 用 `d02/13 0x6004` 替换了 stock unary 的 `d44/02` 早退出/控制词；真机对照（S1c_b、S1f）显示该 `d44` 缺失会使 A 数据通路整体失效（全体 1.0、~38–40 ms），而保留 `d44` 的 S1c_a/S1d/S1h 均 PASS。**loop8 的第一步就破了已验证脚手架**。
   - `loop8` 的循环控制是 copyKernel 骨架（`d02/13` + `d4c/02`），而 stock TMA-in-loop 样本全部使用未解码的 `d00/06`/`d00/13`/`d00/14`/`d00/15`/`d00/13` 等计数/指针形式；686 个 stock kernel 中 TMA 与 `d02/13` 的交集为 0。没有可逐词对齐的 stock TMA 计数循环。
   - ELF 内**没有 zero-trip guard，也没有上界**：`count` 是 slot4 的 u64，`loop8` 无任何条件分支在循环入口前；`count=0` 至少进入一次循环，`d4c/02` 条件语义（s250）与下溢行为未验证，存在死循环/挂死风险；`count>8` 时偏移 `v4/v5` 每轮加 `0x800`，会越出 8 行 A/C 窗口。守卫只能在 plan 层做静态白名单，不能证明 ELF 在任意 inline arg 下的有界性。
   - 循环体内单行 `a00 T=4` / `a20 T=5` + `sync4 low0` + `sync7/sync3 low0` + `602/14` 偏移推进的组合，没有真机证据；已验证的 static8/S1d/S1h 是固定 8 行静态结构，有 row 级 `sync4 low=0x7000`（static8 共 8 次）、预计算的 8 个 T 偏移、8 个数据 vreg，以及末尾一次 `sync7+sync3`。`loop8` 改为每轮单行、同一数据 vreg 复用、T 偏移每轮动态 +0x800、每轮 store 后 `sync7+sync3`，不能由 static8 的 PASS 外推。
2. **有界方案：目前唯一安全的是“无运行时计数循环”的静态展开/多节点方案**（编译期固定 N，逐 N 独立 ELF/plan；或沿用已真机 PASS 的 v5safe static chain N=1..8）。代价是失去运行时可变 count；收益是零死循环、零越界、可精确 pin SHA 与逐词审查。
3. **动态计数循环需要先补齐语义**：至少需要 `d44/02`、`d4c/02`、`d02/13`、`d00` 家族（尤其 copyKernel 早退出前缀里的 `d00/29`/`d00/20`）的完整字段语义与 guard 规则，再经新模板 + 单窗实验；在这些完成前不应生成可执行 ELF。
4. **`loop8` 的 `meta_loop8.json` `guard_contract` 自相矛盾**：其 `forbidden` 写了“d00 family”，但 ELF 实际含 14 个 d0 家族词：2 个 `d02/13`（word 8/53）和 12 个 stock 脚手架 `d00` 词（word 6,12,15,17,18,31,59,65,68,70,71,85）。若按字面执行，loop8 自己都过不了该契约；若只禁“新 d00”，契约需要精确改写为 word 级白名单。

## 1. 输入证据与离线操作

本次调用的关键文件/哈希（sha256）：

| 文件 | 哈希/要点 |
|---|---|
| `artifacts/xmnpu/p2tmaloop_v5/probe_ProbeTmaLoopV5Loop8F32_940297cf2d.elf` | `940297cf2d261b9575e2885687e24d0ed471ef9ef8de44eb92833dc268ce932e`；96 words / 768 B text / 2664 B ELF；1 kernel |
| `artifacts/xmnpu/p2tmaloop_v5/pl2a_v5_loop8.xkg` | `ce79ab0e977a9a2abd9d4062be76eca20b200a2c76628eeaa1491cebe9e376c6` |
| `artifacts/xmnpu/p2tmaloop_v5/v5_loop8.input.bin` | 16384 B，`c5051b1d3febd43d1179d6b66226a6724c5c51a500f6134fff7af68d63e8575b` |
| `artifacts/xmnpu/p2tmaloop_v5/v5_loop8.expected.bin` | 16384 B，`9cdc6611f84cfb772462f2a7f73ddc5243cdb658fe15db9b3e42d7b7db3143a0`（CPU 参考 `x+1.0f`） |
| `tools/xmnpu_guard.py` | `044f5991b828d94922dcdf93ad68d411b9d4bb9d7093afc02a6f2950fceadf06`（本次未改） |
| `tools/xmnpu_p2_tmaloop_v5.py` | `277f4ad3d3b3801971ffb97ec071f6ad57b92c893c2126fdfdcb0e8f81070d40` |
| `tools/xmnpu_p2_tmaloop.py` | `e948167783b09e1aaf979fa0e0fda8d703574242b09e57ad3cd21c15380d3f0a` |
| `notes/xmnpu-p2-tmaloop-v5-safe.md` | `caa76a2baa36f0bd91761c77416720dca713b86bbd5fb51b83cd3b76411bdfa8` |
| `notes/xmnpu-p2-tmaloop-v5.md` | `a9d6bc31086b77cb3f2449344aa171556ea33706967643758ccf656e1fadbc08` |
| `notes/xmnpu-p2-loop-semantics.md` | `ead11c0a819845e6442aab965a157ec3390022bbffb3f700cbcacee4b3bde984` |
| `notes/xmnpu-p2-gemm-static.md` | `42288191240ecb4fe54b082b7e2a5da5852d6e910d8cc125b9c8e015ec0453c2` |
| `notes/xmnpu-isa-ctrl-sync.md` | `4c819ece4471a8995c8393624185124ff9a3f9c33eed38aaa6f9aa57f08ec354` |
| `notes/xmnpu-guard.md` | `552533ae0893bf8d272690d371596eb10ff252b444e6395303a84a92c3feb695` |
| `artifacts/xmnpu/p2tmaloop_v5/index.json` | `5d86ecf271e91f0831246797492c0357f5c208def9cad0575c9e861a966de006` |

只读离线检查（无设备）：
- `tools/mlvenv/bin/python tools/xmnpu_guard.py elf --summary artifacts/xmnpu/p2tmaloop_v5/probe_ProbeTmaLoopV5Loop8F32_940297cf2d.elf` → rc=1，`FAIL (strict=True errors=13 warnings=0 infos=1 waived=0)`。
- `tools/mlvenv/bin/python tools/xmnpu_guard.py plan --summary --elf-root artifacts/xmnpu/p2tmaloop_v5 artifacts/xmnpu/p2tmaloop_v5/pl2a_v5_loop8.xkg` → rc=1，同 13 errors。
- 具体错误：2× `ISA_CTRL_UNVERIFIED`（`d4c/06` 标记，G-03）+ 11× `ISA_SYNC_UNVERIFIED`（`d60/02 b5l=1`，G-04）。这不是说 loop8 结构安全；只是 guard 尚未为它建立模板/白名单。
- 逐词解码、stock 统计与 S1 真机结果均为只读引用/解析（未执行 runner）。
- 回归（纯离线）：`tools/test_xmnpu_p2_tmaloop_v5.py` → 278 passed；`tools/test_xmnpu_p2_tmaloop_v5safe.py` → 1230 passed；`tools/test_xmnpu_guard.py` → 184 tests OK（guard 文件未改）。

## 2. loop8 是什么

`meta_loop8.json`：`mode=counted_loop`，`device_allowed=false`，`offline_only=true`，`rows=8`，`width=512`，3 args：
`tma:a:3:0:512,8,1:512,8,1,1:512,8,1,1`、`tma:c:3:1:…`、`u64:8`；
ABI `sreg=28 vreg=10 dsmem_units=128 control=0x2620 mode=0x18 info=7`，`.k_arg = 000302030403`（A@slot0、C@slot2、count u64@slot4）。

96 words 关键位置：

| word | 内容（解码/字段） | 说明 |
|---|---|---|
| 0–7 | stock unary prologue | 原样复制 |
| **8** | `D02FAF1300006004` (`d02/13`, reg=fa, low=0x6004) | 读 slot4 u64 到 s250；**替换了 stock unary 的 `D44F7F0200000017`（d44/02，target 31）** |
| 9–33 | stock unary A_SETUP（含 d00 脚手架） | 其中 A 描述符/偏移窗口按 8 行几何 |
| 34 | `D4C00F0600000000`（d4c/06 标记） | G-03 未解码 |
| 35–42 | setup：`movi v1=2`、ramp v0、`v4=0`、`v5=0x10000`、`v6=0x800`、`v7=1.0f` | |
| 43 | `a00 b4=00 low=0x04104000 reg=1`，T=4 | 单行 load，T=4→v4 偏移，结果进 v1 |
| 44 | `d60/01 b5l=4 low=0` | load wait（TileIR 体系） |
| 45 | `602/01 … reg=1`，f32 ADD | `v1 += v7`（x+1） |
| 46 | `a20 b4=00 low=0x04105000 reg=1`，T=5 | 单行 store，T=5→v5 偏移 |
| 47–48 | `sync7 low0` + `sync3 low0` | 循环内 store 后 drain；static8 为 row 级 `sync4 low=0x7000`，两处配方不同 |
| 49–50 | `602/14 mode=1`：`v4 += v6`、`v5 += v6` | 偏移各加 0x800 |
| 51–52 | `s12=7`、`s13=7` | copyKernel 尾部样式 |
| 53 | `d02/13 0xc004` | 更新 count |
| 54 | `D4CFAF02000FFFF5`（d4c/02 reg=fa，s20=-11）→ word 43 | 唯一回边；循环入口之前**没有任何条件分支/zero-trip 检查** |
| 55–57 | `sync7 low0`、`sync3 low0`、d4c/06 标记 | |
| 58–60 | cleanup prefix（`s0=0xf7`；`d00/20 r1 low=0x4000`；`s247=1`） | `d00` 未完全解码 |
| 61 | `D44F7F0200000018`（d44/02 reg=f7，s20=+24）→ word 85 | 跳过 C_SETUP，仅作为 stock 脚手架保留 |
| 62–84 | stock unary C_SETUP（含 d00 脚手架与最后的 `f10`/`sync3`） | |
| 85 | `D00F7F21000000F7`（d00/21 清理） | |
| 86 | `D4C0000100000000`（EXIT） | |
| 87–95 | NOP | |

- 14 个 d0 家族词：word 8, 53 是 `d02/13`（循环计数）；word 6,12,15,17,18,31,59,65,68,70,71,85 是 stock 脚手架 `d00` 词（prologue/A_SETUP/C_SETUP/cleanup 原样，不是新循环控制）。因此准确表述是：**loop8 没有新增 d00 计数控制，但它依赖未完整解码的 stock d00 脚手架，并且把仅 VMEM copyKernel 验证过的 `d02/13` 计数机制搬进了 TMA 循环**。
- 循环次数是“内联参数流 word4 的 u64 count”；`plan` 固定 `u64:8`，但 ELF 不限制实际传入值；`d4c/02` 由 s250 驱动，s250 由 `d02/13 0xc004` 更新（流引擎扣减）。

## 3. 真机证据链（S1 系列，来自 `notes/xmnpu-p2-gemm-static.md` §15.2/§15.3/§17）

| 实验 | 结构差异 | 真机结果 | ELF / plan |
|---|---|---|---|
| P-L2a v5 `static8` | stock 8 行几何 + 静态 8 行 + `movi v10=1.0f` + 8×ADD，无循环 | **PASS**（evidence_20261223_132237） | `61bfad37…` / `854c393c…` |
| S1c_a | 与 static8 词体逐词相同（144 词），唯一差异是 k_arg/plan 从 4 参数改为 **3 参数 u64@slot4**；保留 word8 `d44`、8 行 body | **PASS**（3 参数 u64 布局） | `bd45184a…` / `64455650…` |
| S1c_b | 与 static8 同为 4 参数布局、144 词；**仅 word8 由 `d44` 改为 `d02/13 0x6004`** | **FAIL**：all f32=1.0、39.750 ms | `9991c0f1…` / `ec5fbf76…` |
| S1c_c | 4 参数布局；word8 保留 `d44`；20 词自定义 body：2×a00 + wait + MUL/ADD + a20 + wait + sync7/3，仅 1 个 a20；等待在 word47 为 `d60/01 b5l=4 low=0x7000` | **FAIL**：row0 垃圾（rows1..7 未写/未定义） | `9a471c35…` / `be9fe559…` |
| S1d | S1c_c 仅把 word47 `low=0x7000 → 0` | **PASS** row0（2048 B 比较），1.477 ms | `60fba30d…` / `59ce8960…` |
| S1e | S1c_c 仅把 word47 改为 `low=0x1000` | **未执行** | `bfa138b5…` / `68400c3b…` |
| S1f | `static8` 的 word8 `d44` → NOP | **FAIL**：all f32=1.0、37.868 ms | `cecfef5a…` / `4f45f79f…` |
| S1h | S1d 骨架 + 7 个额外 a20 写回 rows1..7，176 words | **PASS** 全 8 行（18:42:41，evidence_s1h_20261223_184241） | `2197820f…` / `4378ad87…` |
| S1g | 保留 static8 `d44`，在 word34 marker 后插入 count 读取（从 word35 起整体 +1，145 词补齐到 160 词；4 参数 slot4/5 为 u32:0×2） | **后补 PASS** 全 8 行 16,384 B（2026-12-24 08:49，evidence_s1g_20261224_084903） | `517223ed…` / `17513d04…` |

推论边界：
- **已证伪**：S1c_b 的“word8 改成 count 读取且不再有 d44”组合不能正确加载 A（all 1.0）。S1f 更直接：同一个已验证 static8（4 参数布局、word8 `d44` 在其他位置）只把 word8 `d44` 改成同长度 NOP 就使全部输出为 1.0、耗时 37.868 ms（A 窗口未填充，疑似等待/超时路径）。因此 **`d44` 不只是“count==0 时跳过”的早退出分支；即使不跳转，它也有必需的副作用/同步语义**（具体语义仍未解码，见 `notes/xmnpu-isa-ctrl-sync.md` G-03 邻域上下文与 `notes/xmnpu-p2-gemm-static.md` §17.3）。
- **后补 S1g 后**：S1g（保留 d44、把 count 读取放到 A_SETUP 后）真机 PASS，全 8 行 `y=x+1` 与 expected 一致；结合 S1c_b 与 S1f，S1c_b 的失败可归因于 word8 `d44` 被替换/缺失，而非 count read 指令本身必然破坏 A 通路。仍**不能**从 S1g 推出 count read 在 A_SETUP 之前无害、非零 count 的行为、以及任何循环/回边/zero-trip 安全性。
- **没有运行**：任何 loop8、任何 count=0 测试、任何 TMA 循环；S1c/S1f 的失败产物已按冻结政策处理，不能复用其配置重试。S1g 是无循环的静态 count-read 隔离探针，已登记并按单窗执行。
- S1h 证明的是“静态多行 TMA 数据流 + 固定 sync 配方”可 PASS，不是“逐行循环复用 T=4/T=5 的 a00/a20 可 PASS”。

## 4. 有界性与安全阻断项

### 4.1 无 zero-trip guard（阻断）
word 8 读 count 后直接进入 A_SETUP 和 setup，循环入口 word 43 前没有任何条件分支（loop8 的条件分支只有 word 54 回边和 word 61 之后的 C 清理早退；`conditional_branches_before_loop=[]`）。
- count=0：至少执行一次 word 43–54 循环体；回边 `d4c/02` 依赖 s250。`d02/13 0xc004` 在 0 时如何更新（下溢回绕/保持/异常）以及 `d4c/02` 的 `reg=0xfa` 条件（是否 `s250!=0`）**均未被验证**。不能假设“0 时直接退出”；当前没有离线语义可证明它不会进入长循环/死循环。真机上直接测试该配置有挂死/重启风险，必须禁止。
- 仅靠 plan 的 `arg=u64:8` 不能保证运行时 count：runner 从 plan 取 inline 参数，若允许其他 plan/参数，0 或其他值可进入同一 ELF；guard 必须 pin plan 并做静态语义检查，而不能只 pin ELF SHA。

### 4.2 无上界（阻断）
ELF 内没有比较/夹紧/上界指令；循环每个迭代 `v4 += 0x800`、`v5 += 0x800`（`0x800 = 512×4 B` 行 stride），`d02/13` 只递减流计数。
- 物理窗口：A 16 KiB = 8 行（offset 0x0000..0x3FFF），C 16 KiB = 8 行（0x10000..0x13FFF）。第 8 次迭代末 v4=0x3C00?（见 note：每轮更新在尾部；第 8 次进入时 v4=0x3800），第 9 次进入时 v4=0x4000/v5=0x14000，越出窗口。若 count>8，a00/a20 以越界 T 值执行，属于未定义 TMA 访问。
- 如果未来要允许 count∈[1,8]，必须把运行时可传入值锁定在 8 行窗口；但这只能由 guard/plan 的白名单保证，ELF 本身仍不设防。

### 4.3 `count<8` 的语义问题（输出完整性）
plan 里 C 的 TMA 描述符是 8 行 box（`P3=512,8,1`），`C_SETUP`/末尾 `f10` 会写整个 8 行 C 窗口。若循环只跑 count<8，未写到的 C 行来自未初始化 SMEM/上轮残留；输出 16384 B 中会有未定义字节。当前没有“未处理行清零/padding”约定或 store 掩码。
- 因此“同一 8-row ELF + 动态 count=1..7”即使循环本身安全，也需要明确输出契约（不完整行的值）及 guard/CPU 参考验证；v5 `loop8` 只定义 count=8 的 `x+1` 参考。按 count 变化而改变 box 行数则必须按 N 生成不同描述符/ELF，等价于静态 N 变体。

### 4.4 循环内 TMA 数据流/sync 配方未验证（高风险）
- `loop8` 循环体每次只做 1 个 `a00`（T=4，v4 偏移）和 1 个 `a20`（T=5，v5 偏移），并在每次迭代末尾 `sync7 low0` + `sync3 low0`；每轮只有一次 `sync4 b5l=4 low=0`（load 后）和一次 store 后的 `sync7+sync3`。而真机 PASS 的 static8 是 8×a00 + 共 8 次 `sync4 b5l=4 low=0x7000`（一次在 load 批后、其余在行间/store 前）+ 8×a20 + 末尾一次 `sync7+sync3`；S1d/S1h 走静态多行结构，sync 配方同属已 PASS 的 static8 家族。
- 旧 `tma_loop_v1` 的 guard 模板（`tools/xmnpu_p2_tmaloop.py:67-102`）要求的循环体配方是：A load (`a00`)、load wait (`d60/01 b5l=4`)、ALU、store (`a20`，配 `d60/01 b5l=1` store-ready)、`SYNC7+SYNC3` 循环末 drain；该模板的旧候选未获得 device PASS，且 v3a/v4 的 loop 变体均已冻结 FAIL（见 `notes/xmnpu-p2-tmaloop-v5-safe.md` 历史与本表）。`loop8` 与它也不是逐词一致：`loop8` 没有 store-ready `d60/01 b5l=1`，却把 `sync7+sync3` 放进了每一轮。
- `a00`/`a20` 的 T 字段是“偏移 vreg 选择器”，不是行号；stock unary 用固定数据 vreg（v1..v8）/多个 offset vreg 完成 8 行批处理；loop8 改为单 vreg 逐轮复用 + T 指向可变偏移。该数据流从未有真机证据；v4 的 T=4/T=5 单行 loop 变体已冻结 FAIL（其失败因子不止一个，不能单归因于 T，但也不能作为 loop8 的安全证据）。
- `d4c/06` 标记（word 34/57）和 `d60/02 b5l=1` 的精确作用域仍是 G-03/G-04 未决项（`notes/xmnpu-isa-ctrl-sync.md` §3.2/§5）；guard strict 对 loop8 的 13 errors 正是这些未验证 syn/ctrl 词，而非纯格式问题。

### 4.5 `d00`/`d02` 语义边界
- 语料统计（`notes/xmnpu-p2-loop-semantics.md` §2）：686 stock kernels 中 TMA 与 `d02/13` 交集 0；stock TMA 循环使用 `d00/06/13/14/15/1b` 计数/指针（rotate90KernelFloat word 272–279 用 `d00/06` + `d00/13`；SoftmaxFP16 用 `d00/06` + `d00/15`；SoftmaxFP32 用 `d00/06` + `d00/15`；concatFloat_TMA_thread 用 `d00/06` + `d00/14` + `d00/06`）。
- copyKernel 的 zero-trip/早退出由 8-word 前缀完成，其中包含 `d00/29`、`d00/20`、`s247=6`、`d44/02`（word 9–15）；其中 `d00` 具体语义未解（`notes/xmnpu-isa-ctrl-sync.md` §2、§3.2；`notes/xmnpu-p2-loop-semantics.md` §1/§2）。把该前缀照搬到 TMA 循环还需验证 sreg/描述符/流水资源兼容性，且不能自行改编码。
- 目前 guard 只有 `counted_loop_v1`（VMEM copy/fill，`_tp_check_counted_loop` 固定 15-word 前缀 + 7-word 尾 + 3/5-word VMEM body）和 `tma_pointwise_v1`（无循环）；没有“TMA + 计数循环”的已注册模板。`TMA_LOOP_V1`（guard 6078–6370）是失败候选的 exact-SHA 64-word 取证契约（ELF `3bc935fe…`），不是通用 TMA 循环模板。

## 5. 根因判断（证据 vs 假设）

- **已证（真机）**：删除/替换 word8 `d44` 会导致 A 加载失败（S1c_b 为组合改动；S1f 在 static8 上仅把 `d44` 改为 NOP 即 FAIL）；保留 `d44` 的静态 TMA 探针 S1c_a/S1d/S1h PASS；S1d 仅把 `S1c_c` 的 2×a00 后 load-wait `low=0x7000 → 0` 即从 FAIL 变 PASS（load-wait low 与 2×a00 批匹配关系已证）。
- **已证（静态/guard）**：loop8 无 zero-trip/无上界；与 stock TMA 循环控制不同源；未登记，strict 13 errors；`count=0` 会在入口后先执行 body；偏移按 0x800 无界推进。
- **合理假设（未直接证明）**：`d44/02` 除了“条件分支”还有必需的顺序/握手/同步副作用（S1f 中 NOP 化立即破坏 A 路径，无法仅用“分支不跳转”解释）；S1c_b 的失败至少部分来自该缺失，`d02/13` 读取本身是否破坏 A 通路还需 S1g 验证。`d4c/02` 条件严格等价于 `s250 != 0` 只是笔记/反汇编推断，guard 未验证；`d02/13` 的流引擎扣减在 TMA 参数布局下未验证。
- **未知/不能编造**：`d44/02` 精确条件与副作用；`d4c/02` 精确条件与循环终止语义；`d02/13` 0 值/异常语义；`d00/06/13/14/15/20/21/29` 精确字段与状态副作用；TMA 循环中 a00/a20 逐迭代偏移/寄存器复用的合法性；循环末 sync 的精确作用域；`count=0` 是否死循环（不得真机试）。

## 6. Guard 约束草案与最小风险候选

> 以下仅为**草案/审查请求**，未改 `tools/xmnpu_guard.py`，也未生成任何新 ELF/plan。供 lead/kc-guard 评审。

### 6.1 若未来仍要支持“运行时计数 TMA 循环”，建议的新模板 `tma_loop_bounded_v1` 约束

1. **exact artifact pin（硬要求）**：仅接受白名单 ELF SHA256 + 预先登记 plan SHA256 + input/expected SHA；拒绝未登记 ELF、loop8 现 ELF `940297cf…`、任何 plan 重新组合；`plan --elf-root` 不得用 plan-SHA waiver 掩盖未登记 ELF 的检查（参考 guard 现有 v5safe 处理）。
2. **count 的静态边界**：
   - 只接受 plan 中 `count` 为 slot4 的字面量 `u64`，值∈{1..8}；**拒绝 count=0、count>8、count 非字面量、u64 高字非零、slot4 为 u32+dummy**（`notes/xmnpu-p2-loop-semantics.md`: slot8 变体曾导致 StreamSync=14）。
   - 但如果要支持运行时变化，**必须另有 ELF 内 zero-trip guard 的证据**；仅有 plan 白名单不足以作为 ELF 安全证明，建议在模板中明确要求“入口前必须有经验证的 count==0 条件退出路径”，且在 E1/E2 前不得注册可执行模板。
   - plan：仅 `buf` 与节点固定（2 TMA args + count + 其余固定），禁止 alias/in-place、额外节点/描述符、`count` 被 runner 其他入口覆盖；输出 buffer 16384 B 全量定义。
3. **逐词固定脚手架与取词规则**：
   - ABI/参数/描述符：固定 2 TMA 描述符（A slot0、C slot2）+ count u64@slot4；`k_arg` 与 plan 参数顺序固定；dsmem units=128；P3 行数必须等于输出 box 行数。
   - 保留 word0–7 与 word8 `d44/02`（其精确字面量与目标 pin 死；在新证据前禁止改为 count read/NOP）。
   - 若允许循环，仅允许在**单独批准的插入点**读取 count；新插入/修改的每个 word 必须被 guard 逐词匹配（不是通用 opcode 允许），禁止新 d00 编码、禁止 `d02/06`、`d54`、额外 `d4c/06`、`f00` 等；stock d00 脚手架只允许固定字面量列表。
   - 循环：入口/尾部/回边目标固定；`d02/13 0x6004/0xc004`、`d4c/02` 仅允许 exact canonical words 与目标；回边仅回到循环入口；要求有 count 边界检查/zero-trip（先证明语义，再入模板）；循环体仅允许白名单指令序列（a00/a20 + ALU + sync）；禁止多 pass/多 TMA/box>512/动态改变 box 行数。
   - sync：仅允许已验证配方，逐 (b4,b5l,low) 匹配；禁止“额外 sync 保守化”作为免检理由；任何未验证 G-03/G-04 词（`d4c/06`、`d60/02 b5l=1` 等）必须要么按证据解码入册，要么保持拒绝（不可只靠 waived policy 放宽）。
   - 数据流：`a00`/`a20` 的 T、reg、偏移 vreg 初始化/推进顺序、每轮 store/load 同步顺序、offset 上限（<=0x3800 进入最后一轮）必须逐字段校验；在真机证明逐迭代复用前，模板不得声称支持。
4. **负例测试**：count=0/9、slot4 非 u64、slot8 变体、额外节点/描述符、loop8 ELF 原样、改 word8、删/加 sync、改 T/reg/offset、masked-plan-waiver 绕过等必须 FAIL 并有 guard 测试（可参考 guard 现有 negative-case 风格）。正向测试仅用于登记后的 exact SHA。
5. **执行政策**：登记为 `device NOT RUN`；每个 SHA 只允许一个 lead 批准窗口；窗口前 guard strict PASS；失败冻结配方、不重试；不得把 loop8 从 offline-only 提升。

### 6.2 最小风险候选（推荐，不在本任务生成）

**静态展开，不做运行时计数循环。** 对 N∈1..8 各生成一个“无回边、无计数读取、无 d44 改动”的静态 N 行 TMA kernel：从已真机 PASS 的 static8/S1h 骨架裁剪/展开，按 N 行设置固定 A/C box 与 8-row/等价的已验证数据流；每个 N 独立 ELF SHA + plan SHA，CPU 参考/字节比较/guard 逐词契约齐全。优点：
- 无循环 → 不存在 count=0 死循环、count>8 越界、循环终止语义未知；
- 可逐词对照已验证 static8/S1h（仅行数裁剪），风险集中在静态数据流/descriptor setup；
- 与 v5safe `chainN`（已 PASS，N 个静态 8-row 节点串联，逐节点 +1.0）在“无运行时循环、编译期固定 N、逐 SHA pin、单窗”上同哲学；注意两者语义不同，**不能把 chainN 当作 loop8 的运行时替代品**。
- 代价：N/行数变化需新 ELF/plan；不能由一个 ELF 接受运行时 count。若需要大 shape，可按 v5safe 的多节点链 + 分块生成，仍无设备循环。

最小增量建议（若只需“8 行有界保证”）：直接用已注册/已 PASS 的 static8（8 行、无 loop）作为默认；只有确需 N<8 时再生成独立的静态 N 行候选，并在 lead 批准前只做离线检查。**不建议**为了运行时 count 去修补 loop8。

## 7. 所需实验（均未执行；设备需 lead 另行批准）

按风险从低到高、且必须先离线后单窗：

1. **E0（纯离线，先做）**：对 `d44/02`、`d4c/02`、`d02/13`、`d00/06/13/14/15/20/21/29` 做字段/CFG/状态机级解码，更新 `notes/xmnpu-isa-ctrl-sync.md`/`notes/xmnpu-p2-loop-semantics.md`，并在 guard 中登记精确 word 形状（不是只加 SHA waiver）。需先回答：`d44` 的副作用是什么？`d4c reg=fa` 的精确条件？`d02/13` 在 0/满/异常时行为？
2. **E1（VMEM 单窗，先验证 zero-trip 语义）**：复用 stock copyKernel 的早退出链（15-word prefix，含 `d00`/`s247=6`/`d44`）+ 有界 count，跑 count=0、1、2 的极小 VMEM 探针；只用来验证“d44 链是否确实使 count=0 安全退出、count=N 迭代 N 次”。stock copyKernel 的该早退出前缀有先例；但计数 0 仍需 guard 模板和 lead 批准，单次、timeout、健康检查、失败冻结。**切勿**在 TMA 上做 count=0 探索。
3. **E2（保留 d44 的 count 读取隔离）**：**已完成（S1g 真机 PASS，2026-12-24 08:49）**：保留 word8 d44，在 A_SETUP 后插入 `d02/13 0x6004`、不建循环的静态 8-row 探针，全 8 行 16,384 B 一致；证明该位置 count read 不破坏 A/C 静态通路（不等于循环/zero-trip/非零 count 安全）。
4. **E3（TMA bounded loop，最后才考虑）**：只有在 E0/E1 全部 PASS（E2 已完成）、新 guard 模板登记后，才构造“保留 d44 + 已证 zero-trip + count 上界/偏移上限 + verified sync”的最小 TMA 循环探针（先 count=1，再 count=8；任何情况下不在未证明前跑 count=0）；仍按 SHA 冻结、单窗、lead 批准。loop8 原 ELF 不参与任何阶段（已冻结失败，不可重用）。
5. **E4（配套语义）**：G-03 `d44/04`/`d4c/06` 与 G-04 sync 作用域探针；逐迭代 a00/a20（T 指向可变偏移 vreg、单 data vreg 复用）的真机行为；否则模板只能继续把这些词列为拒绝项/waiver，无法宣称完整语义。

验收/冻结政策建议：每个新探针一个独立 SHA，一次窗口只跑一次，带锁、timeout 30、运行前后 health（boot_id/uptime/uid）、清理并保留 evidence；任何异常/超时/错误输出立即停止，不重试、不换参数重跑，配方冻结并离线分析（沿用 S1c_b/S1f 与 v2a/v3a 冻结先例）。由 lead 决定是否批准窗口；本任务不申请设备窗口。

## 8. 风险清单

1. **设备挂死/重启风险**：count=0 在 ELF 内无保护、循环体已执行前无分支；TMA 越界、d4c 永不满足可能导致长循环/超时；严禁真机试 loop8 或 count=0 TMA。
2. **A 数据通路破坏**：word8 d44 被替换已被 S1c_b/S1f 证实致命；在未理解 d44 副作用前任何“换掉它”的方案都高风险。
3. **跨配方失配**：copyKernel 的 d02/13+d4c/02 计数机制（VMEM）与 stock TMA 循环的 d00 计数/指针机制不同；跨用可能引入 StreamSync/StreamSync=14 类错误（历史 slot 变体已出现）。
4. **TMA 循环体未验证**：循环内单行 a00/a20、T=偏移 vreg、vreg 复用、sync4 low0 与 sync7/3 的组合、偏移推进，均无真机证据。
5. **输出语义缺口**：8-row C box 在 count<8 时写未初始化行，16384 B 输出不全定义；若只比较部分输出，需明确契约，否则 false PASS/对比噪声。
6. **guard 覆盖缺口**：现有 `REVIEWED_P1_ELF_SHA256` waiver 会掩盖 policy-only ISA 未验证项（G-03/G-04），plan-SHA waiver 可能掩盖未注册 ELF；必须 exact pin + 结构检查 + 模板负例测试，不能只加 SHA。
7. **文档/契约不一致**：`meta_loop8.json` 的 guard_contract 写“forbid d00 family”，但 ELF 本身含 12 个 stock d00 词 + 2 个 d02/13；未来模板需写 word 级白名单（哪些 stock d00 允许、哪些新 d00 禁止）。
8. **静态替代的局限**：静态 N 行需为每个 N 生成/登记/验证 ELF+plan；不能由一份 ELF 运行任意 N；v5safe chain 的语义是逐节点重复 `+1.0`，不是“按 count 处理 N 行”，不能混用。

## 9. 下一步（建议给 lead）

- 接受 §6.2 路线：默认使用已 PASS 的 static8；若需要 N<8 静态变体，另立任务生成并做逐词 diff/guard/CPU 校验后再申请窗口。
- 将 §6.1 作为 guard review 输入；先做 E0（纯离线语义补齐）与 E1（VMEM zero-trip 小窗）后再讨论 TMA 循环模板；loop8 继续 offline-only，不登记、不执行。
- 需要 lead 决策的事项：(a) 是否接受“静态 N 变体”替代运行时计数循环；(b) 是否批准 E1（VMEM zero-trip）设备小窗（需另定 SHA/契约/窗口；E2/S1g 已于 2026-12-24 后补 PASS）；(c) count<8 输出契约如何定义（未写行是否要求清零/忽略）。

## 10. 未决问题 / 证据缺口

- `d44/02` 条件的精确含义与副作用（S1f 表明不仅是分支）；`d44/04`、`d4c/06`（G-03）语义。
- `d4c/02 reg=fa` 条件与回跳计数行为；`d02/13` 在 count=0/异常流下的行为；TMA ABI 下 slot4 u64 与流引擎的绑定约束。
- `d00` 家族（`d00/06/13/14/15/1b/20/21/29` 等）精确语义与状态；copyKernel prefix 能否原样移植到 TMA 而不破坏 descriptor/pipeline。
- TMA 循环体中逐迭代 a00/a20、T=可变偏移 vreg、单 vreg 复用、偏移推进与 sync 配方的真机行为。
- count<8 时 C 输出（8-row box 未写行）的确定性与输出契约。
- 所有这些都需新 guard 模板/负例测试与 lead 批准的单窗实验；当前无设备 PASS 证据支持 TMA 运行时计数循环。

## 11. 相关文件/行号索引

- `notes/xmnpu-p2-tmaloop-v5-safe.md:10-27`（loop8 拒绝结论、4 条 findings）、`:248-343`（chain 作为编译期替代、v5safe review 与单窗约束）。
- `notes/xmnpu-p2-tmaloop-v5.md:86-145`（loop8 与 stock TMA loop 逐字段差异表）、`:197-215`（loop8 96 words/guard FAIL）、`:246-253`（pins）。
- `notes/xmnpu-p2-gemm-static.md` §15.2/§15.3/§17（S1c_a/b/c/S1d/S1e/S1f/S1g/S1h 表；d44、sync low、load-wait、offset/T 字段解释、真机耗时与 SHA）。
- `notes/xmnpu-p2-loop-semantics.md:13-40`（copyKernel 计数骨架、slot4 约束、d00/d02/d4c 语义边界）、`:70-78`（alu_loop_probe 与未决问题）。
- `notes/xmnpu-isa-ctrl-sync.md:28-29,52,59,75-99,153,208,221-229`（分支/标记/sync 语料统计、G-03/G-04、探针建议）。
- `tools/xmnpu_p2_tmaloop.py:67-102`（旧 `TMA_LOOP_CONTRACT`，仅作历史草案）。
- `tools/xmnpu_guard.py:763-790`（static8 已登记/v5safe 登记/loop8 未登记注释）、`:1380-1407`（plan 白名单与 loop8 未入册）、`:4151,4208-4218`（counted_loop_v1/tma_pointwise_v1 模板）、`:6078-6370`（TMA_LOOP_V1 失败候选 exact 契约）。
- `artifacts/xmnpu/p2tmaloop_v5/meta_loop8.json`（loop8 元数据/契约；注意 §0.4 指出的 d00 字面矛盾）。
- `artifacts/xmnpu/p2tmaloop_v5/index.json`（loop8 记录与 pins）。
