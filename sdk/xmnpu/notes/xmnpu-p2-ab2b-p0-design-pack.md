# P2 AB2b P0-A/B/C 实现级设计包（主机只读离线；不改代码/不触设备/不 push）

> **2026-12-29 更正注（Q105/Q110/Q111，R139 集成）**：本笔记含历史阶段判断；其中“M8N 生产默认/安全默认/推荐 M8N 生产化”等表述以 Q105/Q110 为准更正为：M8N 为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI，非当前生产默认）；通用 GEMM 默认仍 **Route A**。AB2b 全解/P0-B2' 未验证；Gate M2 未达成不变。

> 日期 2026-12-29（修订：对齐 Q88 `505f8d7`）；执行：beam-ab2b-p0-design。基线 main `96e31f1`（R130），分支 `beam/p2-ab2b-p0-design-pack`。仅新增本笔记；不触设备/不改代码/不 push。证据级别：[L2 静态直证]/[推断]/[猜测]/[待 Q89/探针]。

## 0. 锚定安全值、固定几何与 Q88 对齐事实

- 已证安全值：A f00=`0x1b010`、B f00=`0x10`、C f10=`0x1006`、B 窗 `0x8000`（B8/M8N 单窗 PASS）。
- 固定几何：A box1 `[0,0x800)`、B box8 `[0x8000,0xC000)`、C box1 `[0x4000,0x4800)`、shared `0x20000`、dispatch=1、K=8、M=1、N=512、f32；复用 B8 ELF 192 词 SHA `2c789098…`（仅字段/窗不变时）。
- Q88 [L2] 对齐：libxnnl/libxnumd strip 后经 `.gnu_debugdata` LZMA 恢复符号；模板仅在 libxnnl（libxnumd 无模板字）；DemoAdd 3-desc blob 112 词：A f00 `0x1b010`@w34、B win `0x2000`@w48+f00 `0x10`@w49、C win `0x4000`@w94+f10 `0x1006`@w95，C_SETUP=23 词；stock unary C_SETUP=24 词/f10=`0x100c`/win `0x10000`。f10 bits3:1：demoC=3 vs stockC=6，其余位同（0,1,0）→ **f10 bits3:1 疑为 C_SETUP 模式（3=3-desc，6=2-desc），不是 box 行数** [推断，强]。`f00B=0x10` 全库仅 1 次；B win `0x8000` 全库 0 命中 → B box8/窗由运行时 `populateTmaDescription`/`tmaConfig`/`tmaInit` 按 tensor box 生成/修补 [推断]。Q55“低字段≠box 行数”被静态模板确认。窗口字高 16 位疑角色/基址、低 32 位疑窗口 base/size，切分仍 [推断]。Q89 正在做函数级数据流解码（populateTmaDescription/tmaConfig），可缩减/跳过探针。

## 1. P0-A：f00/f10 受控差分（单变量，锚定安全值）

| # | 变更（仅此字段） | 新值 | 候选假设 H | 预期结果 | 判别方式 | 风险/越界 |
|---|---|---|---|---|---|---|
| V1 | B f00 高位 `0x00→0x1b` | `0x1b010` | H1：bits17:16/15:12 编码角色/类型 | row0 不变→高位无关；NaN/0/故障→角色关键 | rc/长度/NaN/Inf + row0 SHA + 健康 | 中；几何/窗不变 |
| V2 | C f10 `0x1006→0x100c` | `0x100c` | bits3:1 为 C_SETUP 模式 3→6（Q88）；可能切到 2-desc setup 语义 | row0 不变→模式可互换；NaN/0/故障→模式关键 | 同上 + rows1..7 是否被写 | 中-高；ELF C 侧 setup 变 |
| V3 | A f00 `0x1b010→0x10` | `0x10` | H1 反向 | 正常→A 高位非关键；故障/NaN→关键 | 同 V1 | 中 |
| V4 | C f10 `0x1006→0x1a00e` | `0x1a00e` | gather 角色/触发整字段迁移 | row0 不变→可迁移；NaN/0/故障→不可迁移 | 同 V2 | 中-高 |

- 每变体新 ELF/SHA/合同（字段为 ELF 立即数）；plan 几何不变。V2 依据 Q88 为“setup 模式切换”探针，不再是盲猜。
- 禁止：全 32-bit 扫描、多 bit 同时变化、随机组合；V1-V4 外新增变体需 Q88/Q89 或用户批准。

## 2. P0-B：C box2 最小实现级规格（plan-only，无新 ELF）

- **ELF 是否需新**：否。C f10(`0x1006`)与窗口 base(`0x4000`)均为 ELF 立即数（Q88 [L2]），box 行数由 **plan P3[1]** 承载（Q55 [L1]）；C box2 仅改 plan C TMA 几何 `512,1,1:512,8,1,1:512,1,1,1` → `512,2,1:512,8,1,1:512,2,1,1`，A/B 不变；窗口 base 仍 `0x4000`（ELF 不动），硬件按 P3[1]×P3[0]×4 扩展范围 [推断]。
- 合同：`tma_probe_ab2b_p0b_cbox2_f32_plan`，引用 **同一 ELF SHA `2c789098…`**（B8）；marker `P2-AB2b-P0B`；新增 8 个 non-waivable 码 `PLAN_AB2B_P0B_*`（SHA/ELF_SHA/ARGS/TMA/U32/BUFFER/LAUNCH/LAYOUT）；waiver 仍 18。
- Guard 检查：plan 精确文本（C TMA 行 rows=2）、A/B/C 几何、窗口 ELF 值不变（C `0x4000`、B `0x8000`、A `0x0`）、buffer/subbuf/launch/args、ELF SHA 等于 B8；rows1..7 不在合同比较范围（记录为未写/零）。
- 测试/负例：plan 精确文本与负向扰动、旧合同不变、ELF 替换拒绝、篡改 plan SHA/rows、窗口值篡改、NaN/Inf、长度不符、boot_id 变化、缺 `.devlock`。
- 比较范围：row0 2048B SHA 精确匹配；rows1..7 期望全零（若 C_SETUP 仍 box1）；若 row1 出现非零且匹配 box2 oracle，则说明 C_SETUP 支持 box2 [待探针]。失败判定：rc≠0/超时→C_SETUP 不支持 box2 或窗口非法；row0 不匹配→f10/plan 不一致；rows1..7 非零→写入超预期（合同需修订）。
- 不得盲改 C_SETUP/f10；失败且指向 C_SETUP 时停，等 Q88/Q89 或样本。

## 3. P0-C：B 窗口基址（0x2000/0x4000/0x8000）

- base 变化触及 ELF 立即数（winB word48 + `movi_v(2,base+k*0x800)`）→ **每 base 一个新 ELF/SHA/合同**（3 个），plan B TMA 几何不变；marker `P2-AB2b-P0C`，8 码/合同。
- 窗口语义：base=0x2000 → B `[0x2000,0x6000)`（与 C `[0x4000,0x4800)` 重叠，高风险）；base=0x4000 → B `[0x4000,0x8000)`（与 C 完全重叠，最高风险）；base=0x8000 → 已证安全对照。H3 成立则行映射不变、row0 bit-exact；故障/OOB/行错→窗口有硬约束或 base 参与映射 [待探针]。
- 比较范围：row0 2048B；风险：OOB/重叠/与 P0-B 冲突。base 0x2000/0x4000 变体高风险，建议仅在 Q89 未解出窗口生成规则时执行；Q89 解出可缩减/跳过。

## 4. 实现与审批清单

- ds 任务/文件：生成器 `tools/xmnpu_p2_tma_probe_ab2b.py`（或新 `..._p0a/p0b/p0c/p0d.py`）+ runner `..._run.py`；合同/校验新增段于 `tools/xmnpu_guard.py`；测试 `tools/test_xmnpu_p2_tma_probe_*.py`。
- 新 ELF/SHA：P0-A 4 个 + P0-C 3 个 + P0-D 1 个（K=2）；P0-B 复用 B8 ELF（仅 plan 新 SHA）。
- runner 单窗命令（占位时间戳，本轮不执行）：`..._run.py --check`、`... --dry-run --timestamp 20261230_120000`、`... --run --confirm-window`（需 lead 明确批准）。
- 主机 preflight/测试/负例：`--emit` 两次 SHA 一致；`--check` rc=0；guard strict `errors=0 waived=18`；`--no-waiver` FAIL 18；单测覆盖几何/plan 负例、输入/oracle、ELF 词表、slots、旧合同不变、篡改拒绝。
- lead 审批点：每个 `--run --confirm-window` 前；任何新 ELF/SHA/waiver 条目前；C_SETUP 变更前；变体组合前。
- **推荐顺序（修订后）**：
  1. P0-B C box2（plan-only，最低成本，无 ELF 变化）；
  2. P0-D W4b-lite（K=2，in-bounds，机制探针）；
  3. P0-A V1/V3（角色高位，几何/窗不变，无重叠）；
  4. P0-A V2（setup 模式 3→6，中-高风险）；
  5. 仅当 Q89 未解出且需要时：P0-C base 0x2000/0x4000 + P0-A V4（高风险/重叠）。
  - 理由：先低成本/低风险（plan-only、in-bounds）获取 C_SETUP 与机制信息；角色高位在无重叠几何下可安全测试；setup 模式切换与重叠变体风险更高，延后并可被 Q89 缩减。Q88 已把 V2 从盲猜转为有依据的 setup 模式探针，但仍需单窗验证。
- 依赖/并发：P0-D 独立可并行离线；P0-B 与 P0-C 共享几何必须串行；设备窗全局串行；Q89 可在任意点插入并缩减 P0-C/P0-A V4。P0-D W4b-lite（ds 实现中）不阻塞 P0-B。
- 单窗总数：P0-B 1 + P0-D 1 + P0-A 4 + P0-C 3 = 9（不含 M8N 已完成）；失败即停，不重试/不切变体。

## 5. 判据闭环、决策树与停止条件

- U1 f00/f10：P0-A + Q88/Q89 → 可审计 bitfield 表 + ≥2 几何/角色样本；未解码时 M8N 仅作探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）。
- U2 C box>1/C_SETUP：P0-B → C box8 全 8 行或 rows1..7 明确定义为未写/零 + 独立 guard 合同。
- U3 B 窗口：P0-C → base 变化不改行映射（或揭示硬约束）。
- U5 偏移施加位置：P0-D → 机制判别。
- U6 FMA：M8N oracle + K≥2 哨兵（可并入 P0-D）。
- 仍需权威/厂商库解码：f00/f10 精确 bit 语义、3-desc C box>1 的 C_SETUP/f10、窗口字 base/size/role 切分、dispatch×B 交互、K>8/split-K、通用 GEMM。
- 最短判别树（≤2–3 轮）：
  1. 离线：本笔记 + guard 只读清单 + Q88/Q89 状态；Q89 解出则缩减 P0-C/P0-A V4。
  2. 设备轮 1：P0-B C box2；PASS→升 box4/8，FAIL→停，等 C_SETUP/f10 解码或样本。
  3. 设备轮 2：P0-D W4b-lite；PASS→机制 H1 成立，FAIL→停并离线分析。
  4. 设备轮 3：P0-A V1→V4 逐窗；任一异常即停。
- 必须停止并等用户决策：盲扫边界被突破；安全风险/OOB/挂起；C_SETUP 无依据需修改；连续 ≥2 次异常；设备健康/boot_id 变化；需修改 guard SHA/阈值/waiver/合同；P0-C 与 P0-B 窗口冲突无法协调；Q89 给出与探针冲突的结论。

---
_本笔记仅设计，未触设备、未改代码、未 push。_
---

## Q90 后安全重排（修订 2026-12-29；依据 Q90 `2be7ad2` + Q89 `ea5fb7c`；P0-B `e6aa867`/`a3bae01`、W4b `97b3b39`/`0566b9d`）

### 1. Q90 后风险重评
- 窗口低 32 位降为 [待证/推断]；两种解释并存：(A) 低 32=基址 & size 独立固定（C box1 窗 [0x4000,0x4800) size=0x800）；(B) 低 32=基址 & size 由当前 box 推导。
- P0-B C box2：footprint 0x1000。在 (A) 下 0x1000>0x800 → 声明窗溢出；物理终点 0x5000 仍在 C 缓冲 [0x4000,0x8000) 与 B 基址 0x8000 之下 → 无分配 OOB/内存破坏，但 TMA 声明窗越界 → 可能 TMA fault/hang/重启（重启丢 root，高代价）。在 (B) 下窗 [0x4000,0x5000) 完全在界，但 (B) 未证。
- P0-D B box2 [0x8000,0x9000)、dispatch=2/K=2：H1 d=1 读 B 行2 起点 0x9000，等于/超出声明窗尾；物理 0x9000 仍在 B tensor [0x8000,0xC000) 与 shared 0x20000 内 → 非分配 OOB，但声明窗越界 → 同上风险（fault/hang/重启），且 row2 数据已分配故 lax 执行下无内存破坏但语义歧义。
- host ab 32768B：subbuf a=ab[0:16384]、b=ab[16384:32768]（B 8 行），B tensor 0x8000..0xC000 由 shared 0x20000 覆盖，非 host ab 偏移；SRAM 窗基址 0x8000 已有 shared/规划器分配覆盖，不依赖 ab 映射。
- 设备批准状态：P0-B 与原 P0-D 的"有条件批准"均被 Q90 撤回/改为"暂缓"；仅离线工件保留，不得 --run。

### 2. 安全下一步（在窗语义未定时）
- P0-A V1/V3：仅改 f00 高位（B 0x10→0x1b010 / A 0x1b010→0x10），几何/窗/数据不变，读写严格在址内；需新 ELF；风险为未知描述符字段→fault/hang，但无窗 OOB。V2（C f10 0x1006→0x100c）同址内，setup 模式风险中-高。
- P0-D 改为 B box8 窗 [0x8000,0xC000) + dispatch=2/K=2：所有读在分配内且声明窗内；可区分 offset/累加顺序；需新 ELF（窗立即数 0x9000→0xC000），现有 K=2 ELF 不可复用；plan 几何窗尾改为 0xC000。
- P0-B 无法在两种窗语义下都安全地测 box2：box2 超固定窗 (A) 或需假设 (B)；保持 C box1 + 仅 f10 变体（V2）或等窗语义确定。必须等窗语义。
- P0-C 替代：不移动 B 基址到重叠区；可变窗字高 16/中 16 位（角色/tag）作新 ELF 变体，基址仍 0x8000（在址内）；或用未使用地址但无 B 数据、无区分力；移动基址到 0x2000/0x4000 仍高风险（重叠），延后。
- 若上述仍不能确定：结论为"无安全探针可做"；需运行时只读 dump MIBoxTmaLsArgs(0x40B)/规划器基址与窗 size，或厂商 TMA 窗描述符文档；设备授权与持锁前置。

### 3. 修订顺序（Q90 后）
0. 主机离线：准备 V1/V3（+V2）ELF/plan/guard/测试；不 --run。
1. 设备窗 1：P0-A V1（B f00 高位）；2：V3；3：V2（任一异常即停）。
2. 设备窗 4：P0-D 变体（B box8 窗，新 ELF）。
3. 仅当窗语义仍不定：运行时 dump / 厂商文档（需授权）。
4. 窗语义确定后再评 P0-B C box2 与 P0-C 基址移动；在此之前禁止任何 box 超窗/跨窗访问。
- 现有 P0-B/P0-D 实现保留离线、标记"暂缓/待重评"；不删除、不 --run；P0-B 需重新评审后方可 device-run。
- 停线：TMA fault/hang/重启、health/boot_id 变化、声明窗 OOB、连续≥2 异常、需改 guard SHA/阈值/waiver/合同。
- 判据：V1/V3/V2 + 修改版 P0-D 仍无法推出 size 编码 → 需运行时 dump；能推出则更新 P0-B/P0-C 规格。

### 4. 决策项
- 是否授权运行时只读 dump MIBoxTmaLsArgs/规划器（设备，持锁）或索取厂商 TMA 窗文档。
- 是否授权 V1/V3/V2 与修改版 P0-D 的新 ELF 设备单窗（各需 --confirm-window）。
- 是否暂停 AB2b 设备窗实验直至窗语义确定（建议：是，除 V1/V3 外）。
- 是否保留/报废现有 P0-B/P0-D 离线实现（建议：保留、标记暂缓，待重评）。

---

## 实现级补丁（离线规格，Q90 后，2026-12-29；非设备批准）

### P0-A（B8 192词 ELF，SHA 2c789098…；plan SHA 97540bcb…；input b1e6cee6…；expected 0f858de6…）
- V1：word[49] 0xF000000000000010→0xF00000000001B010（B f00 0x10→0x1b010）；V3：word[34] 0xF00000000001B010→0xF000000000000010（A f00 反向）；V2：word[154] 0xF100000000001006→0xF10000000000100C（C f10 0x1006→0x100c，bits3:1 3→6，对应 C_SETUP 23→24词）。
- plan/几何/窗/输入不变；B8 plan SHA 直接复用；输出 row0 2048B + 全 16KB NaN/Inf/零行诊断；marker `P2-AB2b-P0A-V1/V3/V2`，合同名 `tma_probe_ab2b_p0a_v{1,3,2}_f32`，8 非豁免码 `PLAN_AB2B_P0A_*`；waiver 数由 --emit 后定并评审确认（不预猜）。
- 风险：V1/V3 中（在址内，未知 f00 高位语义）；V2 中-高（setup 模式切换）。顺序 V1→V3→评估→V2；单窗 --confirm-window，timeout 30，boot_id 钉死，任一异常 FROZEN。
### P0-D-safe（W4b-lite 基线：ELF 9bda4e7d…/plan 258df66f…/input ed132985…/expected a3521e7e…）
- 实际变更在 plan TMA 几何：B box `512,2,1`→`512,8,1`（box2→box8）；ELF word[48] 基址仍 0x8000（窗 size 由 box 推导，非 ELF 立即数），body `movi_v(2,0x8000+0x800*k)` 不变；A/C 不变。声明窗 [0x8000,0xC000)。
- ELF SHA 可复用 9bda4e7d…（若不改词）或由实现 bump marker 取新 SHA；plan SHA 必新；marker `P2-AB2b-P0D-B8`，合同名 `tma_probe_ab2b_p0d_b8_f32`，8 非豁免码 `PLAN_AB2B_P0D_B8_*`。
- oracle 仍 H1：acc init 1.0f，T=9，两步舍入；复用 W4b-lite input（32768B，B 8 行）；比较 4096B；18 假设仍可唯一判别（窗口在界不新增假设）。
- 读地址证明：max row2 base 0x9000 + 0x800 = 0x9800 < 0xC000；所有 movi 在 [0x8000,0x9800)。
- 文件：`tools/xmnpu_p2_tma_probe_w4b_lite.py`（或新 `..._p0d_b8.py`）+ `_run.py`、guard、tests、note；基线建议 R132 集成后的 main，写范围按上述。
### 共通
- 仅离线规格，不代表设备窗批准；V1/V3/V2、P0-D-safe 各自 device-run 前仍需 lead 批准 + 安全评审；未发射 ELF SHA 由实现 --emit 后定。
