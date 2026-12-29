# P2-AB2b P0-B C box2 下一步设计建议（主机离线）

> **2026-12-29 更正注（Q105/Q110/Q111，R139 集成）**：本笔记含历史阶段判断；其中“M8N 生产默认/安全默认/推荐 M8N 生产化”等表述以 Q105/Q110 为准更正为：M8N 为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI，非当前生产默认）；通用 GEMM 默认仍 **Route A**。AB2b 全解/P0-B2' 未验证；Gate M2 未达成不变。

> 日期 2026-12-29；执行：beam-p0b-design；分支 `beam/p2-ab2b-p0b-next-design`，基线 `c370a42`。
> 仅新增本笔记；不触设备、不改代码/工具/guard/阈值/合同、不 push。≤90 行。

## 1. 证据对照（观测 vs 推断）

P0-B（C box2 plan-only，C window [0x4000,0x4800)、f10 0x1006、ELF 复用 B8 2c789098…）：
- row0 `0f858de6…` 与 B8 oracle 逐字节一致（高置信观测）；row1 512/512 非零含 2 NaN（lanes 48/49），有限值 -3.39e38..2.44e38，与 oracle 全部不同；rows2..7 全零（各 `e5a00aa9…`）；C 16KiB 零初始化（runner `alloc_buffer init=0`，`changed_vs_0x55=16370` 仅相对 sentinel 计数）。
- 观测：row0 精确、row1 非零含 NaN、rows2..7 零、rc=0、输出 16384B、无 B 区回读。推断：plan C TMA box=2 部分生效、多写 row1 但内核只算 row0、row1 未初始化/垃圾；box=2 未覆盖 rows2..7。中置信（无 C_SETUP/f10 解码、无 row1 权威 oracle，ELF C 立即数仍 [0x4000,0x4800)）。

P0-D-safe（B box8 [0x8000,0xC000)、dispatch=2、K=2、A/C 不变、C box1、C window [0x4000,0x4800)）：
- out[0:4096] 与 H1 expected 逐字节一致（row0+row1），rows2..7 全零；h1_exact、无 NaN/Inf；dispatch=2 在 C box1 下能得两行正确输出（高置信观测）。

对照：P0-B dispatch=1+C box2 → row1 垃圾；P0-D-safe dispatch=2+C box1 → row0+row1 正确。差异来自 C TMA box 与 dispatch 的组合，非 ELF/输入破坏。

## 2. 竞争假设（可证伪预测 / 置信度）

- H1（中-高）：C box2 的 TMA 写 2 行但内核只算 row0，C tile 第 2 行未初始化/未计算 → row1 垃圾。预测：让内核显式初始化/计算 C 第 2 行，或把 C box 降回 1，则 row1 应为零或定义值；P0-D-safe（C box1）rows2..7 全零支持“box1 下不写多行”。
- H2（中）：C box2 需要 C_SETUP/f10/窗口改动，仅改 plan 不足（C_SETUP 23 词/f10 0x1006 未支持 box2）。预测：若 C_SETUP 不变，任何 plan-only box2 都只能得到 row0+垃圾/零；需字段解码或新 ELF（f10 bits3:1 为 setup 模式，Q88 [推断]）。
- H3（中）：C box2 不支持或写地址/stride 解释错误，垃圾由错误地址/窗口越界导致。预测：若窗口低 32 位=基址且 size 由 box 推导，则 [0x4000,0x5000) 在 C 缓冲内、无分配 OOB，但 TMA 声明窗可能越界（0x1000>0x800）；若 size 固定 0x800，则声明窗溢出→可能 fault/hang。P0-B rc=0 且 row0 精确，部分支持“未 fault”，但不支持“box2 正确”。
- H4（中）：dispatch 与 C box 下标交互导致 row1 来源错位（W2/W3 已证 dispatch=2 对 B 行施加 +1 偏移；P0-B dispatch=1 不应施偏移，但 C tile 行来源未解）。P0-D-safe 支持 dispatch=2 在 C box1 下正确，但不证明 dispatch×C box 组合。
- H5（低）：tile layout/stride 使 C box2 写入 row1 但解释为非预期地址；rows2..7 零说明 box=2 仅覆盖 2 行，未越到 rows2+。

P0-D-safe 能排除：纯 ELF/输入破坏、B 区污染（几何不重叠）、dispatch=2 必然失败。不能排除：C_SETUP 是否支持 box2、f10 语义、窗口 size 上限、dispatch×C box 组合。

## 3. 最小、安全、可判别的下一步（P0-B2 规格）

首选不改 ELF 的 plan-only 单变量探针，先判别 H1/H2/H3；若需新 ELF 必须标“需新 ELF/guard/waiver/lead 批准”。

候选 A：C box2 + dispatch=2（不改 ELF）。规格：
- ELF：复用 B8 `2c789098…`（C f10 0x1006、C 窗口 [0x4000,0x4800) 不动）；仅 plan C TMA `512,2,1`→`512,2,1`（box 不变）+ dispatch `1`→`2`；A/B 不变；marker 新（如 `P2-AB2b-P0B2`）；新 plan SHA；合同新名 `tma_probe_ab2b_p0b2_f32_plan` 与 8 个 `PLAN_AB2B_P0B2_*` non-waivable 码；waiver 仍 18。
- 几何/边界：C box 0x1000，声明 [0x4000,0x5000)；C 缓冲 [0x4000,0x8000)，B 基址 0x8000；物理不 OOB（推断），但 TMA 声明窗可能溢出（size 0x800 vs 0x1000）——风险未解。dispatch=2 下 C 写出行偏移需先离线验证（P0-D-safe rows2..7 全零支持“box1 不写多行”，但 dispatch=2+C box2 未证）。
- 预期/判别：若 row0 精确 + row1 仍垃圾 → H2/H3（C_SETUP 不支持或地址解释错）；若 row1 变为定义值/零 → H1（box2 写入但需初始化/计算）；若 rc≠0/timeout → 窗口越界/fault，停线。比较范围 out[0:4096]（row0+row1），rows2..7 期望全零；row1 无权威 oracle，用 canary（sentinel/初始化行）区分“TMA 写入” vs “未写”。
- 零初始化/sentinel：runner `alloc_buffer init=0`；建议在新 probe 中对 C 预填 sentinel（如 0x55 或 NaN-canary）以判定是否被写；保持 row0 精确检查与 rows2..7 零检查。若采用 sentinel 需新 ELF/plan 与合同，标“需 lead 批准”。
- 风险：dispatch=2 可能导致 C 行重复写/越界（W2 证 dispatch 对 B 行 +1 偏移）；C tile 行来源未解；窗口 size 上限未知；失败 FROZEN，不重试。

候选 B：初始化 C tile 第二行/两行计算的新 ELF（需新 ELF/guard/waiver/lead 批准）。
- 最小改动：在 P0-B ELF 中把 C_SETUP 从 23 词扩到支持 2 行（或显式初始化 row1），并给 f10 新值（bits3:1 3→6 对应 24 词，V2 语义）；新 ELF SHA、新合同、新 plan；guard 新码；本地 `--local-only`/静态/负例全过。可行性：2-desc unary 有 8 行 C_SETUP 先例（24 词/f10 0x100c/窗 0x10000），但 3-desc C_SETUP 与之 21/21 前置词不同，不可直接搬；需权威 3-desc C box>1 样本或 f10 解码（G1/G4），目前缺。故标“阻塞，待证据”。

候选 C：改用 dispatch=2 + C box1 的 M=2 路线作为生产替代（P0-D-safe 已证）。
- P0-D-safe 已证 dispatch=2 在 C box1 下 row0+row1 正确；可作为“两行输出”生产替代，避免 C box>1。但 AB2b 完成定义是否仍需 C box>1？结论：不必为生产 GEMM 依赖 C box>1；M8N（8 节点×dispatch=1×K=8）已是全 8 行 bit-exact f32 证据；Route A（MatMul→1×1 conv f16）为通用 GEMM 路线。C box>1 仅用于“单节点多行 C”的生成式内核探索，属 Gate M2 之后的优化，不是 v1.0 验收前置。建议：把 C box>1 从“必须项”降为“后续研究项”；M8N 为探针专用/opt-in 生产替代候选（非生产默认），通用 GEMM 默认 Route A（Q105/Q110/Q111）。

候选 D：先做只读设备 dump MIBoxTmaLsArgs/f10 静态解码（设备任务，本笔记不执行）。
- 目标：解出 f00/f10 位域、窗口字 hi32/lo32、C_SETUP 长度/内容、box 行数承载位置；需 lead 批准、ds 子代理、持锁、只读、单窗/超时/失败即停、证据落盘；不改 guard SHA/waiver/合同。这是根因路径，优先级高于新 ELF。

## 4. 安全/批准边界

- 未知字段/新 ELF/窗口越界风险一律 fail-closed；P0-B 单窗已 FROZEN，**不重试**（attempts=1，retry=false）。
- 单窗纪律：持锁 `flock .devlock`、timeout 30、boot_id/root/runner SHA 钉死（runner `6cccfb7a…`/179896B）、健康 before/after、清理远端；异常即停、FROZEN、离线分析。
- 不得声称已批准/已设备验证；P0-B2 仅设计，未上机；新 ELF/guard/waiver 需 lead 批准与安全评审。
- 不改 C_SETUP/f10/窗口（ELF 立即数）除非候选 B 且获批；不盲扫字段；不把 W4a/W4b-lite/P0-D-safe 外推为生产。

## 5. 结论与任务拆分

推荐：**候选 A（C box2 + dispatch=2，plan-only）作为最小判别探针**，并行推进候选 D（只读 dump）取根因；候选 C 作为生产替代降低对 C box>1 的依赖；候选 B 仅在取得权威样本/解码后评估。

最小下一步：
- 离线实现（beam/qwen）：生成器/runner/合同/测试（新 marker/SHA/plan），本地 `--emit`/`--check`/guard strict+`--no-waiver`/负例全过；不触设备。
- 评审（beam）：安全/语义评审、窗口/分配边界复核、sentinel 设计、guard 审查清单。
- 设备单窗（ds，需 lead 批准）：P0-B2 单窗，持锁/timeout 30/boot_id/runner SHA/健康/清理/FROZEN；失败即停、离线分析，不重试 P0-B。

P0-B2 具体最小改动：plan C TMA `512,2,1` 保持 box=2、dispatch `1→2`，ELF 复用 B8（C f10 0x1006、C 窗 [0x4000,0x4800) 不动），新 plan SHA/marker/合同/8 non-waivable 码，waiver 18；比较 out[0:4096]，rows2..7 期望全零；row1 canary/sentinel 可选（需新 ELF/lead 批准）。风险：窗口 size 未解、dispatch×C box 未证、C_SETUP 未支持 box2；失败 FROZEN。