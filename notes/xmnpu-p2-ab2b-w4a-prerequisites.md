# P2-AB2b-W4a 前置可行性与安全审计（Q50，主机侧只读）

> **2026-12-29 更正注（Q105/Q110/Q111，R139 集成）**：本笔记含历史阶段判断；其中“M8N 生产默认/安全默认/推荐 M8N 生产化”等表述以 Q105/Q110 为准更正为：M8N 为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI，非当前生产默认）；通用 GEMM 默认仍 **Route A**。AB2b 全解/P0-B2' 未验证；Gate M2 未达成不变。

> 审计代理：local-qwen4-w4a-prereq（Qwen4，主机离线；未触设备/未改代码/未 push）。
> 工作树 `.worktrees/qwen_ab2b_w4a_prereq`，分支 `qwen/p2-ab2b-w4a-prereq`，基线 main `7d0ac58`。
> 输入：W2/W3 笔记与设计（ds_ab2b_w3 @fd9a73b）、Q46/Q47/Q48/Q49 审计、W3 产物与单窗证据（主仓）。

## 1. W4a 定义与可/不可回答

W4a＝单节点 dispatch=8、K=1、d=0..7，复用 W2 128 词 ELF（sha `1b34824c…`），几何/窗口/字段同 W2/W3，仅 dispatch 2→8；W3 非线性哨兵；比较 C 全 8 行（16384 B）。

相对 W3/AB2a 新增信息：W3（dispatch=2、B box8）仅观测 block1，确认 H1（A/B/C 均 +1 行）、f(1)=1，不能定 d≥2 的函数形式；AB2a（dispatch=8、全 box1，2026-12-24 单窗 PASS）已证 A 行偏移=d、C 行偏移=d 于 d=0..7（8 行 16384 B 逐位），但 B 8 行复制 B[0,:] **掩盖 B 行选择**、且 B 为 box1。W4a 唯一回答：B box8 下 dispatch 行偏移 f(d)=d 是否对 d=0..7（A/B/C）成立、8 block 是否全写 C 行 0..7、B box8+dispatch=8 是否留在 8 行张量内（无 OOB/hang）。

不可回答（同 Q47）：偏移施加位置（TMA 源行 vs VMEM 读地址 vs 描述符立即数，单行读取两机制预言相同）；K>1；FMA vs 两步舍入（K=1/acc=0 数学不可分）；f00/f10 bitfield；C box>1（C8 BLOCKED）；生产可用性/Gate M2；W4b（dispatch=8 K=8）是否安全。

## 2. 几何/容量/窗口安全核算（逐项结论）

真实常数（W2/W3 生成器与 plan）：行=512×4=2048 B；A box1/tensor8 f00 `0x1b010` 窗 `[0x0000,0x0800)`=2048 B；B box8/tensor8 f00 `0x10` 窗 `[0x8000,0xC000)`=16384 B（subbuf 偏移 16384）；C box1/tensor8 f10 `0x1006` 窗 `[0x4000,0x4800)`=2048 B；shared `0x20000`=131072 B、block=512、traversal=0；ab=32768 B（A[0,16384)+B[16384,32768)）、c=16384 B。

| 项 | 核算 | 结论 |
|---|---|---|
| A 8 行 | box1 源行=d → A subbuf 偏移 d×2048，d=0..7→[0,16384) ✓；目的窗恒 [0x0000,0x0800) | ✓ 在界内（AB2a 已证 A 偏移=d@dispatch=8） |
| B 8 行 | box8 窗 [0x8000,0xC000)=16384 B=8 行；源行见 P1/P2 | 条件 ✓（见风险 1） |
| C 8 行 | box1 目的行=d → c 缓冲偏移 d×2048，d=0..7→[0,16384) ✓ | ✓ 在界内（AB2a 已证全 8 行写、逐位） |
| d=7 越 8 行？ | H1（f(d)=d）下最大行=7<tensor 8 行；A/B/C 均在界内 | ✓ 不越界（H1 下） |
| C 比较范围 | 应 16384 B（全 8 行）：H1 下 8 block 全写 C 行 0..7；AB2a 先例比 8 行；W3 4096 B 仅因 dispatch=2 | 16384 B |
| shared 窗冲突 | 三窗互斥（[0x800)+[0x4000,0x4800)+[0x8000,0xC000)），总长远小于 0x20000；dispatch 不改窗 | 无冲突 |
| 新 plan/合同/waiver | dispatch=2 被 guard 钉扎（PLAN_AB2B_W3_LAUNCH），需新 plan（dispatch=8）+新 marker `P2-AB2b-W4a`+新 plan SHA 门+新不可豁免码 `PLAN_AB2B_W4A_*`(8)；ELF 逐字节复用（TEMPLATE_ELF_CONTRACTS 不变、ELF→W2 模板唯一）；input.bin 可与 W3 逐字节同（32768 B，sha `379fd698…`，8 行已编码），仅 expected.bin 新（16384 B）；waived 仍 11（同 ELF/ISA 词） | 需新 plan/合同；ELF/input 可复用 |

B box8 源行两机制（W3 不可分，Q47）：**P1**（TMA 源起始行=d）block d 读 B 行 d..d+7，d≥1→行 8..14 越 tensor（d=7→7 行=14336 B 越 ab 缓冲尾）；kernel K=1 只读窗行 0（=tensor 行 d），OOB 行不被消费。**P2**（源起始行=0、kernel 读窗行 d）恒读行 0..7、窗行 d≤7→全在界内、无 OOB。W3 证据：dispatch=2 block1 读 B 行 1（R=3）无故障；P1 下意味行 8 OOB 读（2048 B 越缓冲尾）被容忍/clamp（描述符声明 tensor 8 行）。两机制对 W3 输出预言相同。

## 3. 哨兵/期望矩阵与分类表

哨兵（复用 W3 编码，8 行全消费）：A[d,0]=2^(d+1)（2,4,8,16,32,64,128,256），余 lane +0.0；B[r,0]=1.0、B[r,1]=r+2.0（2..9），余 lane +0.0。kernel C[d,i]=A_used[d,0]×B_used[d,i]（A 标量广播）。

H1 期望（16384 B，全 8 行）：row d lane0=2^(d+1)、lane1=2^(d+1)×(d+2)、lane2..511=0：

| d | A行 | B行 | lane0 | lane1 | (L,R) |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 2 | 4 | (2,2) |
| 1 | 1 | 1 | 4 | 12 | (4,3) |
| 2 | 2 | 2 | 8 | 32 | (8,4) |
| 3 | 3 | 3 | 16 | 80 | (16,5) |
| 4 | 4 | 4 | 32 | 192 | (32,6) |
| 5 | 5 | 5 | 64 | 448 | (64,7) |
| 6 | 6 | 6 | 128 | 1024 | (128,8) |
| 7 | 7 | 7 | 256 | 2304 | (256,9) |

判读：L=lane0→A 行 a=log2(L)−1；R=lane1/lane0→B 行 b=R−2。值皆整数 ≤2304<2^24，f32 精确；K=1 单 MUL、acc=0→rn(a·b+0)=rn(a·b)，无 FMA/舍入歧义；8 A 值互异、8 B 比值互异，无碰撞。

分类/判定（逐行判读，全 8 行比较）：
- 全 8 行逐字节等 expected → H1 于 dispatch=8 确认（f(d)=d 对 A/B/C、B box8 在界内）→ PASS（唯一验收格）。
- row d lane0≠2^(d+1)→A 偏移≠d（解出实际 a）；row d R≠d+2→B 偏移≠d（解出实际 b）→记录、fail-stop、不重试。
- rows1..7 全零且 row0=block7 值→C store 无偏移（全写 row0 后写覆盖）→与 AB2a 矛盾，记录、fail-stop。
- row d=0（未写）→该 block 未写 C 行 d→C 偏移≠d 或 block 跳过→fail-stop。
- NaN/Inf/垃圾→garbage_or_nan→OOB 或非法读→fail-stop。
- 挂死/超时（timeout 30）→oob_hang→硬件不容忍→fail-stop、写 FROZEN。
- **判别关键**：d=7（安全关键、最大偏移；若 rows0..6 正常而 row7 零/垃圾→d=7 特定 OOB，不得作部分 PASS）；d=2..6（d≥2 函数形式，分 d vs 2d vs d+1）；d=0（锚点，任何假设下无偏移）；d=1（与 W3 一致性）。
- **应视为 OOB/unsafe 而不 PASS**：任何 NaN/Inf、挂死/超时、row7 零/垃圾、任何行 (L,R) 不在期望表。
- 可选哨兵增强（Q46 §5.5）：B[r,0]=1.0 全行同，若 B_used[0] 被污染 lane0 不可察；可加 B[r,2]=r+2.0（lane2 交叉核对 R2=lane2/lane0 应等 R1）或独立行标识 lane——beam 设计定，不影响几何核算。

## 4. 失败/安全风险与前置条件

风险：
1. **OOB 读（P1）**：P1 下 block d≥1 发 B box8 TMA 读越 tensor（d=7→14336 B 越 ab 缓冲尾）。W3 已证 2048 B（d=1 行 8）越读无故障；描述符声明 tensor 8 行（倾向 clamp）；14336 B 规模未测，故障/挂死概率低但非零。缓解：timeout 30、flock、FROZEN、不重试。
2. **OOB 写**：H1 下无（C 行 d≤7→c 缓冲在界内；AB2a 已证 C 偏移=d@dispatch=8 全 8 行写、逐位、无 OOB）。若 C 偏移 2d（被 W3 f(1)=1 与 AB2a 全 8 行否证），d≥4→OOB 写——已否证。
3. **挂死/超时**：dispatch=8+B box8 属 G3 未验证；可能硬件故障→timeout 30 捕获→oob_hang→fail-stop。
4. **C 越界覆盖**：H1 下无（c 缓冲 16384 B=8 行；C 行 d≤7）。AB2a 先例。
5. **dispatch>1 语义未明**：部分已解——AB2a（box1，d=0..7）+W3（box8 B，d=1）；残留：B box8 于 d≥2、P1/P2 机制。

前置条件（与 W2/W3/Q45/Q48 纪律一致）：
- 先离线：新 plan/合同/生成器+单测+guard strict PASS（waived=11）+`--no-waiver` FAIL；runner `--check`/`--dry-run`（不触 adb/su、不建 evidence 目录）。
- 静态/guard gate：精确 plan SHA 不可豁免；dispatch=8 钉扎；几何/窗/缓冲/ELF SHA 钉扎；W4a marker 路由不入 W2/W3 分支。
- 唯一窗：单窗、attempts=1、无重试、无变体切换；`--run` 必须 `--confirm-window`。
- flock `.devlock`+timeout 30；boot_id 钉扎 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`；health before/after+transition 检查；变化即 fail-stop。
- **Q45 G1**：窗前沿持锁重测设备 runner SHA（仓库副本 `6cccfb7a…`≠2026-12-23 设备实测 `ae37d85a…`）；不符/缺失→fail-closed。
- 异常即停写 FROZEN.json、保留全部证据、离线分析、不自动重试。
- 清远端目录（finally rm -rf）；证据目录 `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w4a_<ts>`。
- lead 批准单窗+新合同安全审计（beam 产出、Qwen/lead 复核）。

## 5. 建议

**判定：值得排 W4a 单窗（有条件可排），非"需改设计"或"不建议"。**
理由：几何核算支持——H1（f(d)=d）下 A/B/C 8 行均在 8 行张量/缓冲内、窗互斥、d=7 不越界、C 比较应 16384 B；AB2a 已真机证 dispatch=8+box1 A/C 行偏移=d 于 d=0..7（无 OOB/hang），W3 已证 H1 于 d=1（B box8），W3 设计 §9 明确解锁 W4a（W3 无 OOB/hang）；信息价值高——解 f(d)=d 于 d=0..7（A/B/C、B box8），门控 W4b（dispatch=8 K=8）决策，唯一真正新变量是 B box8 于 dispatch=8；残留风险有界——P1 OOB 读（d≥1，最大 14336 B）已部分演示（W3 2048 B 无故障）、描述符声明 tensor 8 行（倾向 clamp），timeout/flock/FROZEN 缓解。

前置（排窗前）：beam 产新 plan（dispatch=8）/合同 `tma_probe_ab2b_w4a_f32(_plan)`/marker `P2-AB2b-W4a`/新 expected（16384 B）/runner+单测；guard 注册新不可豁免码 `PLAN_AB2B_W4A_*`(8)+精确 plan SHA 门+dispatch=8 钉扎（ELF→W2 模板映射不变、input.bin 复用）；lead 批准单窗+新合同安全审计；Q45 G1 窗前沿持锁重测设备 runner SHA。

若 lead 判 P1 OOB 读风险不可接受：不排 W4a；替代——(a) 保留 M8N 为探针专用/opt-in 生产替代候选（已 PASS，避开 dispatch 偏移语义；非生产默认，通用 GEMM 默认 Route A，Q105/Q110/Q111）；(b) 分步 dispatch（dispatch=4→8）减半最大 OOB 规模（d=3→3 行=6144 B 越界）；(c) W4b 条件探针（K≥2 或多行读取）解 P1/P2 机制——但属更大设计，非 W4a。

给 beam 的精确问题清单：
1. W4a plan 是否新合同（marker/plan SHA/dispatch=8 钉扎）还是复用 W3 plan？→需新 plan（guard 钉 W3 dispatch=2）。
2. ELF 是否逐字节复用（W2 128 词，sha `1b34824c…`）？→是；TEMPLATE_ELF_CONTRACTS 不变；W4a 由 plan SHA+marker 选定（W3 模式）。
3. input.bin 是否与 W3 逐字节同（32768 B，sha `379fd698…`）？→是（8 行已编码）；仅 expected.bin 新（16384 B）。
4. 比较范围 16384 B（全 8 行）还是 4096 B？→16384 B（H1：8 block 全写 C 行 0..7；AB2a 先例比 8 行）。
5. 分类表：逐行 (L,R) 判读 8 行；H1 PASS=全 8 行精确；判别行 d=7（安全）/d=2..6（函数形式）/d=0（锚点）/d=1（W3 一致）。
6. OOB/unsafe 处理：NaN/垃圾/挂死/row7 零→fail-stop FROZEN，不 PASS。
7. waiver：仍 11（同 ELF）；新不可豁免码 PLAN_AB2B_W4A_*（8）。
8. runner：新 runner（或参数化）同纪律；Q45 G1 窗前沿持锁重测设备 runner SHA。
9. 所需证据：guard strict PASS waived=11+no-waiver FAIL；单测；--check/--dry-run；再 lead 批准单窗；证据目录含 result.json/out.bin/runner.txt/health_*.json/guard_summary.txt/sha256sums.txt/run script。
---
_审计完成：2026-12-29；主机离线，未触设备、未改代码、未 push；仅新增本笔记并提交。_