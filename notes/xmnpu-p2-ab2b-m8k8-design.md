# xmnpu P2 AB2b-M8K8 设计审阅（dispatch×box 组合，G3+G4）

- 日期：2026-12-29；执行：`beam-ab2b-m8k8-design`（只读/主机）；worktree `beam/p2-ab2b-m8k8-design`，基线 `b107fd2`。
- 范围：只新增本文件；不触设备、不生成 ELF/plan、不改代码/测试/夹具/其他笔记/Timeline、不 push。
- 目标：评估能否把 AB2a 的 `dispatch=8 × box1` 与 AB2b-B8 的 `B box8 + K=8 静态展开` 叠加为 `dispatch=8 × B box8、C box1`，得到 M=8/K=8 的 8 行 C 全定义，同时不引入未解码的 C box8/f10 字段。

## 0. 结论摘要

1. **语义上可行，但“dispatch=8 × B box8”不能按字面直接宣告可用** [推断]：AB2a 证明 dispatch 维度可沿 M 逐行选择 A/C（box1、tensor 8 行）；AB2b-B8 证明单 block 内 B box8（8 行）+ K=8 两次舍入累加可行。二者叠加的**新组合是 dispatch>1 与 B box>1 的交互**（G3，未验证），dispatch 是否也会把 B 的 8 行窗口按 block 偏移、是否会越界，目前没有样本 [未证实]。
2. **可绕过 C_SETUP 8 行/C box8** [推断]：保持 C 为 box1（每 block 写一行）+ dispatch=8，输出 8 行由 dispatch 选择，完全复用 AB2a 已证的 C 路径；f10 仍为 3-desc box1 的 `0x1006`，不猜 C box8 值。这是本提案相对 AB2b-C8 的主要优势。
3. **更稳妥的落地形态不是单节点 dispatch=8，而是 8 个 dispatch=1 节点共享同一 B box8** [推断]：每个节点的 A/C subbuf 指向对应行（box1），B subbuf 共享；全部使用已验证字段，避免 dispatch 对 B 的偏移语义；代价是 plan 从 1 node 变为 8 node，且需确认运行时多节点调度/缓冲别名。
4. **在任一形态落地前，必须先做单变量隔离** [推断]：先验证 “B box8 + dispatch=2/8 的 A/C 行选择”（W2 类），再上 K=8；不得把 AB2b-B8 的 PASS 直接外推。

## 1. 已验证基础（引用）

- AB2a [设备已验证]：3-desc DemoAdd ABI（slots 0/2/4 + u32 6/7/8）、`box512×1 + dispatch=8`、A 窗口 T=9 4B 标量、C 8 行全写 16384B；guard §9.65；`notes/xmnpu-p2-gemm-ab2.md` §10。
- Probe-A [设备已验证]：B `box2 + dispatch=1`、C row0 2048B；`notes/xmnpu-p2-tma-probe-a.md` §9。
- AB2b-B8 [设备已验证]：B 窗口 `0x8000`、B box8（0x4000B）、K=8 静态展开无 FMA、dispatch=1、C row0 2048B 逐字节；`notes/xmnpu-p2-ab2b-b8-implementation.md` §9。
- 字段负证据：3-desc 全部 plan 节点 P3[1]=1；f00/f10 低字段未解码；gather f10 反例否定“f10 低字段=box 行数”；B box8 无 3-desc 样本。`notes/xmnpu-p2-tma-cfg-decode.md`、`notes/xmnpu-p2-tma-field-evidence.md`、`notes/xmnpu-p2-gemm-ab2b.md`。
- C box8 无 3-desc 样本；2-desc A/C box8 证据不可迁移。`notes/xmnpu-p2-ab2b-c8-evidence.md`。

## 2. M8K8 组合语义推演

- **AB2a 的 dispatch=8 沿 M 遍历** [已验证]：A/C 几何 `512,1,1:512,8,1,1:512,1,1,1`，block d 读/写第 d 行；B 在 AB2a 中 box1 且 8 行复制，dispatch 对 B 的效果被掩盖 [已验证]。
- **AB2b-B8 的 K=8 静态展开** [已验证]：A 用 `movi_v(9,4*k)` 读 `A[0,k]`（T=9，4B）；B box8 的第 k 行基址 `0x8000+0x800*k`（`movi_v(2,...)` + ramp）；每轮 `MUL`+`ADD`，acc 跨轮保留；store 用 C base `0x4000` + `a20 T=0`。
- **叠加后** [推断]：block d 的 A 窗口为第 d 行 `A[d,:]`，因此 `movi_v(9,4*k)` 读 `A[d,k]`；B 窗口仍为全部 8 行 `B[k,:]`（与 d 无关，若 dispatch 不偏移 B）；acc 写入 C 第 d 行。计算：`C[d,i] = rn(+0.0 + Σ_{k=0}^{7} rn(A[d,k]*B[k,i]))`，顺序 f32，无 FMA。
- **结构性障碍** [未证实]：dispatch 是否对 B descriptor 也做 `d × box_rows` 的源行偏移。若按统一语义偏移，B box8（tensor 8 行）在 d≥1 会读第 8..15 行（越界）；若 B 的 tensor 行数等于 box 行数导致偏移 0，则 B 对所有 block 相同（期望行为）。两种语义均无样本，故 dispatch=8 × B box8 **不是**已验证组合。
- **A/C 在 K=8 下** [推断]：A 窗口仍 box1（一行 512 f32），K 仅需偏移 4*k 字节，无需新 TMA 几何；C 仍 box1，store 路径与 AB2a 一致。无新 f00/f10。

## 3. 字段/窗口表（只用已验证值）

| 对象 | 值 | 来源/状态 |
|---|---|---|
| A f00 | `0x1b010`（word34） | AB2a [已验证]，不变 |
| B f00 | `0x10`（word49） | AB2b-B8 [已验证]，不变 |
| C f10 | `0x1006`（suffix） | AB2a/AB2b-B8 [已验证]，不变（避免 C box8） |
| B box | `512,8,1:512,8,1,1:512,8,1,1`（0x4000B） | AB2b-B8 [已验证] |
| A/C box | `512,1,1:512,8,1,1:512,1,1,1` | AB2a [已验证] |
| A 窗口 | `[0x0000,0x0800)`（2048B） | [已验证] |
| B 窗口 | `[0x8000,0xC000)`（16384B） | AB2b-B8 [已验证] |
| C 窗口 | `[0x4000,0x4800)`（2048B） | [已验证] |
| shared | `0x20000`；B end `0xC000 < shared`；三窗不重叠 | [已验证/几何] |
| dispatch | 候选 8（M8K8）或 8 节点×1（稳妥版） | 新组合，G3 [未证实] |
| block/shared/traversal | `512 / 0x20000 / 0` | [已验证] |
| ABI | 3 TMA + 3 `u32:0`，slots 0/2/4 + 6/7/8，sreg=32/vreg=16/dsmem=128KiB | [已验证] |
| flags | 0（traversal 0，shared 0x20000） | [已验证] |
| 必须新猜/未解码 | f00/f10 bitfield、B/C 窗口字段语义、dispatch×B box 交互、B base `0x8000` 的硬件含义 | 全部 [未证实]，本设计不猜 |

与 AB2a 差异：dispatch 语义从 K=1 扩到 K=8（body 增 8 轮）；与 AB2b-B8 差异：dispatch 1→8（或 8 节点）+ A/C 从单行 row0 扩到 8 行。f00/f10/window/ABI 不变。

## 4. kernel/ABI 设计

- **新 kernel/ELF** [推断]：名称建议 `ProbeAb2bM8K8N512F32`；词数与 AB2b-B8 相同（192 词 / 1536B，21 NOP 填充），dsmem 128KiB；body 为 AB2b-B8 的 8 轮原样（`movi_v(9,4*k)`、`a00 T=9`、`movi_v(2,0x8000+0x800*k)`、B load cfg、`a00 T=2`、`sync4`、`MUL`、`ADD`），start/end 不变；前缀/后缀/d44@12/75/markers 54/127 不变。
- **A 输入** [推断]：A tensor 8×512 f32（16384B）；第 d 行前 8 lanes 为 `A[d,k]`，其余 +0；`A[d,k]=2^(d+k)`（或 `(d+1)*2^k`）使行置换可检。A 窗口 box1 即整行，T=9 偏移 4*k 读 `A[d,k]`。
- **B/K 布局** [已验证设计]：B tensor 8×512 f32；`B[k,i]=(k+1.0)*B0[i]`（f32），B0 含 AB2a 边缘 lane（`-0.0,2.0,1e-10,-1e-10,1e-20`，lane511=`1e20`）；box8 全 8 行参与，错行可检。
- **C 输出** [推断]：8×512 f32 = 16384B，全部 8 行定义；比较全文件 SHA。
- **oracle** [推断]：对 d=0..7、i=0..511：`acc=+0.0; for k: prod=rn(A[d,k]*B[k,i]); acc=rn(acc+prod); C[d,i]=acc`；独立 NumPy 逐步 f32，无 FMA；顺序固定 k=0..7。
- **guard 合同** [推断]：新增独立合同（建议名 `tma_probe_ab2b_m8k8_f32` / plan `..._plan`），新 ELF/plan exact SHA，non-waivable 错误码； waived 仍为 2×ctrl + 16×sync = 18（与 AB2b-B8 同 body）；`--no-waiver` 仍 FAIL 18；不改 AB2a/AB2b-B8/Probe-A 合同、阈值、SHA 集、waiver。
- **8 节点稳妥版** [推断]：8 个 dispatch=1 节点，各自 A subbuf 指向 `ab + d*2048`（2048B）、C subbuf 指向 `c + d*2048`；B subbuf 共享 `ab+16384`（16384B）；每节点 plan 的 A/C 几何 box1，B 几何 box8；8 份 ELF 复用同一 SHA。避免 dispatch×B 交互，但节点间无数据依赖（B 只读），运行时需支持多 node + subbuf 别名（已有先例）。

## 5. 风险/阻塞/未证实

1. **dispatch×B box8 未验证** [未证实]：G3；任一 device 窗口前必须先做 W2 类单变量隔离（B box8 + dispatch=2，A/C 行可检），失败即冻结，不猜字段。
2. **B 窗口 0x8000 的硬件含义** [未证实]：仅观测性结论；dispatch 增大可能暴露时序/相位问题。
3. **f00/f10 仍不可解码** [未证实]：本设计不改变其值，但也不提供语义；任何新 box/role 仍阻塞。
4. **8 节点版的运行时支持** [推断]：多 node + subbuf 别名有先例，但 8×B box8 的 SMEM/带宽与调度顺序未测；需离线 `--dry-run` + 单窗。
5. **C rows 1..7 的“全部定义”声明** [推断]：仅在 dispatch 正确选择行时成立；若 dispatch 偏移语义不同，输出仍可能只写 row0 或越界。8 节点版可避免该歧义但引入节点调度风险。
6. **不构成 Gate M2** [已验证约束]：仍只是探针，不提供 GEMM 生成覆盖或性能 ≥70-80% 证据；不得写成生产可用。

## 6. 对 ds 的下一步（离线优先）

1. 先实现 **8 节点稳妥版**（全部已验证字段）：生成器/plan（8 node、subbuf per row、B 共享）、input 16384B A + 16384B B、expected 16384B、meta、SHA256SUMS；guard 新合同；离线 `--emit`/`--check` + 确定性重放。
2. 并行做 **W2 单变量隔离**设计（B box8 + dispatch=2，A/C 行可检，K=1），为未来 dispatch=8×B box8 取证；不得在未验证前把 dispatch 设为 8。
3. lead 批准后，对稳妥版做唯一单窗：持锁、timeout 30、boot_id 钉扎、全 16384B 比较、健康/cleanup、evidence 落盘；失败冻结不重试。
4. 若稳妥版 PASS，再评估是否值得推进 dispatch=8 单节点版（需 W2 通过）；否则保持 8 节点作为 M=8/K=8 的已验证路径。
5. 不修改旧合同/SHA/waiver/生产 lowering；不生成 C box8/f10 候选；不触设备直到 lead 批准。
## 7. 失败分诊与隔离实验（先离线，后单窗）

- **若 8 节点版 row d 全为 0/NaN**：首查 subbuf 偏移（`ab + d*2048`、`c + d*2048`）、A 行 lane0 位置、B 共享 subbuf 绑定、ELF/plan SHA 是否入合同；不要重试相同 SHA。
- **若仅部分行正确**：查 dispatch/节点顺序、A 行映射、B 行偏移 `0x800*k`、`movi_v(9,4*k)`；利用加权 oracle（`A[d,k]=2^(d+k)`）定位错行/缺行。
- **若 hang/timeout**：先跑 W2（B box8 + dispatch=2，K=1）隔离窗口/偏移；若 W2 也失败，尝试 B 窗口 `0x10000`（stock 风格）分支；不得改 f00/f10。
- **若 guard 报新 forms**：记录 opcode/form/count/位置，不加 waiver，交 lead/guard reviewer，不上机。
- **8 节点版节点调度风险**：若运行时按节点顺序执行且 B 只读，无数据竞争；若并行执行，需确认 SMEM/缓冲不别名冲突；先 `--dry-run` 核对 plan 行数与 node id。

## 8. 证据索引与复现命令（离线）

- AB2a：`notes/xmnpu-p2-gemm-ab2.md`（§1/§8/§10）；ELF sha `7cca64e1d8b3…ef4f395`；plan sha `ac50c5c53aff…7814ed`。
- AB2b-B8：`notes/xmnpu-p2-ab2b-b8-implementation.md`（§3/§4/§9）；ELF sha `2c789098ea1b…fec50018`；plan sha `97540bcba0c7…18c84fd`。
- Probe-A：`notes/xmnpu-p2-tma-probe-a.md`；plan sha `7b4dcc324e65…1fbe5c53`。
- C8 负结果：`notes/xmnpu-p2-ab2b-c8-evidence.md`（3-desc C box>1 零样本）。
- 字段审计：`notes/xmnpu-p2-tma-field-evidence.md`（§2/§5/§6/§10）；`tools/check_xmnpu_p2_tma_field_evidence.py`（`f00_f10_semantics_decoded=false`、`ab2b_blocked=true`）。
- cfg 解码：`notes/xmnpu-p2-tma-cfg-decode.md`（992 样本、P3[1]=1、gather 反例）。
- 窗口设计：`.worktrees/beam_ab2b_window_design/notes/xmnpu-p2-ab2b-window-design.md`（§3）。
- 生产差距：`.worktrees/qwen_tma_prod_gap/notes/xmnpu-p2-tma-production-gap.md`（G1/G3/G4/G7）。
- 复现（仅设计，无 ELF）：本笔记；后续 ds 实现后按 `tools/xmnpu_p2_tma_probe_ab2b.py --emit/--check` 模式复用。

## 9. 本设计的明确不做什么

- 不生成 ELF/plan/input/expected/meta/SHA256SUMS；不改 guard/阈值/SHA/waiver；不改生产 lowering/图编译器；不改 AB2a/Probe-A/AB2b-B8 产物与合同；不触设备/adb；不更新 Timeline；不 push。
- 不宣称 Gate M2 或性能达成；不把单窗 PASS 写成生产可用。
