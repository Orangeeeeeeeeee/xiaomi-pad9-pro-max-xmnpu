# xmnpu P2-AB2b-W3 设计：dispatch 行偏移非线性哨兵探针（离线）

> **2026-12-29 更正注（Q105/Q110/Q111，R139 集成）**：本笔记含历史阶段判断；其中“M8N 生产默认/安全默认/推荐 M8N 生产化”等表述以 Q105/Q110 为准更正为：M8N 为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI，非当前生产默认）；通用 GEMM 默认仍 **Route A**。AB2b 全解/P0-B2' 未验证；Gate M2 未达成不变。

## 0. 结论 / 推荐方案

- W2 单窗 FAIL 已否证 "dispatch=2 两 block 复用 B row0、row1=3*B0"；实测 row1=`3*B1`（`6*B0`），dispatch 在 B box8 下对源/输出行施加偏移。但 W2 的 B 行是线性倍数 `(r+1)*B0`，无法区分 "A/B 均 +1 行" 与 "A 不偏移、B +2 行"。
- 推荐 **W3**：复用 W2 的 **128 词 ELF**（sha `1b34824c…`，K=1），几何/窗口/字段全部不变，只把输入换成 **非线性、无碰撞行哨兵**；dispatch 仍为 2；比较 `out[0:4096]`（2 行）；waived=11。这是对 W2 的最小对照单窗，可直接解 W2 歧义。
- W3 **不猜** f00/f10、C box>1、未知窗口；所有变化都在已证字段/窗口之内。
- 单节点 `dispatch=8 + B box8 + K=8` 目前 **不安全**：若 dispatch 对 B 施加 +1 行偏移，K=8 内部 B 行会越界（rows d..d+7）。M8N（8 节点 × dispatch=1，单窗 16384/16384 bit-exact）为已设备验证的探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）。W4 仅在 W3 证明 "B 不偏移或可补偿" 时启动。
- W3 通过后可选 **W4a**（dispatch=8 K=1 非线性，验证 d=0..7）再决定是否推进 K=8。

## 1. W2 歧义与本探针要回答的问题

| 假设 | block1 使用的 (A 行, B 行) | 与 W2 观测 row1=`6*B0` 是否一致 |
|---|---|---|
| H1：A/B/C 均按 block 偏移 1 行 | (A1, B1) → `3*2*B0=6*B0` | 一致 |
| H2：A 不偏移，B 偏移 2 行 | (A0, B2) → `2*3*B0=6*B0` | 一致（W2 无法区分） |
| H3：A 偏移 1，B 不偏移 | (A1, B0) → `3*1*B0=3*B0` | 不一致（已被 W2 排除） |
| H4：偏移 d×box_rows（8 行） | block1 读 B row8（OOB） | W2 未出现 hang/NaN，倾向 "d 行"，需非线性确认 |

非线性哨兵要唯一确定 block1（及后续 block）实际使用的 A 行与 B 行索引。

## 2. 非线性 / 无碰撞哨兵设计

- **A 行**（K=1 只读 lane0）：`A[d,0] = 2^(d+1)` f32（d=0..7：2,4,8,...,256），其余 lane `+0.0`。
- **B 行**：`B[r,0]=1.0`，`B[r,1]=r+2.0`（r=0..7 → 2..9），其余 lane `0.0`。
- 性质：
  - 输出 `lane0 = A_used × 1.0 = A_used`，直接读出 A 行索引。
  - 输出 `lane1 / lane0 = B_used_lane1 / 1.0 = r+2`，直接读出 B 行索引。
  - 所有值 ≤ 256×9 = 2304，f32 精确（K=1 单次乘法，无累加舍入歧义）。
  - 8 个 A 值互异、8 个 B 比值互异，无线性倍数碰撞。
- **期望（H1 基准，写入 expected 文件）**：`out[b] = A[b] × B[b]`，即 lane0=`2^(b+1)`，lane1=`2^(b+1)*(b+2)`；比较 2 行（4096 B）。

## 3. plan / geometry / 窗口 / 边界核对

| 对象 | box/tensor | f00/f10 | 窗口 | 字节 |
|---|---|---|---|---|
| A | 1 / 8 | `0x1b010` | `[0x0000,0x0800)` | 0x800 |
| B | 8 / 8 | `0x10` | `[0x8000,0xC000)` | 0x4000 |
| C | 1 / 8 | `0x1006` | `[0x4000,0x4800)` | 0x800 |

- shared `0x20000`、traversal `0`、block `512`、dispatch `D=2`、K `1`。
- plan：`buf ab 32768 zero` / `subbuf a ab 0 16384` / `subbuf b ab 16384 16384` / `buf c 16384 zero` / 单 node `dispatch=2`（其余同 W2）。
- 边界核对：
  - A end `0x0800` < B start `0x8000`；C end `0x4800` < B start `0x8000`；B end `0xC000` < shared `0x20000`：**无窗口重叠/越界**。
  - A/C tensor rows=8，D=2 ≤8：dispatch 不越 A/C tensor。
  - B tensor rows=8：若偏移 +1 行，block1 用 row1（在范围）；若 +2 行，用 row2（在范围）；若 d×box_rows，block1 用 row8（OOB）→ 由 timeout/NaN 检出，fail-stop。
  - 缓冲：`ab` 32768 B（A 0..16384，B 16384..32768），`c` 16384 B；B subbuf 16384 B = 8×512×4。**无缓冲越界**。

## 4. Kernel / 合同 / SHA 要求

- **复用 W2 kernel** `ProbeAb2bW2D2K1N512F32`，**128 词**，ELF sha `1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b`（2656 B）；body 为 K=1 单轮，dispatch 无关，与 8 行 tensor 兼容（行选择由描述符/launch 完成）。**不新增 kernel 词**。
- 新 plan SHA / input SHA / expected SHA：由 ds 生成后冻结（**TBD**，设计稿不伪造）。
- 合同名：`tma_probe_ab2b_w3_f32` / `tma_probe_ab2b_w3_f32_plan`；marker `P2-AB2b-W3`。
- **waived = 11**（2×ISA_CTRL_UNVERIFIED d4c/06 + 9×ISA_SYNC_UNVERIFIED d60），与 W2 一致；`--no-waiver` 必 FAIL 11。
- non-waivable 错误码 8 个：`PLAN_AB2B_W3_{SHA,ELF_SHA,ARGS,TMA,U32,BUFFER,LAUNCH,LAYOUT}`。
- 负例要求：篡改 ELF/plan 拒绝；dispatch≠2 拒绝；哨兵行值篡改拒绝（expected SHA）；`--no-waiver` 11 FAIL；旧 AB2a/Probe-A/B8/W2/M8N 合同/SHA/waiver **零改动**。

## 5. Oracle 与比较范围

- expected = 4096 B = row0+row1（H1 基准）；runner 比较 `out[0:4096]`。
- rows 2..7 未定义（应为 0，但不纳入 oracle）；full out 必须为 16384 B。
- 分类字段：row0/row1 的 `L_b`（lane0）与 `R_b`（lane1/lane0），classification ∈ {`both_shift_plus1`, `A_no_shift_B_plus1`, `A_no_shift_B_plus2`, `A_plus1_B_no_shift`, `A_plus1_B_plus2`, `garbage_or_nan`, `zero_row`, `oob_hang`}。

## 6. 判读矩阵 / 决策树

| 观测（out[0:4096]） | 判读 | 下一步 |
|---|---|---|
| row0=H1 row0 且 row1 L=4, R=3 | H1 确认：A/B/C 均 +1 行偏移（PASS） | W4a：dispatch=8 K=1 非线性验证 d=0..7 |
| row1 L=2, R=3 | A 不偏移，B +1 | 评估 A 无偏移下的补偿/节点方案 |
| row1 L=2, R=4 | A 不偏移，B +2（解 W2 歧义） | B 步长 2；single-node dispatch=8 K=8 可能 OOB，优先 8 节点 M8N |
| row1 L=4, R=2 | A +1，B 不偏移 | B 共享 row0；K=8 或可单节点，需 W4 |
| row1 L=4, R=5 | A +1，B +2 | 混合步长；需 W4 逐 d 验证 |
| row1 NaN/0/垃圾 | OOB 或非法读（可能 d×box_rows） | 停止，不 retry，转 8 节点 M8N |
| row1 全 0 | C 未写 / 偏移 0 | 检查 C 偏移与节点调度，不 retry |
| hang/timeout | 硬件不容忍偏移/OOB | 停止，写 FROZEN，离线分析 |

PASS（H1）≠ 生产可用；仅解 W2 歧义，不构成 Gate M2。

## 7. 风险与停止条件

- dispatch×B box8 仍属 G3 未验证；W3 只测 K=1，不测 K=8。
- 若 W3 证明 B +1，则 single-node dispatch=8 K=8 仍可能 OOB（K 循环 B 行 d..d+7），因此默认生产路径仍为 M8N；W4 才决定是否推进 single-node。
- 不修改 f00/f10、C box>1、窗口；不猜字段。
- 单窗硬约束：持锁 `.devlock`、`timeout 30`、单次无重试/不变体、boot_id 钉扎 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、health before/after、异常即停写 FROZEN、清理、证据落盘、lead 批准窗口、runner sha `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986` 核对。

## 8. 设备窗口 runbook（待 lead 批准）

- 主机预检：`--emit` / `--check`；guard strict PASS waived=11；`--no-waiver` FAIL 11；runner `--check/--dry-run` 不触 adb。
- 唯一命令：`python tools/xmnpu_p2_tma_probe_w3_run.py --run --confirm-window --timestamp <ts>`（ts 由 lead 指定）。
- 证据目录：`artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_w3_<ts>/`（result.json、out.bin、runner.txt、health_*.json、guard_summary.txt、sha256sums.txt、run script）。
- 远端目录清理；失败写 FROZEN.json。

## 9. W4 条件（W3 之后）

- **W4a**：dispatch=8 K=1 非线性（同 ELF，dispatch=8，比较 16384 B）仅当 W3 无 OOB/hang。
- **W4b**：dispatch=8 K=8（192 词 B8 ELF，dispatch=8）仅当 W4a 证明 B 行在范围且 K 循环不越界；否则保留 M8N 为生产路径。
- W3 内不执行 W4。

## 10. 未解问题

- dispatch 是否/如何对 B 施加偏移、步长、C 写行、d×box_rows 语义（W3 回答）。
- f00/f10 bitfield、3-desc C box>1、B 窗口 0x8000 硬件含义仍不可解码。
- single-node dispatch=8 K=8 是否可行取决于 W3/W4；默认生产路径为 M8N。
