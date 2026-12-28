# P2 TMA-in-loop / loop8 离线决策（2026-12-28，父模型）

> 范围：只做离线证据收敛与下一步决策；不生成新 ELF、不触设备、不改 guard/preflight/阈值/默认行为。
> 基线：main `f675ba4`（Round95，Qwen Slice/Split 集成后）；当前任务树 `tree-0660ddd2eb4d0074` 的
> `p2-parent-tma-loop`。

## 1. 结论摘要

1. **loop8 继续冻结，不批准真机**。`loop8` 不是“再修一个字段”的问题：现有证据表明
   `word8` 缺 `d44`（S1f 只证明将 `d44` NOP 化会让 A 通路退化为全 1.0 / 37.868ms），
   且 stock TMA 与 counted-loop 的交集为 0、缺少 zero-trip 与迭代上界契约。
2. **静态 N 行展开仍是当前唯一可用的安全路线**。R52 已把 N=1..8 的编译期静态图节点链
   生成器（`v5safe` 设计）以离线方式集成；这避免了运行时计数的语义证明问题，但不再试图
   用单条 TMA 循环内核表达任意 N。
3. **E1（`counted_loop_v1`）只证明了 VMEM 计数循环的可行性**（count 0/1/2 真机 PASS），
   不能推出 TMA 循环安全：TMA 描述符 setup、循环体 TMA/sync、count<8 输出契约与 guard
   模板仍全部缺失。
4. **AB2b（GEMM B 8 行 box）仍为 BLOCKED**。现有三描述符模板（A/B/C 全 box1）不能外推
   B box8；存在 `f00/f10` 低字段未解码、B setup 与 A/C 不对称、窗口 `0x2000/0x4000`
   等未决点。若继续，唯一有意义的下一证据是最小探针 D（见 §4），它需要用户批准单窗，
   不能由本离线任务自行上机。
5. **下一步优先级**：在用户未批准 AB2b 探针单窗或未要求继续 TMA 循环前，父模型不继续
   重复 loop8 猜测；P2 的离线开发优先转回 TileIR 代码生成覆盖（见任务
   `p2-parent-codegen`）。若用户批准设备窗口，则先做探针 D 的离线设计与 guard 审查。

## 2. 证据矩阵（只列已复核的离线事实）

| 主题 | 证据 | 结论 |
|---|---|---|
| loop8 冻结 | `notes/xmnpu-p2-loop8-analysis.md`；`notes/xmnpu-p2-loop8-e0.md`；`notes/xmnpu-p2-tmaloop-v5-safe.md` | S1f 证伪“仅 NOP 化”；loop8 strict guard 13 errors（2 ISA_CTRL_UNVERIFIED + 11 ISA_SYNC_UNVERIFIED）；禁止真机 |
| 静态路线 | `notes/xmnpu-p2-tmaloop-v5-safe.md`；R52 集成记录 | N=1..8 静态链生成器是当前选定路线；count=0/>8 拒绝；未注册通用 TMA 循环 guard |
| counted loop | `notes/xmnpu-p2-e1-vmem-loop.md`、`notes/xmnpu-guard-review-e1-vmem-loop.md`、`notes/xmnpu-p2-loop8-e0.md:110-227` | 仅 VMEM 的 count 0/1/2 真机 PASS；ALU 计数循环未证 TMA/count=0；`d44` 与 `d02/13` 约束是特例 |
| AB2b | `notes/xmnpu-p2-gemm-ab2b.md:1-90`；`notes/xmnpu-p2-tma-cfg-decode.md:1-90` | 3 描述符样本全 box1；无 B box8 实例；f00/f10 低字段未能由现有数据反推；BLOCKED |
| guard 现状 | `tools/xmnpu_guard.py`（TMA_LOOP_V1/V2A/V3A 为失败探针的 exact-SHA 合约；`counted_loop_v1` 为 VMEM 模板） | 没有 `tma_loop` 通用/生产模板，也没有 loop8 放行路径；新 ELF 不能绕过 guard/provenance |

## 3. 为什么不是“再试一次 loop8”

- `d02/13`（count read/step）与 `d4c/02`（back edge）在 VMEM copyKernel 中有先例，
  但 TMA 的 `A_SETUP/C_SETUP`、描述符计数、异步等待与 loop8 的循环体边界组合没有已验证样本。
- 只凭 VMEM 的 E1 PASS 或个别 ALU 计数循环 PASS，无法证明：
  1. TMA 循环在 count=0 时不发起/不悬挂；2. 循环体中的 TMA load/store 与 sync 的配对；
  3. 迭代上界与输出只写前 count 行的契约；4. guard 能静态、逐词地拒绝任何偏离模板的 ELF。
- 在这些条件未满足前，继续生成 loop8/类似 ELF 只会增加未入册的高风险 ELF；违反
  AGENTS“未验证 ISA 模式不得上机”的红线。

## 4. 可选的下一步：最小探针 D（仅设计，未生成 ELF）

来源：`notes/xmnpu-p2-gemm-ab2b.md`、`notes/xmnpu-p2-tma-cfg-decode.md` 的结论草稿。

- **目标**：在最小静态形状上验证三描述符组合中 B 描述符 `box8`（一次 8 行/8 个 B row）
  的实际行为，回答 AB2b 的“B 行映射”问题。
- **形状/ABI**：`M=1, K=8, N=512`，f32 累加，保留 DemoAdd 既有 ABI；不新编 `f00/f10`
  低字段；A/C 保持 `box1`，仅 B 用 `box8`，dispatch=1。
- **前置条件**：先补 guard 审查清单与离线 plan/ELF SHA 入册流程；确认 B box8 的 setup
  字段来源（不能猜）；生成后先静态/解释器校验；真机执行必须单窗、持设备锁、超时、
  记录 boot_id/root/健康检查，异常立即冻结并回滚。
- **批准门槛**：需要用户明确批准单窗设备实验；本笔记不构成设备执行授权，也未生成任何
  plan/ELF。

## 5. 状态与遗留

- 无代码/ELF/plan/guard 改动，无设备操作；本笔记只记录离线决策。
- `p2-parent-tma-loop` 仍为 pending；下一步若继续该线，负责人需先拿到探针 D 的单窗批准。
- P2 的离线主线建议转向 `p2-parent-codegen`（TileIR 代码生成覆盖 GEMM/Conv/Transpose），
  以在设备前先把可离线验证的代码生成能力推进。

## 6. 2026-12-28 用户批准后的离线复核（仍未生成探针 D）

- 用户 m27439 已批准 AB2b 探针 D 的单窗口设备实验；lead 随即复核 `notes/xmnpu-p2-gemm-ab2b.md`、
  `notes/xmnpu-p2-tma-cfg-decode.md`、`notes/xmnpu-p2-loop8-analysis.md`、`notes/xmnpu-p2-tma-loop-decision.md`
  及 `tools/xmnpu_p2_gemm_ab2.py` 的三描述符模板。
- 全仓文本扫描（排除 `mlvenv`/`.git`/worktree，共 8,944 个候选文件；识别 570 万余个三描述符 TMA 参数）
  未发现任何 `rows != 1` 的三描述符样本；唯一已知的非 box1 样本是 2 描述符 stock unary A/C 的 `box8`，
  其 setup 与 3 描述符 DemoAdd 模板的 A/B/C setup 字段不对称，不能作为 B box8 的安全外推依据。
- 结论：B 描述符 box8 的 `f00/f10/cfg` 低字段仍无可审计来源；按本笔记 §4 的
  “先确认字段来源（不能猜）”，**未生成任何探针 D 的 plan/ELF，未占用设备窗口，guard 未改**。
  本次批准的设备单窗暂不执行；下一步必须先取得 B box8 setup 的权威编码依据，或由用户明确改变该
  低字段反推策略后再做离线设计复核。
