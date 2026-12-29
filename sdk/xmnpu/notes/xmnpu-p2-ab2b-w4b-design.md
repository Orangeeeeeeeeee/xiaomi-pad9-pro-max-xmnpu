# xmnpu P2-AB2b-W4b 设计：K=8 方向（离线；不建议单节点 dispatch=8+K=8）

> **2026-12-29 更正注（Q105/Q110/Q111，R139 集成）**：本笔记含历史阶段判断；其中“M8N 生产默认/安全默认/推荐 M8N 生产化”等表述以 Q105/Q110 为准更正为：M8N 为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI，非当前生产默认）；通用 GEMM 默认仍 **Route A**。AB2b 全解/P0-B2' 未验证；Gate M2 未达成不变。

## 0. 结论
- **不建议**启动 W4b-full（单节点 dispatch=8 + K=8）设备窗口：H1（f(d)=d）下 block d 的 K 循环消费 B 行 d..d+7；d≥1 即越 8 行 tensor（d=7 读 14336 B 超），W4a 只证明 K=1 行 0 消费，未证明 K=8 安全；偏移施加位置也未解码，无法补偿。
- 推荐生产路径：**M8N**（8 节点 × dispatch=1 × K=8，已 16384/16384 bit-exact）通用化为 K-loop + C box1；不依赖 dispatch>1，避开未解语义。
- 可选 W4b-lite 仅作机制探针：dispatch=2 + K=2（B 行 d..d+1，d=1 行 1..2 全在界内），用于区分偏移施加位置与 accumulation 顺序；需新 K=2 ELF/合同，lead 单独批准，不阻塞生产。
- f00/f10/C box>1/B 窗口 0x8000 仍未解码（Q55 进行中）；任何字段变化必须等 Q55/权威证据，禁止盲猜。

## 1. 现状（W4a 已证）
- W4a PASS：dispatch=8,K=1,B box8，out 16384B sha `66878cb4…`，全 8 行 H1（row d=(2^(d+1),2^(d+1)*(d+2))），d=7 无 fault；runner pin `6cccfb7a…`/179896B，boot_id `26dedf3e…`。
- B8/M8N PASS：dispatch=1,K=8；B8 row0 2048B bit-exact；M8N 全 8 行 16384B bit-exact，oracle 为两步 f32 无 FMA。
- 未解：偏移施加位置（TMA 源 vs VMEM 读）、K>1×dispatch>1、C box>1/C_SETUP、f00/f10、B 窗口 0x8000、性能。

## 2. 不建议 W4b-full 的理由
1. OOB：H1 下 block d 消费 B 行 d..d+7；d=1 已到行 2，d=7 到行 14（越 7 行=14336 B），超出 8 行 tensor 与 ab 尾；K=1 时 OOB 行仅被搬运不消费，K=8 时被消费，风险显著升高。
2. 语义矛盾：若 dispatch 对 B 施加 +1 行，则 K=8 无法在 8 行 tensor 内完成；若不施加，则与 W3/W4a 观测（B 行=d）矛盾。当前无证据支持可补偿方案。
3. 生产无必要：M8N 已提供全 8 行 bit-exact K=8；生产 GEMM 可用 K-loop + C box1（conv 路径已 dev-verify）。
4. 未解字段：f00/f10/C box>1/B 窗口未解码，W4b-full 不会自动解码这些字段。

## 3. 替代方案
- **A. M8N 作为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）**：后续若接入需 IR/lowerer 发出 8 节点共享 B 布局（G-P0-1..4）；K=8 静态展开或 K-loop；C box1；声明 f16/f32 精度契约；性能受控 A/B（G-P2-1）。
- **B. W4b-lite（可选，非阻塞）**：dispatch=2 + K=2，B 行 d..d+1（d=1 行 1..2，全在界内），区分偏移施加位置与 accumulation 顺序；需新 K=2 ELF/合同，lead 单独批准。
- **C. 性能测量**：M8N vs conv GEMM 路径，同精度、多 run、固定频率；不作为正确性探针。

## 4. W4b-full 仅设计规格（不建议执行）
字段（与 W2/W3/W4a 同几何，仅 dispatch=8/K=8；K-loop 消费行 d..d+7）：

| 对象 | box/tensor | f00/f10 | 窗口 | 字节 |
|---|---|---|---|---|
| A | 1/8 | `0x1b010` | `[0x0000,0x0800)` | 0x800 |
| B | 8/8 | `0x10` | `[0x8000,0xC000)` | 0x4000 |
| C | 1/8 | `0x1006` | `[0x4000,0x4800)` | 0x800 |

shared `0x20000`；ab 32768 B；c 16384 B；block 512；dispatch 8；K 8；traversal 0。Plan（10 行，dispatch=8）：`buf ab 32768 zero` / `subbuf a ab 0 16384` / `subbuf b ab 16384 16384` / `buf c 16384 zero` / 单 node `dispatch=8`（其余同 W4a，ELF 复用 M8N 192 词 sha `fa430f55…`）。Oracle：**无安全 oracle**（d≥1 consumed rows 越界）；不提供 expected 与 PASS 判据。合同：新 marker `P2-AB2b-W4b`、新 plan SHA 门、非豁免码 `PLAN_AB2B_W4B_*` (8)；ELF SHA 复用 M8N；waived=18（复用 M8N ELF）或按新 ELF exact-SHA reviewed P1；旧合同零改动。

## 5. 安全分析
- OOB：H1 下 C 行 d≤7 在 c 缓冲内（无 C OOB）；B 消费行 d..d+7 越界（主要风险）；A 行 d 在界内。
- 挂死/超时：dispatch=8+B box8+K=8 未验证；timeout 30/flock/FROZEN/无重试。
- 描述符未知位：f00/f10/C box>1/B 窗口未解码；不得改字段。
- 单窗纪律：runner SHA pin `6cccfb7a…`（窗前沿持锁重测）、boot_id `26dedf3e…`、health before/after+transition、cleanup、证据目录、异常即停。
- 前置证据/阻塞：Q55 字段假设完成；C box>1/C_SETUP 参考或推导；f00/f10/B 窗口权威样本；M8N guard 合同合并；性能 A/B 基线。

## 6. 执行步骤（仅当 lead 明确要求 W4b-full）
1. ds 离线实现：生成器/runner/单测 + guard 新合同/marker/SHA 门/非豁免码；旧合同/SHA/waiver 零改动。
2. 静态 gate：strict PASS waived=18、`--no-waiver` FAIL 18、`--check/--dry-run` PASS、单测 PASS、runner `--check/--dry-run`。
3. 安全审计（Qwen/lead）+ lead 批准单窗。
4. 单窗：flock+timeout30+boot_id+runner SHA 重测+health+cleanup+证据；任一异常 fail-stop，不重试/不切换。
5. 验收：仅当全 8 行在界且无 fault 才可讨论；否则保留 M8N。

## 7. 参考
- W4a：`notes/xmnpu-p2-ab2b-w4a-design.md`、`notes/xmnpu-p2-ab2b-w4a.md`、`notes/xmnpu-p2-ab2b-w4a-prerequisites.md`、`notes/xmnpu-p2-ab2b-w4a-matrix-audit.md`
- W3：`notes/xmnpu-p2-ab2b-w3-design.md`；W2：`notes/xmnpu-p2-ab2b-w2-design.md`
- B8：`notes/xmnpu-p2-ab2b-b8-implementation.md`；M8N：`notes/xmnpu-p2-ab2b-m8n.md`；M8K8：`notes/xmnpu-p2-ab2b-m8k8-design.md`
- 生产差距：`notes/xmnpu-p2-ab2b-compiler-production-gaps.md`（Q47）
- guard：`tools/xmnpu_guard.py`；runner：`tools/npu/src/xmnpu_kgraph_run.cpp`
