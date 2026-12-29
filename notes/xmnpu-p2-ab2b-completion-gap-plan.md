# P2 AB2b 完成定义/剩余缺口与推进顺序（Q102，主机只读）

> **2026-12-29 更正注（Q105/Q110/Q111，R139 集成）**：本笔记含历史阶段判断；其中“M8N 生产默认/安全默认/推荐 M8N 生产化”等表述以 Q105/Q110 为准更正为：M8N 为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI，非当前生产默认）；通用 GEMM 默认仍 **Route A**。AB2b 全解/P0-B2' 未验证；Gate M2 未达成不变。

> 2026-12-29；本地 Qwen 子代理，主机只读/离线；不触设备、不改代码/工具/阈值/判定、不 push；仅新增本笔记。
> 工作树 `.worktrees/qwen_ab2b_completion_plan`，分支 `qwen/p2-ab2b-completion-plan`，基线 main `102a874`（R136）。
> 背景：用户要求“AB2 完整实现后再 v1.0”（m04387），并批准 P0-B C box2 单窗（m04376）；ds4.1 在另一工作树并发执行 P0-B 单窗——本笔记不预判其结果、不读/改其工作树。

## 1. 已证事实/仍缺证据

| 项 | 状态 | 依据 |
|---|---|---|
| AB2a 3-desc ABI（box1+dispatch=8，C 8 行） | 设备 PASS | ledger §1.1 |
| B8 B box8+K=8+dispatch=1 row0；M8N 8 节点全 8 行 bit-exact | 设备 PASS | ledger §1.3/§1.5 |
| W3（d=2,K=1 H1）/ W4a（d=8,K=1 全 8 行）/ P0-D-safe（d=2,K=2） | 设备 PASS | ledger §1.7/§1.8/§1.9 |
| W2 row1=3*B1；P0-A V1 garbage_or_nan（证 B f00 高位为功能字段） | 设备 FAIL（负证据） | ledger §1.6/§1.10；p0a-v1-failure-review |
| f00/f10 位域语义（G1）；C box>1/C_SETUP 零样本（G4，C8 blocked） | 未解码/零样本 | cbox-gt1-repo-scan；bell-apk-npu-scan；Q100 复核 |
| 硬件窗口 size 上限（G2）；窗口字 hi32 角色 tag / A lo32=0x1b | 未知 | window-hold-reassessment；ledger §9.4/§9.5 |
| dispatch×box 泛化 / K>8 / FMA（G3）；rows1..7 语义 | 部分已证，泛化未证 | ledger §3；field-hypotheses §3 |
| runner 执行前远端 SHA 校验（G1 代码级）；AINR 复现（G7）；性能 A/B（G6）；SDK 入册（G8） | 未修/无真值/无对照/未入册 | ledger §5.1/§5/§8.5；production-gap §2 |

## 2. P0-B 单窗两种可能结果的含义（不预判 ds 结果）

- row0 exact + rows1..7 全零：plan-only 未改变 C_SETUP（仍 23 词/f10=0x1006/box1）；**不证明 box2 成功**；继续等 f10/窗口解码或权威样本，P0-B 维持暂缓。
- row0 exact + rows1..7 非零：可能 box2 写入或越合同写；冻结并离线比对 oracle；若匹配 box2 oracle 则为 C_SETUP 支持 box2 证据，合同需修订（rows1..7 纳入比较）；若越界写则冻结离线分析。
- row0 mismatch / rc≠0 / timeout / 挂死 / 健康异常：冻结并停，C_SETUP/窗口不支持；离线分析，不重试、不切变体。
- 无论结果：仅单窗、attempts=1、失败 FROZEN、证据落盘；P0-B 不得改 C_SETUP/f10/窗口。

## 3. 达到“AB2 完整实现”还缺什么与最小推进顺序

必须项：f00/f10 语义（G1）、C box>1/C_SETUP 依据（G4）、窗口 size 上限（G2）、dispatch×box 泛化（G3）、runner SHA 门修复、文档/SDK 入册（G8）。后续项：性能 A/B（G6）、AINR 复现（G7）、K>8/split-K、FMA、M>8/其它宽度。

最小顺序（主机静态/离线优先；设备探针需 lead/用户批准、只读/单窗；本计划不构成批准）：
1. [执行中] P0-B 单窗（ds4.1，用户 m04376 批准）→ 按 §2 矩阵解读。
2. [离线] f00/f10/窗口字位域表构建：Q88/Q89/Q95 静态证据 + objdump MIBoxTmaLsArgsInit/Update（不执行内核）。
3. [离线] 若仍不解：设计只读设备 dump（MIBoxTmaLsArgs 0x40B）或厂商 AINR 样本获取——需 lead/用户批准、ds 子代理、持锁、只读、单窗。
4. [窗语义确定后] 再评 P0-B box2→box4/8 与 P0-C 基址；V3 暂不批准、V2 deferred（禁排窗）。
5. [离线] M8N 生产化设计（Route A conv GEMM 已 dev-verify 单窗 PASS，ledger §8.4 f16 max_abs≈1.36e-3；Route B IR/lowerer 8 节点共享 B，Q47 G-P0-1..4）。
停线：NaN/Inf/garbage、OOB/hang、health/boot_id 变化、需改 guard SHA/waiver/合同、连续≥2 异常。

## 4. 生产化/验收关系

- AB2b 为固定几何手写探针，不能作通用生产 GEMM；M8N 为探针专用/opt-in 生产替代候选（dispatch=1 避开未解语义，非生产默认；Q105/Q110/Q111）；Route A（MatMul→1×1 conv f16）为通用 GEMM 默认路线。
- Gate M2 未达成：GEMM/Transpose/通用 Conv 生成式代码生成缺失；TMA 探针不构成 GEMM 生成覆盖；v1.0 验收 3 PARTIAL 维持。
- “AB2b 全解”必须项：G1/G4/G2/G3 + runner SHA 门 + G8 入册；G6/G7/K>8/FMA 可列后续。
- 不夸大：单窗 PASS 为受控事实，非生产可用；不写入验收口径。

## 5. 限制与未决问题

- 本笔记为主机只读计划，不构成设备批准；P0-B 结果未知（ds4.1 执行中），本笔记不预判。
- 盲区与未决：设备端样本未扫、>20MB 大文件未穷尽、部分 APK blob 未提取（Q98/Q99 零命中不构成“绝对不存在”）；f00/f10 全语义、B box8 权威样本、窗口 hi32/size 上限、A lo32=0x1b、MIBoxTmaLsArgs E/F/I/J/K/L 映射、dispatch 泛化、K>8、FMA、C box>1 patch（内核模板层静态不可证）。
- 设备探针按 AGENTS §5（2026-12-29 口径）：ds 子代理在 §2 红线内默认批准，lead 派发时定范围与安全门；本笔记不改变该口径。
