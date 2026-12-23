# xmnpu 资产通用性再审计（2026-12-23）

> 任务：`audit-generality`（用户 2026-12-22 要求“重新审计一下现有资产，离真正的通用还有多远”）。
> 方法：只读清点代码/测试/模型库/notes/报告 + 核对最新真机证据；不触设备（本审计期间唯一真机事件为已记录的
> R1 1080p 窗口与 P-G1 count=1 窗口失败，见 §4）。审计时工作区位于 `cbcc3a2` + Round 1/2/3 未提交改动。
>
> **2026-12-23 09:22 重要更新（待真机确认）**：kc-asm 发现全部 TMA/GEMM 计数循环探针连续失败的共同根因是
> `.k_abi` dsmem 单位（1 KiB）与 `xmnpu_asm.kernel_def(dsmem=...)`（字节）混用：v1/v2a/v3a/P-G1/静态 GEMM 的
> ELF `.bss` 仅 `0x80`（128B）而 ABI 声明 dsmem=128（128 KiB），stock A/C setup 绑定 0x800/0x20000 窗口越界。
> lead 扫描 `artifacts/xmnpu/**/*.elf` 确认 8 个坏 ELF（见 `notes/xmnpu-p2-tmaloop-v4.md §1`）。v4 四探针已修复为
> `.bss=0x020000`、本地 169 passed（`notes/xmnpu-p2-tmaloop-v4.md`）；待 kc-guard2 task-115 登记（含 `.bss`/ABI
> 不变量检查）与单次真机窗口确认。若 cleanup2 真机 PASS，则 §0“计数循环/TMA 语义未打通”的主要阻塞应降级为
> “bss 配置 bug + cleanup/sync 差异待收敛”；R1 与 int8 集成两项阻塞不变。

## 0. 一页结论

| 问题 | 结论 |
|---|---|
| 现在能用吗？ | **能**：18 个注册模型（15 个 f16 CNN 真机 PASS、2 个 int8 仅离线语义、1 个 tinyyolov3 v1 非目标）；FSR4 4.0.2 1080p 真机 14/14 逐位一致；`xmnpu_compile` CLI/API、IR v2、ONNX importer、诊断、guard 可用。 |
| 是“通用 AI 编译器 v1.0”吗？ | **不是完整态**。准确口径：**“静态 shape、f16 为主、15 个 ONNX Model Zoo 视觉 CNN 子集可用的编译器 + int8 垂直切片原型”**。验收口径 1 PASS，2/3/4 均 PARTIAL（见 `notes/xmnpu-v1-acceptance.md` §0，但该文档部分数字已过期，见 §5）。 |
| 离真正的通用还有多远？ | 分层看：L0 工具链/实验平台 **强**；L1 f16 静态 CNN 子集 **可用**；L2 生成式内核后端 **早期**（循环/TMA 真机全部未通过，GEMM/Conv/Transpose 仍手写/stock）；L3 int8 整图量化 **仅垂直切片**；L4 动态 shape/控制流/非 CNN 模型/生态 **未开始**（v1 范围外）。 |
| 最关键的 3 个阻塞 | ① **计数循环/TMA-in-loop 语义未打通**：v2a（输出全零）、v3a（StreamSync=14）、P-G1 count1（StreamSync=10，3.8s）连续真机 FAIL，均共享 stock unary/TMA/循环骨架 → GEMM/通用循环代码生成无法落地；② **常驻 runner R1 新路径 SIGSEGV**（1080p 真机，0 帧输出）→ P3 主要性能收益未交付；③ **int8 整图集成 `E_INT8_COMPILE_NOTIMPL` 未解除**（两 int8 模型不能 compile/真机）。 |

## 1. 资产清点（实测）

- 规模：`tools/*.py` **186** 个；`tools/test_xmnpu*.py` **76** 个、`def test_` **291** 个；`notes/*.md` **174** 篇（新增本文件后 175 篇）；
  `models/models.json` 注册 **18** 个模型（15 个 f16 真机 PASS，mobile/shuffle int8 仅离线语义 0 mismatch，
  tinyyolov3 因 Loop/NMS 为 v1 非目标）。
- 测试基线（本审计时复跑或核对）：QA `run_local_tests.py` **26/26 PASS**（~38s）；`test_xmnpu_guard.py`
  **184/184 PASS**；`test_xmnpu_preflight.py` **65/65 PASS**；`test_xmnpu_p2_gemm_probe.py` 119/119 PASS；
  robustness 23/23；p3_compare 17/17。
- 静态表达能力：`xmnpu_ir.IR_OPS` 接受 **75** 个 op；`xmnpu_lowering.lowering_ops()` 静态表 **33** 个。
  其余 42 个 IR 接受的 op 无 lowering 条目：其中 int8 子集有独立原型/切片（QLinearConv/QDQ/QLinearAdd/
  QGAP/QLinearMatMul 等，见 §3），多数会得到 `E_UNSUPPORTED_OP` 类诊断；另如 Abs/Neg/Min/Max/Gather 等
  在历史 P0 路径/旧图编译器可用，但不在 P1 的 `lowering_ops()` 表内 → **“IR 接受 ≠ 可端到端编译”**，
  这是最容易被高估的指标。
- 设备证据（均已有归档）：
  - M1 15/15 f16 模型真机 PASS（`models/reports/p4_device_20261222_100852.json`，10:08–10:18，fail=0）；
  - FSR4 4.0.2 1080p 14/14 逐位 0 mismatch、62 段自动分段、device 167.9s / 总 196.2s
    （`models/reports/p3_fsr4_1080p_device_3.json`）；960x544 14/14、88.9s；
  - memplan 写覆盖证明修复后默认 15 模型 top buf **6093.2→1482.3 MB（4.11×）**，15/15 本地 e2e 逐位一致，
    真机抽验 6/6 PASS（`models/reports/p3_memplan_spotcheck_2.json`）；旧 regions 实验（5.03×）真机 FAIL，
    默认关闭；
  - int8：v480 垂直切片（exactconv_int8→merge→DD quant）真机 PASS；DD quant 内核 3 探针真机 PASS
    （20:45–20:54，0 mismatch，仅覆盖该 3 个 plan/输入）；mobile/shuffle 整模型 **未 compile**；
  - P-G1 count=1 FAIL（08:14，`LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 3806.604 ms`，无输出）；
  - R1 1080p FAIL（08:08，`RUNNER_EXIT=139` SIGSEGV，日志打印 `plan: … nodes=185541 edges=558244
    bufs=353855` 后崩溃，0/14×3 帧）。
- 设备健康：`boot_id` `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、KernelSU root uid=0、无改系统分区记录。

## 2. 分层差距（对照 roadmap §0/P0–P4）

### P0 规格与基座 —— 已完成且证据充分
- 规格/模型库/IR v2/`xmnpu_compile`/诊断/robustness/guard+preflight/QA 齐备；错误码与 diagnostics 可读；
  模型来源/许可（`models/sources.json`）、golden/报告 JSON 可复现。**这是当前最扎实的一层。**

### P1 算子与形状 —— f16 CNN 子集可用，int8 与算子覆盖不完整
- 15 个真实模型全流程 ONNX→IR→plan→真机，无手写 plan；conv 几何（宽度 pad、p5+p6+p7 限制、K=1/方核）
  已通用化并带 fail-closed 守卫。
- 但 18 模型全部是 ONNX Model Zoo 的视觉 CNN（分类/检测/超分/风格/情绪），**没有** Transformer/ViT/LLM/
  分割/带控制流模型；没有动态 shape（v1 明确非目标）；没有 NHWC 输入/通用 Transpose 链的完整追踪证据；
  部分模型靠专用 handle（如 pixel shuffle、LRN/Softmax 专用核、GoogLeNet 的 fma→elem_affine 替换）。
- int8：语义 lowering+interpret（mobile 69 nodes/shuffle 189 nodes bitwise 0/1000）、QDQ/QAdd/QGAP/QMM
  离线原型、v480 垂直切片与 DD quant 内核真机 PASS；**整模型 compile 仍被 `E_INT8_COMPILE_NOTIMPL` 阻断**；
  Shuffle/ReduceMean/MaxPool(u8)/Transpose(u8)/Split(u8) 等整图所需 op 无实现；per-channel 通用化、
  通用 i8/u8 QConv 设备核未验证。**验收 2（量化逐位）仅垂直切片成立，整模型不成立。**

### P2 通用内核代码生成 —— 早期，循环/TMA 是关键阻塞
- 已真机 PASS：TileIR v1/v2/v2b（逐点/量化/reduce）、googlenet/densenet121 的 `--tile-backend tileir`、
  reduce_anyd 8/8（行带化 R>7，旧大 R fail-closed）、alu_loop 计数循环（无 TMA）、`row_fallback`。
- 未通过/未做：
  - TMA-in-loop：v2a 输出全零（`3c46ba06…`/`cbfbe116…`）、v3a control PASS 但 candidate StreamSync=14
    （12.07ms 无输出，已冻结）、P-G1（aluLoop 骨架+SMEM 动态偏移/外积）count=1 StreamSync=10
    （3.8s 无输出，已归档待冻结）。**共享的 stock-unary/TMA/计数循环/回边/同步序列从未真机
    PASS 过**；根因未定（kc-asm task-102）；静态展开对照 S1/S2/S3 仅设计（`notes/xmnpu-p2-gemm-probe.md` §9）。
  - GEMM/MatMul 生成内核、通用 Conv 生成内核、Transpose 生成内核、stride>1 通用化、性能 70–80% 对标
    **均未实现/未测**；当前 conv 仍走 stock `convSplitHW`/convgen，GEMM 走 1x1 conv/row_fallback，
    Transpose 走 copy2d/布局路径。M2 离“生成覆盖 GEMM/Conv/Transpose + 性能≥手写 70–80%”差距最大。
  - TileIR 限制：不支持 `loops_mode="loop"`、无循环指令、右操作数须 leaf、rows/width ≤65535、
    仅 f32/f16/u8/i8、未接所有 lowering ops；`tile_exp` 为 14 节点多项式链。

### P3 图优化/内存/调度 —— 内存有实质突破，融合/常驻未交付
- 已有：passes 框架（fold/simplify/identity/fuse/conv_affine/dce，`conv_affine` 需 opt-in）、自动分段
  （1080p 62 段，无手工 `--split-nodes`）、memplan 默认 4.11×（≥2× 达成，旧 1.67× 口径过期）、
  IO cache/pool/tar/批量（1080p -24.7%，960 -21.4%）、R0 runner `--timing`/`--quiet`（真机 A/B PASS）。
- 未达成：
  - **常驻 runner R1**：离线实现 + 12 项 host mock PASS，但真机 1080p 建图段 SIGSEGV；R1 预期第 2 帧起
    ~15.8–18.6s（对比 one-shot 103.99s runner）**未兑现**；需离线根因（kc-model task-112）后新候选/新窗口。
  - 融合：`conv_affine` 仅 opt-in（densenet121 可折 59 组/177 节点、理论省 168.8MB 读写；未实现单 kernel
    `FusedPointwise` 真机化）；Mul+Add/conv+BN 融合未落地默认路径；布局融合未做。
  - regions 5.03× 内存方案真机 FAIL（s_cwidth 读带 pad 全 payload、copy2d 少写 2 列）→ 默认关闭，
    仅作为实验记录/兼容别名；默认 memplan 4.11× 已替代其数值目标。
  - 异步/双缓冲/流水（R2/R3）、自动调优未开始。

### P4 模型库验证与交付 —— 可复现但样本窄、缺对照/CI
- 15/15 统一真机队列 + 报告 + robustness + 错误矩阵；但模型全是 CNN，无 ORT CPU/GPU 或手写基线对比
  （无法回答“相对通用基线多快/多准”）；无 CI 配置文件（仅有本地 QA/真机冒烟脚本）；SDK 快照与最终
  README/commit 未收尾；`tinyyolov3` 非目标诊断仍可更清晰（当前 Loop body `E_ATTR_VALUE`→应 `E_UNSUPPORTED_OP`）。

## 3. “通用”可信度与硬编码风险

- 模型均从 ONNX 进编译器（非手写 plan），这是真通用性的核心证据；但 all-CNN 样本使“transformer/"
  LLM/动态 shape”能力**完全未被测试**，不能从 15/15 推断通用。
- 15 个模型能过很大程度依赖针对缺口的逐项补齐（LRN/Softmax 专用核、fma→elem_affine 自动替换、
  conv 宽度 pad/几何守卫、pixel shuffle、row_fallback 等），方向合理（都进 IR/lowering 带 interpret 与
  守卫），但部分为“按模型驱动”的补丁式覆盖，泛化到新模型仍需逐个暴露缺口。
- 守卫/白名单：ELF/plan 精确 SHA + provenance 重放 + fail-closed 冻结（v2a/v3a/P-G1 均已按此流程），
  安全性与可审计性强；代价是新内核/新 plan 必须经过 guard 登记，开发迭代依赖 guard 同步。
- 文档存在口径漂移（见 §5），对“真实能力”的外部沟通风险高于技术风险。

## 4. 本审计期间发生的真机事件（均按红线执行）

- 2026-12-23 08:08 R1 1080p 窗口：SIGSEGV、无输出、健康正常、未重试、远端清理（`notes/xmnpu-p3-runner-r1.md §4.2`、
  status §30）。
- 2026-12-23 08:14 P-G1 count=1 窗口：runner rc=8、StreamSync=10 timeout、无输出、健康正常、未重试、
  count2/3 未跑（`notes/xmnpu-p2-gemm-probe.md §5/§8`、status §32）；guard 冻结由 kc-guard2 收尾。
- 无内核崩溃导致重启、无系统分区/root 改动。

## 5. 需修正的文档/声明（审计发现）

1. `README.md` L25：仍写 `guard 166/166、preflight 53/53`（应为 **184/184、65/65**）；L26 仍写
   “QDQ quant 严格 DD 除法待实现”（DD quant 内核已 3 探针真机 PASS 并登记）；L21 写 memplan 4.11×
   但 L26 又以待办口吻提 regions FAIL/修复，口径需统一。
2. `notes/xmnpu-v1-acceptance.md`：§3.1 仍写 guard 157/157、§3.5 仍写 DD quant 离线未真机、
   §3.9 写 SDK 为 12-18 快照；需按 Round 1 结果刷新（或标注“截至 12-22 16:xx”）。
3. `notes/xmnpu-toolchain-status.md`：kc-guard2 已修正并发节号并加 §31 补记；kc-elem 已加 §32；
   后续追加需避免重号（当前最新至 §32）。
4. `notes/xmnpu-p3-fusion.md`/`p3-fusion-next.md`：R1 状态需改为“真机 FAIL，待根因”（已由
   `runner-r1.md §4.2` 记录，但总结节尚未同步）。
5. SDK `sdk/xmnpu/`（281MB，快照 12-18）未包含 P0–P4/Round 1 新工具与 notes，需在最终提交前同步；
   工作区未提交改动较多（cbcc3a2 之后），需一次干净提交（push 需用户授权）。

## 6. 建议的补齐顺序（按收益/阻塞风险）

1. **P2 循环/TMA 根因（最高优先）**：kc-asm 继续 v2b（隔离 TMA setup/desc/sync low/count/回边）；同时先做
   无回边静态展开 S1（新 ELF/plan + guard 登记 + lead 窗口）判断共享 stock-unary+TMA 骨架是否可用；
   若 S1 FAIL → 转 `notes/xmnpu-p2-gemm-probe.md` §10 替代路径（静态展开小 K / row_fallback / stock 1x1
   conv 混合）；在动态循环打通前不要把 GEMM 生成内核作为默认路径。
2. **P3 R1 SIGSEGV 根因**：kc-model 离线对照 one-shot/reuse（62 段、185541 nodes、`--split-nodes 3000`、
   alias/句柄生命周期）→ 修复 + host mock 多段回归 → 新候选新窗口（先 960x544 小图 2 帧，再 1080p 3 帧，
   bitwise 对基线）。这是 1080p 196.2s 中最大可省项。
3. **P1 int8 整图集成**：重试 kc-ir（task-107）解除 `E_INT8_COMPILE_NOTIMPL`，先 mobile QDQ 整图
   compile+interpret 0 mismatch，再接 QAdd/GAP/QMM/QConv；补齐 int8 Shuffle/ReduceMean/MaxPool/
   Transpose/Split/Concat 原型与设备核；补 per-channel/通用 QConv 验证。验收口径 2 的“整模型逐位”才算真正达成。
4. **P2 生成内核与性能**：TileIR 扩 op/循环/动态 shape 受限支持；GEMM/Transpose/通用 Conv 生成；与手写
   基线做 A/B（目标 70–80%）。先有语义正确的生成 GEMM（K 小步）再接 lowering/GC。
5. **P3 融合与内存**：把 conv_affine 从 opt-in 推进到默认（先 densenet121 真实收益/densenet 62 组单 kernel
   可行性）；mul+add/BN 融合；regions 5.03× 修复若成本高则从文档/CLI 降级为实验特性；再做异步双缓冲。
6. **P4 真实性与交付**：加 3–5 个非 CNN/不同形状家族模型（可导出的小型 MLP/注意力/分割/检测无控制流）、
   ORT 基线对比、CI 配置；修正 README/acceptance/notes 数字；同步 SDK、清理未提交改动并提交（push 需授权）。

## 7. 附录：关键证据与复现

- 基线：`tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py`；`tools/test_xmnpu_guard.py`；
  `tools/test_xmnpu_preflight.py`；`tools/mlvenv/bin/python tools/xmnpu_compile.py --help`。
- 模型/设备：`models/reports/p4_device_20261222_100852.json`、`p3_fsr4_1080p_device_3.json`、
  `p3_memplan_spotcheck_2.json`、`models/reports/evidence/p3_fsr4_io_bench_20261222_175847/`。
- P-G1/R1 失败证据：`artifacts/xmnpu/p2gemm/evidence/`、`artifacts/xmnpu/p3fusion/evidence/r1_1080p_20261223_0808/`。
- 相关笔记：`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-final.md`、`notes/xmnpu-p2-gen-capability.md`、
  `notes/xmnpu-p2-gemm-probe.md`、`notes/xmnpu-p2-tmaloop-v3-audit.md`、`notes/xmnpu-p3-fusion-next.md`、
  `notes/xmnpu-p3-runner-r1.md`、`notes/xmnpu-int8-p1d-status.md`、`notes/xmnpu-guard.md`。
