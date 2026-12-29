# xmnpu 通用编译器演进路线图（2026-12-18）

现状：已具备玄戒 O3 NPU 的 `.mida` ELF/ISA/ABI 逆向、汇编器、自研内核库、图编译器、ONNX 子集前端，FSR4 4.0.2（i8/fp8/fast + GPU pre/post e2e）真机闭环；但仍是“静态图专用 + 手写/配方化内核”，不是通用编译器。
本路线图把“通用”拆成可验收的阶段，按 **P0 规格基座 → P1 算子与形状覆盖 → P2 通用内核代码生成 → P3 图优化/内存/调度 → P4 模型库与交付** 推进。

---

## 0. “通用”的目标定义（先冻结，避免范围漂移）

**v1.0 目标（建议默认口径）**
- 输入：ONNX（opset 13–17 子集），**静态 shape**（batch/分辨率编译期固定；有限动态维度可后置）。
- 精度：推理；f32/f16 浮点 + i8/u8/fp8 量化（支持 per-tensor / per-axis 对称量化）；不含训练、反向传播、控制流算子（If/Loop/Scan）。
- 算子族：Conv 通用族（1x1/3x3/NxN、stride/dilation、非对称 pad、group/depthwise、ConvTranspose）、GEMM/MatMul（含 bias/激活融合）、逐点广播（Add/Sub/Mul/Div/Min/Max/Pow/激活）、Reduce（Sum/Mean/Max）、Softmax/LayerNorm/BN、Reshape/Transpose/Concat/Split/Pad/Slice/Gather/Scatter、Resize（近邻/线性可选）、QuantizeLinear/DequantizeLinear/Cast。
- 交付：`xmnpu_compile model.onnx --shape NxHxWxC --precision ... [--verify]` CLI + Python API；生成 mida plan/ELF + 真机 runner；错误诊断与形状/类型校验；文档与 SDK。
- 验收（v1.0）：
  1. 真实模型库 ≥ 15 个（常见 CNN、轻量检测/分割/超分/MLP/ViT 级小模型）编译成功并真机运行；
  2. 正确性：浮点路线在声明的 atol/rtol 容差内（默认 0.02/0.02；mobilenetv2 0.05、candy/mosaic 0.6 为已声明特例）；严格 ≤2 ULP 作为诊断指标保留（当前全量 strict Fail；Path A 通用 f32 累加 conv 列为 v1.x，不阻断 v1.0——2026-12-28 Path C 裁定，见 notes/xmnpu-p4-ulp-fix.md §0）；量化路线逐位一致或按参考约定（含累加顺序声明）；
  3. 性能：相对当前手写 FSR4 链无系统性退化（图级目标：节点/plan/arena 显著下降，单图端到端延迟目标见 P3/P4）；
  4. 通用性：新模型只写 ONNX，不写算子配方；缺算子/形状时给出明确诊断而非崩溃。
- 非目标（v1.0 以外）：训练、任意动态 shape、自动并行多 NPU、复杂控制流、4K 实时性能。

**当前差距（相对 v1.0）**
- 前端：ONNX 子集 ~15 算子、无 shape/type 推导与广播、静态手写 IR。
- 算子：通用 conv/dwconv/GEMM/Transpose/Concat/Pad/Reduce/Softmax/Scatter 缺失或无约束受限；单 stock gather 仍限 K≤64（12-24 进展：前端可将 K>64 拆为转置+≤64 gather+concat，主机/guard 13/13 通过；12-24 12:22 冻结 K=70 f16 单 case 单窗真机 PASS，其余 K>64 shape/i8 未真机）。
- 后端：无通用 loop→tile IR→寄存器分配/调度/指令选择代码生成；内核均为手写汇编 DSL/模板补丁。
- 调度/内存：`GC.pack_arena`、`--split-nodes`、分块为已有链路的工程方案；缺通用 liveness 规划、权重常驻、异步流水、融合。
- ISA：部分指令/模式未完全解（d00 标量、mode=2 等）；控制流/异常语义需补全以支撑通用 codegen。

---

## 1. 阶段计划

### P0 规格与基座整理（0.5–1 周等效）
**目标**：把“通用”变成可测的验收清单，搭好编译入口与回归骨架。
- 任务
  1. 冻结本文件 §0 口径 + 目标模型清单（15 个）、精度与容差、性能指标。
  2. 模型库与 golden 工具：ONNX Runtime/Numpy 参考、输入固定种子、逐层/全输出对比、误差与性能报告 JSON。
  3. `xmnpu_compile` CLI 骨架（ONNX 加载 → IR v2 → plan/ELF → runner）与 Python API 约定。
  4. Graph IR v2（SSA、dtype/layout/attrs、常量节点、shape/type 字段）+ 诊断框架。
  5. ISA/ABI 缺口清单（控制流、d00/mode=2、scatter、异步 DMA 等）与静态验证/模拟器约束（防设备重启）。
- 验收：CLI 可编译现有 FSR4 等价图（回归保持）；模型库 3 个样例可加载并生成 IR；ISA 缺口表与验证守卫落地。
- 依赖：无（可立即开始）。

### P1 算子与形状覆盖（2–3 周等效，可与 P0 后半并行）
**目标**：补齐常见 CNN/ViT 静态图算子与形状约束，摆脱“只有 FSR4 可跑”。
- 任务（按优先级）
  1. **通用 Conv/DWConv**：stride≥2、dilation>1、非方核、非对称 pad、group；路线=相位解包 + exactconv/CT2D/stock conv 组合，或新自研通用 conv 内核；f16/i8/fp8 分别验证。移除“方核/对齐”硬约束。
  2. **GEMM/MatMul**：1x1 conv 映射 + 新分块 GEMM 内核（f16/f32/i8），支持 bias/激活融合；覆盖 MLP/注意力投影静态子集。
  3. **布局与数据搬移**：Transpose（任意 2D/4D 布局）、Concat（任意轴/多 dtype）、Pad/Constant、Split/Slice、2D copy、Gather K>64（多段循环；12-24 前端离线分段进展：主机 13/13+guard 13/13；12-24 12:22 冻结 K=70 f16 单 case 单窗真机 PASS，其余 K>64 未真机/未改单节点 K≤64 上限）、Scatter。
  4. **广播逐点与归约**：全区元素级（Add/Sub/Mul/Div/Min/Max/激活）、Reduce（sum/mean/max）、Softmax、LayerNorm/BN（先组合实现，后融合）。
  5. **量化/类型**：QuantizeLinear/DequantizeLinear、Cast、per-axis scales、f16↔f32↔i8/u8 转换、饱和度约定。
  6. **ONNX 前端 v2**：完整 importer（graph/initializer/attrs/opset）、shape/type 推导、广播推导、常量折叠、算子分解、校验与报错。
- 验收：每个新增算子/形状有本地 + 真机测试（误差表）；3–5 个真实 CNN/MLP 模型全链路真机跑通；无“仅手写 plan JSON”工作流。
- 风险：通用 conv/gemm 性能未知（受 15GB/s 访存与 launch 开销限制）；优先正确性后优化；每步真机持锁、先静态验证。

### P2 通用内核代码生成（3–5 周等效，最大技术难点）
**目标**：新算子不再逐个手写汇编，由 IR/loop 自动生成 xmnpu 内核。
- 任务
  1. **Tile IR / 生成式内核**：循环嵌套 + 分块（tiling）+ 内存布局 + 边界判定 + 内置原语（load/store/ALU/CVT/reduce/barrier）；生成器输出 xmnpu 汇编并组装 ELF，自动 kernel 缓存/hash。
  2. **代码生成后端**：向量寄存器分配、指令选择与调度、TMA/shared-memory 描述符规划、loop unroll/向量化（512 lane）；从逐点广播起步，再覆盖 reduce、GEMM、通用 conv（implicit GEMM）与 transpose。
  3. **ISA 补全**：控制流/模式/标量/异常与同步语义；仿真/边界测试；危险指令白名单/超时护栏。
  4. **互操作**：生成内核按现有图节点协议接入（`arg/tma/va`、arena），与 stock raw / 手写内核同图混跑。
- 验收：任意广播逐点图/Reduce 图无需手写内核即生成并逐位通过；至少 GEMM、Transpose、通用 Conv 各 1 类由生成器覆盖；生成内核性能 ≥ 手写内核的 70–80%；工具链回归 30/30 保持。
- 备选：若自研后端成本过高，先做“受限 loop 生成器 + 手写模板库”，把完全通用后端（可考虑 LLVM/MLIR 外挂）放到 v2.0 评估。

### P3 图优化 / 内存 / 调度通用化（2–4 周等效）
**目标**：把 `pack_arena`/`--split-nodes`/分块等工程补丁升级为通用图规划与调度。
- 任务
  1. **图级 Pass**：常量折叠、代数化简、算子分解/提升、量化传播、布局分配（物理 NHWC vs 内部通道块）、形状推导校验、子图切分（大图自动分段与拓扑保序）。
  2. **通用内存规划**：基于 liveness 的 arena/权重常驻/只读共享/zero 缓冲去重（替代特例规则）；目标：当前 FSR4 1080p plan 116MB/2.06GB arena 显著下降，通用模型不设固定大小假设。
  3. **融合与布局**：逐点链融合、conv+逐点（若硬件/epilogue 限制不可融则用自研融合内核）、量化-卷积融合；降低 launch 数与中间写回。
  4. **异步/流水/常驻**：双缓冲/权重常驻/输入零拷贝（dmabuf/VA）、常驻 runner 降低启动与 IO（目标把 FSR4 960 全链 verify 88s 中 ~78s 输入加载大幅压缩；1080p 真机可跑）。
  5. **调度/自动调优**：按 shape/精度选择 tile/block/chunk、CU/频率（440MHz 已够满带宽）、分块尺寸搜索小表。
- 验收：通用模型库内存峰值下降 ≥ 2×（相对未规划）；FSR4 1080p 真机可运行且单帧/端到端时间达设定目标；无 `--split-nodes` 手工规避需求（或自动分段）。

### P4 模型库验证、性能与交付（2–3 周等效）
**目标**：v1.0 验收与打包。
- 任务
  1. 模型库：≥15 个真实 ONNX（分类/检测/分割/超分/MLP/小 ViT），全部编译+真机跑通并出对比报告（误差、耗时、内存、节点数）。
  2. 性能基准：对照手写基线/ONNX Runtime（CPU/可用 GPU）/xnnl 路径；记录瓶颈（访存/launch/IO）与优化效果。
  3. 健壮性：随机算子组合测试、边界 shape、量化边界、错误诊断（不支持算子/动态维度/超限）、超时/设备恢复约束。
  4. 打包：`xmnpu_compile` CLI/API、README、notes、SDK（清理与版本快照）、CI（本地测试 + 真机冒烟脚本）。
- 验收：满足 §0 v1.0 验收 1–4；已知限制清单与复现命令完整。

---

## 2. 里程碑（Gate）

| 里程碑 | 内容 | 通过标准 |
|---|---|---|
| M0（P0） | 规格 + IR v2 + CLI 骨架 + 模型语料 | FSR4 回归不退化；CLI 能加载 3 个模型；ISA 缺口表落盘 |
| M1（P1） | 通用 Conv/GEMM/布局/归约/前端 v2 | ≥5 个真实 CNN/MLP 真机逐位/容差通过；各新算子有真机测试 |
| M2（P2） | 生成式内核（逐点→reduce→GEMM/Conv） | 新逐点/归约算子无需手写；生成内核性能 ≥ 手写 70–80% |
| M3（P3） | 通用内存/调度/融合/常驻 | 内存 ≥2× 改善；1080p FSR4 真机跑通；模型库无手工规避 |
| M4（P4） | v1.0 交付 | ≥15 模型全通过 + 性能基准 + SDK/文档/测试 |

**总投入估算**：相对当前 FSR4 移植（单链路）约 5–10 倍工程量；等效 1 名资深工程师 3–6 个月，在真机+并行代理条件下可压缩到约 4–8 周（视模型库规模、性能目标与 ISA 补齐顺利度）。关键路径：P2 通用代码生成 与 P1 通用 conv/GEMM；P0/P1 前半可立即并行启动。

---

## 3. 建议的首个冲刺（1 周内可见成果，不等待整体批准也可先做）

1. **立即（0.5–1 天）**：落地 `xmnpu_compile` CLI 骨架 + `tools/xmnpu_onnx_min.py` 扩展为模型级 importer（含 shape/type 推导雏形）；建立 3 模型烟雾测试（ResNet/MLP 小图 + FSR4 回归）。
2. **P1a（2–3 天）**：Transpose / Pad / Concat（通用轴/多 dtype）/ Split / Slice 原生节点；Gather K>64 多段化；把当前特定图的拼接/搬移手写逻辑收敛为通用节点。
3. **P1b（3–5 天）**：GEMM/MatMul（1x1 conv + 新分块内核）与广播逐点通用节点；Reduce Sum/Max + Softmax/LayerNorm 组合实现。
4. **P1c（并行，3–5 天）**：通用 Conv 变体（stride2/dilation/非方/asymmetric pad）先用相位+exactconv 组合打通，同时评估自研通用 conv 内核的必要性。
5. **P2 预研（并行，2–3 天）**：Tile IR / 生成式点逐内核原型（纯逐点 broadcast 起步），验证“生成内核 ≥ 手写 70%”路线可行后再扩大投入。

## 4. 依赖、风险与护栏

- **设备**：adb 192.168.233.158:5555（root+su）；界面可能锁屏/重启，需保持可恢复；只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`，不改系统分区；所有真机操作持 `.devlock`、超时、先静态验证（防重启事故）。
- **技术风险**：ISA 未知模式导致通用 codegen 阻塞；新 conv/gemm 性能受带宽/launch 限制；模型数值参考差异（累加顺序/量化舍入）需统一约定；动态 shape/控制流暂不纳入 v1.0 以控风险。
- **资源风险**：`sdk/xmnpu` 体积控制目标 274MB（`AGENTS.md` §5）。「已 274MB」为 2026-12-18 时点旧值；2026-12-28 实测口径（Q24 发布说明草稿 §2，`qwen/v1-release-notes` 分支 `bc06e24`）：主工作区 `sdk/xmnpu` 约 290M / 300,298,412 B（含本地未跟踪项，R108 计数校准 `e060a1b`），git tracked 体积以当轮 `tools/xmnpu_doc_counts.py --json` 输出为准。加入模型库/大产物后需继续剔除 tmp/大权重，或外置模型仓。
- **范围纪律**：每个 P 阶段有明确 gate；不在 v1.0 内追训练/动态图/多 NPU；新算子先正确性测试再加性能优化。

---

## 5. v1.x 更新计划（后续，不阻断 v1.0；2026-12-29 用户 m06044）

> 用户 m06044：「将广义ab2纳入后续1.x更新计划」。本节只追加 v1.x 计划，**不改变 v1.0 目标/验收/Gate/非目标**；v1.0 仍按固定 M8N 口径（Q136/R150，用户 m06037）收尾。

- **广义 AB2/AB2b 纳入 v1.x**：C box2/C box>1、f10/C_SETUP 位域语义、窗口 word size/base/上限（G2）、dispatch×box 写行映射（G3）、V3/高风险变体，以及解除固定 M=8/K=8/N=512/f32 的通用 GEMM/MatMul、通用 lowering/生产/性能/诊断。详见 `notes/xmnpu-v1x-ab2b-plan.md`。
- **与 v1.0 边界**：v1.0 只使用固定 M8N（8 节点×dispatch=1×K=8、B box8、C box1）；C box2/f10/窗口上限/通用 GEMM 为未证、非阻断项；v1.0 发布不依赖 X0–X4。
- **入口条件**：X0 权威模板/oracle/新 ELF 设计 → 离线验证/独立安全评审 → 设备单窗（仅批准后；不盲探/不重试）→ X3 通用 lowering → X4 生产/性能/诊断；任何设备实验遵守 AGENTS §2 红线。
- **状态**：已立项，未排期、未开始新探针/设备窗（2026-12-29）；Path A（通用 f32 累加 conv）与本轮广义 AB2 一并作为 v1.x backlog。
- **用户 m06165 裁定（2026-12-29）**：D1 浮点验收统一 Path C；D2 QA 26→30（QA runner 保持 ignored+命令文档化）；D3 批准 v1-perf 单窗 A/B；D4 接受 v1.0 草案+明确限制（验收 3/4 PARTIAL、M2 未达）；D5 M2 延后 v1.x；D6 R1c 保持 opt-in/默认 R2；D7 小体积报告 JSON 入 `models/reports/`；D8 固定 M8N 入 v1.0；D9 Z 支持=清晰诊断/错误处理，并入验收 4 不单列。v1.0 发布口径仍为草案+限制，最终发布/push 需另行授权。
