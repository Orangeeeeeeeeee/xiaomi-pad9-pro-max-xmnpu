# xmnpu v1.x 更新计划：广义 AB2 / AB2b（2026-12-29）

> 依据：用户 m06044「将广义ab2纳入后续1.x更新计划」；Q136 `notes/xmnpu-p2-ab2b-completion-audit.md`（固定 M8N 口径 AB2b 四维完成，C box2/f10/窗口上限/通用 GEMM 未证非阻断）；用户 m06037（接受固定 M8N 口径、恢复 v1.0 收尾）。
> **本文件仅规划 v1.x 工作，不改变 v1.0 目标/验收/Gate/非目标；不阻断 v1.0 发布。**

## 1. 范围（广义 AB2 = v1.0 之外的后续扩展）
- **已有 v1.0（固定 M8N，不重开）**：M=8,K=8,N=512 f32、A[8,8]×B[8,512]→C[8,512]、8 节点×dispatch=1×K=8、B box8、C box1；ONNX 单节点 MatMul/Gemm opt-in `gemm_f32_m8k8_ab2b`；CLI/API 真实输入、input.bin、NaN/Inf/B 不一致/conv 守卫、57/57+16/16+QA30；冻结 plan `4293a675…`/ELF `fa430f55…`/expected `6a421aa8…`/input `b762a11c…`（设备证据 `20261229_004200`）。
- **v1.x 广义 AB2 目标**：
  1. TMA/AB2b 语义补全：C box2（多行 C tile）/C box>1 模板、`f10`/C_SETUP 位域语义、窗口 word 的 size/base/上限（含 G2 窗口上限）、dispatch×box 写行映射（G3）与 V3/高风险变体；
  2. 通用化：解除固定 M8/K=8/N=512/f32 限制，支持更多 GEMM/MatMul 形状、dtype、bias/转置/批处理与通用 lowering；与 Tile IR/P2 生成器路线对齐（不重走手写特例）；
  3. 生产化：通用部署路径、设备侧 production runner 的 CLI out_dir 直接消费（文件名/产物适配）、bundle 独立交付、性能/边界诊断扩展。
- **明确不在 v1.x 本计划**：不改 v1.0 验收阈值/Path C、不重开 M8N 已完成结论、不在无权威证据下重试探针2（C box2）；训练/反向/动态控制流等仍是非目标。

## 2. 已知证据 / 未证点（截至 2026-12-29）
- 已证：B8/M8K8（M8N）8 节点×dispatch1×K8/B box8/C box1 设备逐位通过；W3/W4a dispatch 偏移；P0-D-safe（dispatch2/K2/B box8/C box1，rows0..1 H1 精确、rows2..7 哨兵）；探针1（C box1+dispatch4）单窗 `dispatch_rows_ok`（rows0..3 H1 外推逐字节、rows4..7=0x55；G3 未否证；n=1）；host `build_tma_desc` 64B 描述符：C box1→box2 仅 p1[1]/p3[1] 低字节 0x0a/0x1c/0x24 1→2，A/B 不变，dispatch 不在描述符内；f10C 实际在 ELF 偏移 1232/词106=`0xf100000000001006`，winC 偏移1224/词105=`0xd2001f0100004000`（偏移520/词17 是 config 字不是 f10）；2-desc unary f10=0x100c/24 词，3-desc DemoAdd f10=0x1006/23 词，gather f10=0x1a00e/7 词（语义仍 suggested，.text 无消费点）；`updateWindowCfg` 不存在（0x640d7c 为 dtor ret），窗口 word 为 ELF 静态立即数。
- 未证/阻塞：C box2 正确性（无权威 box>1 模板；P0-B 原窗 row1 垃圾含 NaN，P0-B2' 单窗 box2_spill/FROZEN：rows0..1 H1 精确、row2 2042/2048 异常含 signaling NaN、rows3..7 未写；不重试）；f10/C_SETUP 语义；窗口 size 上限与 lo32=base 推断；G3 dispatch×box 写行映射仅单窗弱证；通用 GEMM/更多形状未实现；设备 production runner 经 CLI out_dir 实跑未做（仅文件适配缺口，非语义）。
- 已排除：在现有库存中扫描不到 C box>1/3-desc C_SETUP 权威样本（Q98–Q100）；不再用 `no_extra_write` 证 C box2、不重试同窗、不做 dispatch=8/多轮盲探。

## 3. 入口条件（任一工作包开始前必须满足）
1. 先离线/静态证据：权威模板/厂商文档/oracle/新 ELF 设计或主机仿真；明确可检验假设与失败分类；
2. 独立安全评审（beam+Qwen/lead）：几何/窗/分配/最大写端/越界/overrun 证明，guard/合同/expected 先定；
3. 新 ELF/新 ABI/未知描述符/模式必须离线仿真/静态验证通过，禁止未验证 ISA 模式/非法控制流/无界循环；
4. 真机仅单窗、持 `.devlock`、timeout、boot_id/root/runner SHA 核对、失败 FROZEN 不重试、保留证据、清远端；经用户/lead 明确批准（不套用已完成 M8N 的豁免）；
5. 任何设备改动仅 `/data/local/tmp/fsr4_npu` 与 `/tmp`；不碰系统分区/不重启/不刷机（AGENTS §2）。

## 4. 工作包与顺序（v1.x 待排期，不进入 v1.0）
- **X0 证据/模板**：厂商库/公开样本/新 ELF 设计找 C box>1 权威模板与 f10/C_SETUP/窗口语义；首选离线解码/仿真；无证据则停止（不盲探）。
- **X1 描述符/窗口契约**：明确 C box2 的 p1[1]/p3[1] 变化、窗口 size/base/上限、dispatch×box 行映射；形成合同/guard/expected/失败分类；独立评审。
- **X2 最小新 ELF/单窗验证（仅批准后）**：离线仿真→guard→单窗→复核；预期先证/否证 G2/G3/C box2/ f10 中的最小假设；失败即归档，不重试。
- **X3 通用 lowering/IR**：按 P2/Tile IR 路线扩展 GEMM/MatMul 形状/dtype/bias/转置/批处理；输出可复现 plan/ELF；与现有 opt-in M8N 并存、默认 conv 不回退。
- **X4 生产/性能/诊断**：CLI out_dir 直接消费（`plan.xkg`/`input.bin` 与 runner 文件名适配）、bundle 独立交付、泛化诊断、性能基线；SDK/CI/模型库补齐。
- 并行可做的纯离线项（不触设备）：Tile IR/AB2 描述符建模、oracle/仿真、文档/验收口径；优先级低于 v1.0 发布。

## 5. v1.x 验收口径（待用户确认后冻结）
- 每个新增 AB2 语义有权威证据或可复现设备结果；失败分类明确、fail-closed；
- 广义 GEMM/形状覆盖有本地+真机误差表（按声明精度/累加顺序）；默认路径无回归（QA 30/30 + 原有真机清单）；
- 性能不低于已声明基线；设备安全门全部满足；无手工特例/静默降级；文档/SDK/证据可复现。

## 6. 当前状态
- v1.0：固定 M8N（AB2b）完成，C box2/f10/窗口/通用 GEMM 未证非阻断（Q136/R150）；用户 m06037 接受固定 M8N 口径并恢复 v1.0 收尾。
- v1.x：本文件立项；**未开始新探针/未排设备窗/未改代码**；X0–X4 需按入口条件逐项批准。后续 1.x 更新计划将本文件作为广义 AB2 入口。
