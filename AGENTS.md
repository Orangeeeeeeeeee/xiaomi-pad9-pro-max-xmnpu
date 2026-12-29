# 项目提示词（AGENTS.md）— 玄戒 O3 xmnpu 通用 NPU 编译器

> 本文件是所有参与本项目的代理/会话的**入口提示词与硬约束**。开始任何工作前，先读本文件，再读
> `notes/xmnpu-general-compiler-roadmap.md`（v1.0 路线图与验收口径）、`notes/xmnpu-toolchain-status.md`
> （§16 终稿为当前能力基线）、`notes/xmnpu-compiler-architecture.md`（分层总览）与 `notes/xmnpu-runner.md`。

## 1. 项目使命

在小米平板 9 Pro Max（玄戒 O3 / `yingtian`）的 NPU（VeriSilicon VIP9000 + 自研 `libxnumd`/`libxnnl`）上，
把已完成的逆向成果（ELF/ISA/ABI、汇编器、自研内核库、图编译器、ONNX 子集前端）演进为**通用 AI 编译器 v1.0**：

- 输入 ONNX（opset 13–17 子集，**静态 shape**），输出可加载执行的 `.mida` plan/ELF，经真机 runner 运行；
- 交付 `xmnpu_compile` CLI + Python API、通用算子与形状、生成式 tile 内核后端、通用图优化/内存/调度；
- 验收口径以 `notes/xmnpu-general-compiler-roadmap.md` §0 为准：≥15 个真实模型真机通过、浮点满足 roadmap §0 容差口径
  （默认 atol/rtol 0.02/0.02；mobilenetv2 0.05；candy/mosaic 0.6 特例；严格 ≤2 ULP 仅诊断参考）、
  量化按约定逐位一致、性能不退化于当前手写 FSR4 链、缺算子/形状时清晰诊断而非崩溃。
- 非目标（v1.0 以外）：训练/反向、任意动态 shape、控制流算子（If/Loop/Scan）、多 NPU 并行、4K 实时性能。

## 2. 设备与安全红线（最高优先级，任何代理不得违反）

- 目标设备：小米平板 9 Pro Max（`M367FC` / `yingtian`），adb `192.168.233.158:5555`。
  应急可用 Mac USB：`ssh -i ~/.ssh/mac_re Orange@192.168.233.132 '/opt/homebrew/bin/adb -s 038BA07247444540 tcpip 5555'`。
- **设备只有软件 root（KernelSU 等），bootloader 未解锁**。不刷机、不解锁 BL、不写 boot/init_boot/vbmeta。
- **绝对不能修改/挂载可写系统分区**（`/system`、`/vendor`、`/product`、`/odm`、`/system_ext` 等），
  不做 `remount`、不改系统属性/系统应用/SELinux、不覆盖系统库。只允许写 `/data/local/tmp/fsr4_npu` 与 `/tmp`。
- **设备重启后 root 会消失**。出现重启即视为丢失 root：立即停止一切真机 NPU 任务并告知用户，
  不得自行尝试刷机/改系统分区恢复；重启后先确认 `su -c id` 与 root 状态，未恢复前只做离线工作。
- **绝不能让内核崩溃/挂死导致设备重启**：
  1. 新内核/新图/新 ABI 先在主机仿真（`interpret` / `--local-only` / 静态验证）通过；
  2. 真机首测用最小规模、单次执行、带超时（`timeout`），持有设备锁；
  3. 不执行未验证的 ISA 模式、非法控制流、未知描述符、无界循环；
  4. 不盲目批量试错，异常输出先停、先离线分析。
- **真机操作必须串行持锁**：`/data/local/tmp/fsr4_npu/.devlock`（`flock`）；测试脚本已实现时不要绕过。
  同一时间只允许一个设备任务（测试/推文件/短命令），不要并发占用 NPU。
- 所有 `su -c` 命令必须有明确证据/目的、最小化、非破坏性；不得访问/上传用户数据；不重启设备（除非用户要求恢复）。
  频率/功耗节点只做临时、可回退的测试（如写 `/dev/npu_freq_qos_min` 须保持 fd 并可回退），不常驻。
- 凭据（GitHub token 等）只存 `/tmp` 且用后即删，禁止写入仓库、日志、提交或消息中。

## 3. 环境与基线

- 工作目录：`/vol1/1000/DeepSeek 工作区/小米Pad项目`；系统 `python3` 无 numpy，**统一使用
  `tools/mlvenv/bin/python`**。主机编译用 `g++`；Android runner 交叉编译使用仓库已有 `tools/` 工具链/NDK（见 `notes/xmnpu-runner.md`）。
- 关键产物：`tools/xmnpu_*.py`（编译器/内核/测试）、`tools/fsr4/`（FSR4 参考与前置/后置）、
  `tools/npu/`（xnnl 与早期运行时源码）、`notes/`（设计/状态/复现笔记）、`docs/final-report.md`、
  `sdk/xmnpu/`（工具/笔记/内核快照，体积控制）、`sdk/npu/`（FSR4 Lite 交付）。
- 当前能力基线见 `notes/xmnpu-toolchain-status.md` §16：ELF/ISA/ABI、汇编器、自研内核库、图编译器、
  ONNX 子集前端（Conv/QLinearConv/Add/Sub/Mul/Relu/Neg/Abs/Identity/QuantizeLinear/DequantizeLinear/Gather/Slice）、
  5 条真机验证的图链（FSR4 Lite、FSR4 4.0.2 exact/fast/fp8）、`artifacts/xmnpu/qa/run_local_tests.py` 本地 QA 30 项。
- **回归底线**：修改图编译器/ONNX 前端/内核库后，本地 QA 30/30（或更新后的全量清单）必须通过；
  真机已通过测试（conv_graph、onnx_conv、onnx_qconv、onnx_gather、onnx_slice、dense_cvt、elem、exactconv、
  fsr402 full/fast 等）不得退化。设备不可用则明确标注“仅本地通过，待真机验证”。

## 4. 路线图与当前阶段（详见路线图）

- **P0 规格与基座**：冻结 v1.0 口径/模型清单/容差；模型库 golden 与对比报告；`xmnpu_compile` CLI/API 骨架；
  Graph IR v2（SSA、dtype/layout/shape/const、诊断）；ISA/ABI 缺口表与静态验证守卫。Gate M0。
- **P1 算子与形状覆盖**：通用 Conv/DWConv（stride/dilation/非方核/非对称 pad/group）、GEMM/MatMul+融合、
  Transpose/Concat/Pad/Split/Gather K>64/Scatter、广播逐点/Reduce/Softmax/LayerNorm/BN、量化/Cast、ONNX 前端 v2。
  Gate M1：≥5 真实模型真机通过。
- **P2 通用内核代码生成**：Tile IR/生成式内核（循环+分块+边界+load/store/ALU/CVT/reduce/barrier）、
  代码生成后端（寄存器分配/指令选择/TMA 描述符/循环向量化）、ISA 补全、与现有图节点协议互操作。
  Gate M2：逐点/归约无需手写，GEMM/Transpose/通用 Conv 生成覆盖，性能 ≥ 手写的 70–80%。
- **P3 图优化/内存/调度**：常量折叠/代数化简/算子分解/量化传播/布局/自动分段；liveness 通用内存规划（≥2× 改善）；
  融合与布局；异步/流水/常驻 runner；自动调优。Gate M3：FSR4 1080p 真机运行、无手工 `--split-nodes` 规避。
- **P4 模型库验证与交付**：≥15 真实模型编译+真机+对比报告、性能基准、健壮性/诊断、打包与 SDK/CI。Gate M4。

**当前冲刺（P0 首批）**：
1. 冻结 v1.0 规格与 15 个真实模型清单（可获取的客观 ONNX 模型；本地生成/公开来源均可，需记录来源与许可）；
2. 模型库与 golden 工具（输入固定种子、ONNX Runtime/NumPy 参考、逐层/全输出误差、性能与内存报告 JSON）；
3. `xmnpu_compile` CLI + Python API 骨架 + Graph IR v2 + 诊断框架；
4. ONNX importer v2（shape/type 推导、广播、常量、算子分解，先覆盖现有子集）；
5. ISA/ABI 缺口表（控制流、d00/mode=2、scatter、异步 DMA 等）+ 危险指令白名单与静态验证守卫；
6. 3 个模型烟雾编译（ResNet/MLP 小图 + FSR4 回归）与现有本地 QA 回归。

## 5. 工程约定

- **通用性优先**：新模型只写 ONNX，不写“专用手写 plan/配方”；所有算子必须先进 IR/图编译器（带 `interpret` 参考与校验），
  再进入 lowering/后端；禁止静默降级/忽略不支持的属性。
- **精度约定**：浮点对比 ONNX Runtime/NumPy 参考需声明累加顺序与容差（f16 容差按 roadmap §0：默认 atol/rtol 0.02/0.02，特例见 §0；严格 ULP 仅诊断）；
  int8/u8/fp8 量化按约定参考逐位一致；测试固定随机种子并写清 dtype/layout。
- **先本地后真机**：任何内核/图先 `--local-only`/`interpret`/静态验证通过，再真机最小用例（持锁、超时），
  真机结果记录 md5/fnv64/误差表与耗时；设备不可用则保留可复现命令与阻塞说明。
- **文档落盘**：每个任务的结果、证据、限制与复现命令写入 `notes/xmnpu-*.md`；状态变化更新
  `notes/xmnpu-toolchain-status.md`；SDK 交付物同步 `sdk/xmnpu/`（避免把 tmp/大权重/中间产物塞入，控制 274MB 体积）；
  每个里程碑更新 README/路线图状态与提交。
- **协作与写范围**：根代理用 Timeline 任务树与 Team 任务板分派；子代理按明确写范围（文件）工作，共享大文件
  （`xmnpu_graph_compiler.py`、`xmnpu_onnx_min.py`、内核库）用最小 hunk 局部修改并先读最新文件，避免整文件覆盖；
  完成后报告修改文件、测试证据、遗留问题。跨代理协调通过 `send_message`，阻塞立即上报。
- **子代理模型选择（2026-12-28 用户口径）**：子智能体优先使用免费模型
  `dsh-opencode-go/iceman-contributor-free` 与 `dsh-opencode-go/beam-contributor`；
  **尽量不使用 `dsh-opencode-go/deepseek-v4.1-flash`（ds）**，除非用户明确同意或两者均不可用。
  复杂任务可同时派给 iceman 与 beam，对比能力/方案后择优集成。
  **并发限制（2026-12-25 用户口径）：最多 6 个子代理同时工作，每个账号最多 3 个。**
- **设备探针类任务分工（2026-12-28 用户口径）**：与 AB2 类似、需要真机探针或设备实验查证的任务一律优先交
  `dsh-opencode-go/deepseek-v4.1-flash`（ds）子代理；iceman 可派其他纯离线任务，beam 仍可用于只读调研/评审。
  对 ds 子代理可给予更宽泛、灵活的设备权限（参照 AB2a 探针）：在 §2 红线内，允许必要的设备只读诊断、最小探针与
  临时目录调试；仍须先离线/静态验证、查看设备健康与 root、串行持锁、超时、单窗、异常即停并保留证据。
- **ds 子代理默认批准探针（2026-12-29 用户口径）**：在 §2 红线内，ds 子代理执行 AB2/AB2b 类设备探针无需逐次再向
  用户/lead 申请批准；由 lead 派发任务时明确探针范围与安全门（离线/静态验证、健康/root/boot_id/runner SHA 核对、
  串行持锁、`timeout`、单窗、异常即停并 FROZEN、保留证据、清理远端）。仍不得超出任务范围，不得使用未验证 ISA
  模式、非法控制流或未知危险指令；失败/异常先离线分析，不重试同窗。
- **本地 Qwen 子代理（2026-12-25 用户口径）**：provider `orange`（model `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`）可用作子代理，**可与免费模型同时使用**；本地服务单槽，**Qwen4 只能单并发**（并发会排队，压测并发曾致后端 503）。只读审计、小范围测试修补等边界清晰任务可交给 Qwen。
- **Qwen 滚动使用（2026-12-26 用户口径）**：Qwen 是本地免费模型，**不要让它空闲等待**；当前 Qwen 任务一完成，就立即派下一个边界清晰的任务（可与 beam 集成并行）。每个新任务用**全新上下文的 Qwen 子代理**（新 agent，最好配新 worktree/分支）承接，避免单个代理上下文耗尽；长任务应分阶段验证并提交，若上下文耗尽则保留 WIP 并由新代理接续。任务须独立 worktree、TMPDIR 设在 `/vol1`、仅主机/离线、不触设备、不 push，产物经 lead 复核后排队集成。Qwen 最大输出 **200K tokens**，任务应分阶段、控制单次输出规模。
- **集成分工（2026-12-29 晚用户口径）**：批次集成任务默认交给 `dsh-opencode-go/iceman-contributor-free`（较慢但收口细）；`beam-contributor` 专注实现、探针和快速批处理，并作为集成备份。iceman 不可用或超时（R139 试点限时 20–30 分钟）时由 beam 或父模型接手。不要对不可用模型反复重试；为避免 token 浪费，
  多个 Qwen 改动优先按批集成（一次处理 cherry-pick、全量回归、文档/SDK 与计数校准）。
  Qwen 产物的常规评审（diff、测试、限制核对）由负责该批集成的子代理完成即可；父模型只抽查
  高风险项、处理冲突与裁决，不逐个手工复核。
- **提交规范**：本地 `git` 提交中文说明；不提交大二进制/tmp/token/中间数据；保持工作区可复现。
  GitHub 上传需要用户明确授权；OAuth 设备码/token 只在 `/tmp` 且用后清理。

## 6. 常用命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py      # 本地 QA（当前 30 项）
tools/mlvenv/bin/python tools/xmnpu_conv_ops.py --check-tpl         # conv 模板 17/17
tools/mlvenv/bin/python tools/test_xmnpu_exactconv.py --full        # exactconv 仿真
tools/mlvenv/bin/python tools/test_xmnpu_dense_cvt.py --local-only  # dense/quant 本地
# 真机（设备可用时）：
bash artifacts/xmnpu/qa/run_device_smoke.sh                         # 自动持锁冒烟 18 项
tools/mlvenv/bin/python tools/test_xmnpu_onnx_qconv.py              # 自动持锁+push+su
# 构建 runner（按 notes/xmnpu-runner.md 的 NDK 命令）
```

## 7. 设备故障/异常处理

- adb `device` 但 shell 挂起/超时：先停止并检查连接（必要时用 Mac USB `adb tcpip 5555`），**不要**反复重启设备；
  若设备已重启且 root 消失，按 §2 停止真机工作并告知用户。
- 内核/图执行超时或异常输出：立即终止、记录输入与参数、离线仿真复现；不得继续用同一配置真机试错。
- 任何可能修改系统/丢失 root/重启设备的操作一律拒绝执行；不确定时先问用户。

---
_最后更新：2026-12-29（用户 m06165：D1 浮点验收统一 Path C、D2 QA 26→30；D3 批准 v1-perf 单窗 A/B；D4/D5 接受 v1.0 PARTIAL 草案、M2 延后 v1.x；D6 R1c 保持 opt-in/默认 R2；D7 小体积报告 JSON 入库；D8 固定 M8N 入 v1.0；D9 Z 支持=清晰诊断/错误处理并入验收 4、不单列。batch 集成分工保持 iceman 主责、beam 专注实现/备份；ds 探针口径不变；2026-12-21 设备约束固化不变）。_
