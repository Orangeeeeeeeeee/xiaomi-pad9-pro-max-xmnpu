# xmnpu 通用 NPU 编译器 v1.0 发布说明（草案）

> **状态：草案，未获最终发布批准。** 本文档由只读审计生成（Q24，2026-12-28），供 lead/用户裁决。
> 基于 main `532a825`（Round109 集成）与截至 2026-12-28 的仓库证据；未触设备、未改代码/阈值/guard、未 push。
> 所有需要用户裁决的事项在各节显式标注（见 §7 发布决策清单）。

## 1. 一句话定位与范围

在小米平板 9 Pro Max（玄戒 O3 / `yingtian`，VeriSilicon VIP9000 + 自研 `libxnumd`/`libxnnl`）上，
输入 ONNX（opset 13–17 子集、**静态 shape**），经图编译器生成 `.mida` plan/ELF 并由真机 runner 执行的
通用 AI 编译器，交付 `xmnpu_compile` CLI + Python API。

**支持（v1.0 口径内）**：
- 推理精度 f32/f16；量化 i8/u8/fp8（per-tensor / per-axis 对称，zp=0）。
- 算子族：通用 Conv 族（stride/dilation/group/depthwise、非方核受 stock 约束）、GEMM/MatMul、
  广播逐点（Add/Sub/Mul/Min/Max）、Reduce、Softmax、LayerNorm、BatchNormalization、
  布局搬运（Transpose/Concat/Pad/Split/Gather/Slice）、Resize、QuantizeLinear/DequantizeLinear、Cast。
- 缺算子/形状时清晰诊断（`E_UNSUPPORTED_OP`/`E_LOWERING` 等）而非崩溃。

**不支持（roadmap §0 非目标，v1.0 以外）**：训练/反向、任意动态 shape、控制流算子（If/Loop/Scan）、
多 NPU 并行、4K 实时性能。

## 2. 交付物清单

| 交付物 | 路径 | 状态 |
|---|---|---|
| CLI + Python API | `tools/xmnpu_compile.py` | 已交付（P0 骨架，含诊断框架） |
| 图编译器 | `tools/xmnpu_graph_compiler.py`（JSON IR→plan，numpy `interpret` 参考） | 已交付 |
| ONNX 前端 | `tools/xmnpu_onnx_min.py`（子集）+ `tools/xmnpu_onnx_importer.py`（shape/type 推导、广播、常量、算子分解） | 已交付（子集口径） |
| 内核库/后端 | `tools/xmnpu_kernels_*.py`（tile/alu/param/cvt/quant/elem）、`tools/npu/`（xnnl 源码）、`tools/fsr4/`（FSR4 参考与前置/后置） | 已交付 |
| P2 生成式 tile 内核 | tileir 后端 | **部分**：仅覆盖 googlenet 1.08–1.57% 节点；GEMM/Transpose/通用 Conv 生成 MISSING（M2 未达） |
| P3 图优化/内存/调度 | memplan（自动内存规划）、自动分段、R2 `--reuse-stream`/R2M `--frames`/R1c cache-flush | **部分**：异步流水/常驻 runner 未交付 |
| 模型库 | `models/`（23 个 ONNX：15 f16 + 2 int8 + 5 合成非 CNN + 1 非目标 tinyyolov3）；`models/prepared/` 被 gitignore，需 `models/download_models.py` / `export_noncnn_models.py` 获取 | 已交付（模型文件不随仓分发） |
| SDK | `sdk/xmnpu/`（tracked 881 文件；worktree du 23M，主工作区 du 290M / 300,298,412 B，R108 计数校准 `e060a1b`；AGENTS.md 体积控制目标 274MB）；`sdk/npu/`（FSR4 Lite 交付，worktree 1.3M / 主工作区 105M） | 逐轮同步，**非单一快照**，最终签收待 lead |
| 文档入口 | 根 `README.md`、`docs/final-report.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-general-compiler-roadmap.md`、`sdk/xmnpu/README.md` + `CHANGELOG.md` | 已交付 |

## 3. 验收状态矩阵（roadmap §0 / acceptance §0 口径）

| 项 | 状态 | 证据与数字 | 缺口 |
|---|---|---|---|
| 验收 1：≥15 真实模型编译+真机 | **PASS** | 15 f16 模型 2026-12-28 真机 **15/15 PASS**（基线 main `260e716`，证据提交 `ba8f929`，16:20:04–16:30:22，`notes/xmnpu-p4-device-rerun-20261228.md`）；2 int8 整模型 diff=0/max_abs=0（2026-12-23，`models/reports/e2e_evidence_20261223/`）；真实模型合计 **17=15 f16+2 int8**；5 合成非 CNN 单列；tinyyolov3 非目标（Loop→`E_UNSUPPORTED_OP`） | 复跑 JSON 在 `artifacts/`（gitignore 未提交）；复跑仅覆盖 15 f16，不含 int8/合成 |
| 验收 2：浮点容差 | **PASS（Path C 口径）** | 声明 atol/rtol（默认 0.02/0.02；mobilenetv2 0.05、candy/mosaic 0.6 特例）；15 f16 fail_count=0；FSR4 1080p R2/R1c 14/14 逐位；int8 逐位一致；非 CNN 真机 5/5（0.02/0.02）。Path C 为用户 2026-12-28 裁定（m27439 授权） | strict ≤2 ULP 仅诊断且**全量 Fail**（Path A 列 v1.x）；**AGENTS.md §1 仍写"浮点 ≤1–2 ULP"未同步 Path C（冲突，需改文件授权）** |
| 验收 3：性能不退化于手写 FSR4 链 | **PARTIAL** | 1080p 自动 62 段 R2/R2M/R1c 真机 14/14；默认 memplan **4.11×**（6,093.2→1,482.3 MB，新默认真机抽验 6/6 PASS）；ORT CPU 单线程 f32 基线 23/23 ok（仅诊断）；`models/reports/p4_bench.json` 15 模型 plan 88,092,436 B / nodes 147,889 | **缺同精度设备 A/B**（Q22 协议为设计稿未执行）；ORT CPU f32 与设备 f16 不可直接比；缺 ORT GPU/xnnl 基线；手写 FSR4 链无同图同精度可复现基线 |
| 验收 4：通用性/诊断 | **PARTIAL（覆盖子集内 PASS）** | 23 模型注册表/e2e/CI（e2e 29/29、registry 5/5）；robustness 40/40（25 定向负例+15 fuzz，seed 0x584D4E5055）；tinyyolov3 Loop 清晰报 `E_UNSUPPORTED_OP` | 通用 GEMM/Scatter 缺口仍在；P2 生成式覆盖不全；fuzz 仅 ONNX 变异 |

**15 个 f16 模型真机结果（12-28 复跑，全部 device pass / fail_count=0；容差除标注外均 0.02/0.02）**：

| 模型 | plan sha（前 12） | max_abs | 备注 |
|---|---|---|---|
| mnist | 5c650c473905 | 0.00485 | M1 |
| super_resolution | baa804278ab7 | 0.00194 | M1 |
| mobilenetv2 | 04a6102f86d8 | 0.04037 | 容差 0.05 特例；M1 |
| squeezenet11 | 8629fa11a099 | 0.01915 | M1 |
| resnet18_v2 | 1c7db427d821 | 0.01483 | M1 |
| densenet121 | 74a6edaf405d | 0.02355 | tileir |
| emotion_ferplus | feb347374a09 | 0.00165 | |
| tinyyolov2 | ba3db60e8170 | 0.01515 | |
| googlenet | b89729e87660 | 0.00050 | tileir |
| inceptionv1 | 9238118531d4 | 0.00022 | |
| ultraface_rfb320 | cfb7fb4fdb1c | 0.00089 | |
| candy | b17438ef52bb | 0.5657 | 容差 0.6 特例 |
| mosaic | d47526afd83c | 1.044 | 容差 0.6 特例 |
| shufflenetv2 | dca6d03becca | 0.03540 | |
| efficientnet_lite4 | 38d3cee17c5f | 0.00044 | |

**2 个 int8 整模型（2026-12-23）**：mobilenetv2_int8（plan 113,337,583 B）、shufflenetv2_int8（plan 47,400,113 B）；diff=0 / max_abs=0 / attempts=1 / retry=false。
**5 个合成非 CNN**（单列，不计入真实模型验收）：attn_pool、embedding_lookup、mlp_tabular、seq_tagging_mlp（max_ulp 16 仅诊断）、wide_deep_rec（max_ulp 119 仅诊断）。
**1 个非目标**：tinyyolov3（local fail，Loop→`E_UNSUPPORTED_OP`，清晰诊断）。

**Gate 状态**：
- **M0 PASS**（规格冻结、IRv2、CLI 骨架、模型语料、ISA 缺口表）。
- **M1 PASS（5/5）**：12-28 复跑 M1 五模型（mnist/super_resolution/mobilenetv2/squeezenet11/resnet18_v2）全 PASS。
- **M2 未达**：GEMM/Transpose/通用 Conv 生成 MISSING；仅单 kernel 探针 0.82ms vs 手写 0.91ms≈0.90×（非门禁）；TMA-in-loop FAIL 冻结（B box8 阻塞）。
- **M3 部分达成**：1080p 真机+自动分段达成；memplan 4.11×≥2× 按当前口径达成（§1.3 快照 1.67×<2× 口径冲突，以 §0 为准）；regions 5.03× 真机 FAIL 默认关闭不计验收；常驻 runner 未做。
- **M4 项1 PASS、项2/3/4 PARTIAL**：项2 缺同精度 A/B 与 GPU/xnnl 基线；项3 fuzz 仅 ONNX 变异；项4 SDK 逐轮同步非单一快照、最终签收待 lead。

**主机测试数字**：本地 QA **26/26 PASS**（R109 记录，36.5s，FAILS:[]）；Q16 maxmin 80/80（max err numpy=0.010704/onnx=0.010702）、Q17 softmax axis=2 32/32（0.001510）+ softmax 25/25（R109 集成）；guard 209/209、preflight 65/65（README 当前口径，2026-12-28）。

## 4. 已知限制与风险

1. **性能 A/B 未执行**：Q22 同精度设备 A/B 协议（`git show 83c9905:notes/xmnpu-v1-perf-ab-protocol.md`）为设计稿，未在任何真机窗口执行；验收 3 因此 PARTIAL。
2. **手写 FSR4 链无同图同精度基线**：方案 B 仅诊断（XFG4 540x960 31 ops 8.801 GMAC/帧等历史数据，NBG/TIM-VX 在 O3 不可执行）。
3. **ORT GPU / xnnl 基线缺失**：ORT CPU f32 与设备 f16 不可直接相除算加速比。
4. **e2e 不透传 timing/iters**：`tools/xmnpu_e2e_model.py:2525–2646` 内部构建 runner_args，A/B 计时需手动设备命令或未来工具扩展（Q23 `tools/xmnpu_perf_ab.py` 为 host-only 报告工具，未接入 e2e）。
5. **host-only 分支未真机验证**：Q21 盘点（`git show ab50f39:notes/xmnpu-host-only-device-verify-audit.md`）9 个分支中仅部分有设备路径；12-28 复跑基线 `260e716` 不含这些分支的设备语义。
6. **TMA B box8 阻塞**：`ab2b_blocked=true`——无 3 描述符样本证据、f00/f10 未解码、AINR 样本不可审计。
7. **设备安全红线**（AGENTS.md §2）：仅软件 root（KernelSU）、BL 锁定；**重启即丢 root**；真机操作必须持 `.devlock` 锁 + `timeout` + 最小规模单次执行；禁止动系统分区。
8. **旧 Qwen/ice 分支待集成**：R110 批次（见 §7）未合入 main；GEMM 扩形（`ds/p2-gemm-shapes@6ca16ad`）未集成。
9. **strict ≤2 ULP 全量 Fail**（明确为诊断指标，非验收门禁）。
10. **不随仓分发内容**：`models/prepared/`、`artifacts/`、`rom/`、`nx/out/`、NDK 均 gitignore；复现需按 README 指引重新获取。
11. **SDK 非单一快照**：逐轮同步（Round 109 计数 tools 319 / notes 418 md / sdk tracked 881 文件），最终签收待 lead。

## 5. 复现与验证入口

**主机（无需设备）**——以当前 main 实际脚本为准：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py      # 本地 QA 26 项（~36s）
tools/mlvenv/bin/python tools/xmnpu_conv_ops.py --check-tpl        # conv 模板 17/17
tools/mlvenv/bin/python tools/test_xmnpu_exactconv.py --full       # exactconv 仿真
tools/mlvenv/bin/python tools/test_xmnpu_dense_cvt.py --local-only # dense/quant 本地
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mnist.onnx --precision f16  # CLI 烟雾
tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py                 # 非 CNN 52/52
```

注意：`artifacts/` 与 `models/prepared/` 被 gitignore，仅存在于主工作区；worktree 中需先运行
`models/download_models.py` 获取模型。CI 自包含 21 项见 `.github/workflows/xmnpu-local-ci.yml`。

**真机流程（尚未执行；必须先 lead GO + 持锁 + timeout）**：

```bash
bash artifacts/xmnpu/qa/run_device_smoke.sh        # 自动持锁冒烟 18 项
tools/mlvenv/bin/python tools/test_xmnpu_onnx_qconv.py  # 自动持锁+push+su
```

安全前提：设备可用且 root 有效（重启后先确认 `su -c id`）；所有 NPU 运行持
`/data/local/tmp/fsr4_npu/.devlock` 排他锁；只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`。

**SDK 与证据查看**：
- SDK 状态：`sdk/xmnpu/README.md`（顶部状态块）+ `sdk/xmnpu/CHANGELOG.md`（逐轮记录）。
- 验收矩阵：`git show c9c55c7:notes/xmnpu-v1-release-matrix.md`（Q20）；`notes/xmnpu-v1-acceptance.md`（main 当前版，§0 为当前口径，§1–§5 为历史快照）。
- 12-28 复跑：`notes/xmnpu-p4-device-rerun-20261228.md`；模型报告 `models/reports/m1_*.json`、`models/reports/p4_bench.json`。
- 性能协议/工具：`git show 83c9905:notes/xmnpu-v1-perf-ab-protocol.md`、`git show 66018fa:notes/xmnpu-perf-ab-tool.md`。

## 6. 发布决策清单（需要 lead/用户确认）

1. **性能基线口径**：Q22 方案 A（同设备同精度优化前后真机 A/B，推荐主门禁）/ B（手写 FSR4 链参考，仅诊断）/ C（ORT CPU/GPU、xnnl，仅诊断）——需选定并授权真机窗口。
2. **频点策略**：A/B 计时需固定频点（如 SetDefaultPerformance/`/dev/npu_freq_qos_min` 临时可回退测试），策略需裁决。
3. **是否接受 PARTIAL 状态发布 v1.0**：M2 未达、M3 部分、M4 项 2–4 PARTIAL——是否按"f16 CNN 子集 + int8 mobile/shuffle 整图 + FSR4 专用全链"口径放行 v1.0，或先补哪些项。
4. **Path C 与 AGENTS 浮点措辞统一**：AGENTS.md §1"浮点 ≤1–2 ULP"需同步为 Path C 口径（改文件需授权）。
5. **真机窗口授权**：GEMM 小形状（`ds/p2-gemm-shapes`，Q21 评估最小单窗可行性高）/ rowfallback GC wrapper（`ice/p2-rowfallback`，可行性中，GC wrapper 本体 NOT RUN）。
6. **12-28 复跑 JSON 证据归档**：是否将复跑 JSON 提交到 `models/reports/`（当前在 gitignore 的 `artifacts/`）。
7. **tinyyolov3 归属**：确认其"非目标"归类（Loop 控制流，roadmap 非目标）。
8. **R110 待集成批次范围**：`ice/batch-r110` 7 提交（见 §8）是否按批集成（cherry-pick + 全量回归 + 文档/SDK 计数校准）。

## 7. 待集成批次索引

以下提交/分支**均未包含在 main `532a825`**（已用 `git merge-base --is-ancestor` 与 `git branch --contains` 核验，非猜测）：

**R110 批次 `ice/batch-r110`（基于 `532a825`，7 提交）**：

| 提交 | 内容 | 原始分支 |
|---|---|---|
| `adcc5a8` | Q18 rank-3 NCL LayerNormalization 主机 lowering | `qwen/layernorm-ncl1d@aec83ec` |
| `88e6f80` | Q19 preflight reuse_fd_budget=0 语义对齐 | `qwen/preflight-budget-zero@bc4cbfc` |
| `9697c0b` | P3 runner 预检与自动分段契约测试 | `parent/p3-contract-tests@2da7ef1` |
| `d77bbc3` | Q20 发布验收证据矩阵（102 行） | `qwen/v1-release-matrix@c9c55c7` |
| `35ae838` | Q21 host-only 分支真机执行路径盘点 | `qwen/device-verify-audit@ab50f39` |
| `3cea7da` | Q22 同精度设备性能 A/B 协议设计稿 | `qwen/v1-perf-protocol@83c9905` |
| `dd544fa` | Q23 host-only 性能 A/B 报告工具（17/17 测试） | `qwen/v1-perf-ab-tool@66018fa` |

**其他待集成**：
- `ds/p2-gemm-shapes@6ca16ad`：P2 静态 f16 GEMM/MatMul 安全扩形、诊断与预算工具（基于 `260e716`，不在 main、不在 R110）。

**已由 R109 cherry-pick 集成内容（原提交非 main 祖先，内容已在 main）**：
`qwen/maxmin-ncl1d@9b79ceb`→`a0135b8`、`qwen/softmax-ncl-axis2@4ca4125`→`748711b`、
`ice/p2-codegen-audit@9e941e4`→`da680a5`、`ice/p2-rowfallback@bb0a55b`→`7243d2a`、
`ice/p2-tma-fields@6d1d8e6`→`3b5965b`+`1913df8`、`ice/p3-runner-audit@86d3f3f`→`25a3872`。

---
_草案生成：2026-12-28，Q24（local-qwen4-release-notes），worktree `qwen/v1-release-notes`，基于 main `532a825`。_