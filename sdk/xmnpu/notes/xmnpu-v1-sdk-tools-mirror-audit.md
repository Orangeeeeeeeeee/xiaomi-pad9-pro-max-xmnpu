# xmnpu v1.0 SDK `tools/` 镜像完整度审计（Q85）

- 基线 main `6568c9f`（R129）；分支 `qwen/v1-sdk-tools-mirror-audit`；2026-12-29；主机离线只读，未触设备/未 push/未改代码·.gitignore·验收，仅新增本笔记。输入：AGENTS、Q79 `3561662`、Q82 `bd4e749`、Q83 `24e5a9f`、Q80 `8a5eee5`、根/SDK README R128/R129 节。R130/R131 未含。

## 1. 结论
- **A 类（host 编译主线）无缺件**：顶层 356 个 `.py` 与 SDK 字节一致，fsr4 110 一致，`npu/src/xmnpu_kgraph_run.cpp` 已镜像；干净 SDK 实测 `xmnpu_compile.py` 编译用户 ONNX 通过（plan=26354B/0.066s）。SDK 不能独立跑 e2e/guard/QA 是**夹具缺口**（models/golden/artifacts/venv，Q79 已述），非 tools 镜像缺口。
- 镜像缺口集中在 **C 类设备/NX 时代资产**：`tools/npu` 91 文件（~2.60MB，含 .so/.spv 二进制）+ `tools/fsr412` 4 文件（~36KB）未镜像；另 1 个顶层 host 测试 `test_xmnpu_reduce_anyd_optin.py`（B 类，6.9KB）未镜像。Q79「24 tools 未镜像」/Q82「~78」为旧口径/近似；本审计以 tracked 文件级精确计数为准。

## 2. 现状计数（tracked 口径，`git ls-files`）
| 区域 | 根 tools/ | sdk/xmnpu/tools/ | 差异 |
|---|---|---|---|
| 顶层 .py | 357 | 356 | 根多 1（reduce_anyd_optin）；其余 356 字节一致 |
| 顶层非 py | CHANGELOG.md（一致） | CHANGELOG.md + README.md | SDK 多 README.md（payload-dumper-go 无关残留，Q79/Q82 已flag） |
| fsr4/ | 110 | 110 | 完全一致 |
| fsr412/ | 4 | 0 | 根多 4（未镜像） |
| npu/ | 92 | 1 | 根多 91（仅 kgraph_run.cpp 镜像） |
| 合计 | 564 | 469 | 根-only 96 / SDK-only 1 / 净差 95 |

## 3. A/B/C 分类（代表清单，非逐条 96）
- **A 必须随 SDK（host 编译/运行/评测主线）——无缺件**：compile/graph_compiler/onnx_importer/onnx_min/lowering/ir/guard/conv_ops/convgen/tilegen/tileir/kernels*/e2e_model/ulp_report/qa_repro/doc_counts 等 356 .py + fsr4 110 + kgraph_run.cpp 均已镜像且字节一致。干净 SDK 编译实测通过（§5 T7）。
- **B 应随/建议随——1 项**：`tools/test_xmnpu_reduce_anyd_optin.py`（P1，6904B）：host-only P2 reduce_anyd_v1 opt-in 回归，自包含（import 已镜像 xmnpu_ir/xmnpu_lowering），`notes/xmnpu-p2-reduce-anyd-optin.md` 引用；缺则该 host 测试无法从 SDK 复现，但不在 QA 26/30 清单，实际影响低。建议补齐（成本极低）或暂缓 v1.1。
- **C 不必随（dev/device-only）——95 项**：①`tools/npu` 91（~2.60MB）：NX 时代 xnnl 运行时/探针源码（src/*.cpp/.cc/.c 54）、ARM shim 二进制（shim/*.so 3 + shim/*.c）、Vulkan 着色器（src/zc/*.spv/.comp 4）、设备脚本（scripts/*.sh、build_runner.sh、run_npu_1530.sh）、xnnl 编译驱动（xnnlc*.py 等 21 py）——依赖设备/adb/真机 NPU、逆向源码、编译产物、含二进制；根 README:331 明示「早期 xnnl…out/、编译产物不随仓」。②`tools/fsr412` 4（~36KB）：FSR4.12 Lite Vulkan demo/harness（lite_demo.py、make_test_input.py、src/lite_harness.cpp、src/vk_caps.c）——设备/demo；根 README:332「Lite 方案小脚本」。机械加入会增体积/引入二进制（Q82 卫生顾虑）/设备依赖，**不建议补**。

## 4. 关键缺失（top-level 编译链依赖已覆盖）
- 编译链依赖（A 类）全部在 SDK：无 P0 缺件。
- 唯一顶层 host 测试缺口：`test_xmnpu_reduce_anyd_optin.py`（B/P1）。
- C 类 95 项为有意排除区（Q79/Q82「需 lead 确认」）：本审计确认其为设备/逆向/二进制资产，排除合理，待 lead 最终确认。

## 5. 干净 SDK 命令实测（`git archive 6568c9f sdk/xmnpu`→临时目录，主仓 mlvenv 解释器，TMPDIR 在 /vol1）
| # | 命令（SDK 内） | exit | 结果 | Q79 对比 |
|---|---|---|---|---|
| T1 | `tools/xmnpu_compile.py --help` | 0 | 成功 | 项2 同 |
| T2 | import 11 核心模块 | 0 | ALL_IMPORT_OK | 项1 同 |
| T3 | `tools/xmnpu_conv_ops.py --check-tpl` | 0 | ok=0（17 模板全 skip） | **新增**（Q79 仅测 --help）；主仓 ok=17，夹具依赖，优雅降级无崩溃 |
| T4 | `tools/xmnpu_qa_repro.py --check` | 1 | 11 项 1 齐备 10 缺失 | 项7 同 |
| T5 | `tools/xmnpu_e2e_model.py --local-only` | 1 | E_CASE_FILES_MISSING | 项4 同 |
| T6 | `tools/test_xmnpu_guard.py` | 1 | 214 run 116f/68e | 项8 同 |
| T7 | `xmnpu_compile.py <prepared mnist> --precision f16 --out …` | 0 | plan=26354B/0.0661s | 项3 同（26354B） |

## 6. README/主机文档引用核验
- SDK README 440 条文件引用：439 存在于 SDK，**1 陈旧** `tools/xmnpu_gather_raw.cpp`（根/SDK 均无，历史文档残留，P2）；173 条 `tools/*.py|*.sh` 命令引用**全部存在**，无因缺 tools 镜像导致的坏命令引用。`notes/xmnpu-runner.md`（已镜像）引用 `tools/npu/src/xmnpu_elf_run.cpp`（**未镜像**，C 类设备交叉编译源）——设备 runner 构建文档指向 SDK 外源，属 C 类排除的文档侧影，非 host 主线缺口。

## 7. 最小发布修补清单/决策（不实施）
1. **建议补齐**：`test_xmnpu_reduce_anyd_optin.py`（B/P1，6.9KB）——可选，成本极低；或暂缓 v1.1。
2. **不建议补齐**：npu 91（C，2.60MB，含二进制/设备依赖）、fsr412 4（C，36KB，设备 demo）。
3. **README 声明**：Q79 草案已覆盖 models/golden/QA/artifacts 缺口且足够；建议**增补一句**「`tools/npu`（NX 时代设备运行时源码/探针）与 `tools/fsr412`（Lite demo）为设备/逆向开发资产，不随 SDK 镜像」以明确 C 类排除有意（回应 Q79/Q82 待确认）。
4. **同步/CI 检查（方案）**：CI 加 root `tools/` tracked vs `sdk/xmnpu/tools/` tracked 漂移比对（仿 `xmnpu_doc_counts.py`），报告 only-in-root/only-in-sdk/内容不一致；对 npu/fsr412 设白名单豁免避免误报。
5. **暂缓 v1.1**：无 A 类必须项；B 类 1 项可暂缓；C 类不补。

## 8. 字节成本/风险
- 全补齐 96 文件 ≈ **2.64MB**（npu 2.60 + fsr412 0.036 + test 0.007）；SDK tracked 23.5→26.1MB，仍 ≪ 274MB。但 npu 含 3 `.so`（ARM ELF）+ 4 `.spv/.comp`（Vulkan）二进制 → 引入二进制（Q82 卫生顾虑）、设备依赖、逆向源码对外发布敏感性；故不建议全补，仅 B 类 1 项可选。

## 9. 边界/限制
- 仅主机/离线；未触设备/adb/su/NPU；未 push；未改代码/.gitignore/验收；仅新增本笔记并提交。基线 `6568c9f`（R129），不含 R130/R131（集成中），落地后计数/README 可能需复核。
- 干净 SDK 用主仓 mlvenv 解释器运行（SDK 自身无 venv，计入夹具依赖，同 Q79 口径）；mnist 从主仓 models/prepared 只读复制作「用户输入」，不算 SDK 内容；临时目录测后删除。计数为 tracked 文件级（`git ls-files`）；Q79「375/399/24 未镜像」与 Q82「~78」为旧基线/近似口径，本审计 R129 精确值以本笔记为准。