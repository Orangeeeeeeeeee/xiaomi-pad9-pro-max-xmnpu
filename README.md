# 小米平板 9 Pro Max（玄戒 O3 / yingtian）逆向与 FSR4 / xmnpu 工具链

> 内部研究项目归档。本仓库是工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` 的整理快照：保留源脚本、逆向/设计笔记、报告、自研内核与测试，剔除 ROM、Android NDK/交叉工具链、厂商二进制库、虚拟环境以及大型中间数据（清单见文末）。

## 项目概览

目标设备：**小米平板 9 Pro Max**（玄戒 O3 / `yingtian`，系统 HyperOS `OS4.0.21.0.XBMCNXM`，Android 17 / API 37，16 KB 页）。

- **GPU**：Arm Mali-G2-Ultra NX（DDK `Avalon-r56p0-15bet0`），驱动暴露 `VK_ARM_data_graph` + `VK_ARM_data_graph_instruction_set_tosa` + `VK_ARM_neural_accelerator`；官方 NX 路线为 TOSA MLIR → Model Converter → VGF → Scenario Runner。
- **NPU**：VeriSilicon VIP9000（`VIP9000NANOQI_MP6_PID0X1000002B`），小米/玄戒软件栈为 `libxnumd.so`（mida）+ `libxnnl.so`（bellv100 图 API，65 个 `.mida` ELF / 686 个预编译 kernel）；设备同时带 VeriSilicon OVX/TIM-VX 闭包。
- **约束**：bootloader 锁定，仅通过 KernelSU/root 写 `/data/local/tmp`，不修改任何系统分区；真机操作串行持 `.devlock`。

## 主要成果

| 阶段 | 成果 | 状态 |
|---|---|---|
| 系统逆向与 GPU/NX 路线 | ROM 解包（`OS4.0.21.0.XBMCNXM`）；FSR4 4.0.2 INT8 balanced 14 pass TOSA→VGF 编译与 GPU 真机运行，输出与 host 仿真逐位一致 | 已完成（报告见 `docs/final-report.md`、`notes/device-vgf-validation.md`） |
| FSR4 4.1.2 Lite 全 NPU 链（xnnl） | 自研图编译器/运行时 V4–V7 slim、双缓冲异步零拷贝；540p/1080p 真机 bit-exact，540p 一发约 14–20 ms（440 MHz CU4P5） | 已完成；代码/笔记见 `tools/npu/`、`notes/fsr412-lite-*`、`notes/o3-npu-*`、`sdk/npu/` |
| xmnpu 通用内核/图编译器逆向 | ELF/ISA/loader 逆向、98 个自研 tile 内核（copy/ALU/CVT/quant/tile/TMA/多 block）、`xmnpu_graph_compiler.py`、ONNX 前端、stock raw conv（group/C=16/32/64、SDP 布局、per-channel OC≤224、bias）、Gather、Slice、fp8 quant/dequant | 已完成；SDK 快照 `sdk/xmnpu/`，笔记 `notes/xmnpu-*` |
| FSR4 4.0.2 / 4.1.x 移植 | 精确路线 full chain：960x544 与 **1920x1080** 均真机 14/14 逐位 PASS（1080p：62 段自动分段 + packed plan 118,404,990 B，167.9 s，设备 14 输出 element/byte mismatch=0、fnv64==ref）；快速路线（64x40/480x360/640x480 + temporal3）；fp8 4.0.2 严格链（64x40、320x240 真机 PASS） | 已完成；见 `notes/xmnpu-fsr402-full-chain.md` §11.5、`notes/xmnpu-p3-memory.md` §4 |
| 通用 ONNX 编译器（v1.0 P0–P4） | ONNX opset 13–17 静态 shape 子集 → `.mida` plan/ELF；`xmnpu_compile` CLI + Python API；Graph IR v2、图优化、通用内存规划、自动分段、量化、通用路由与守卫；真实模型真机 17 个（15 f16 + 2 int8 逐位一致）；固定几何 M=8,K=8,N=512 f32 GEMM 可经 `--gemm-backend ab2b-m8n` 走 opt-in 生产路径 | 已达 v1.0 受限发布口径（验收 1/2 PASS、3/4 PARTIAL；详见下文与 `notes/xmnpu-v1-acceptance.md`） |
| 后续 v1.x | 广义 AB2b（C box2/C box>1、f10/C_SETUP、窗口 size/基数、dispatch×box 写行映射）、通用 f32 累加 conv/GEMM、M2 生成式内核补全 | 已立项，未排期；入口条件见 `notes/xmnpu-v1x-ab2b-plan.md` |

## v1.0 状态与验收口径

- **验收 1（模型与真机）PASS**：15 个真实 f16 模型真机通过；2 个 int8 模型真机逐位一致；5 个非 CNN/异形状合成模型单列；模型注册表含 23 项（15 f16 + 2 int8 + 5 synthetic + 1 local fail）。
- **验收 2（浮点口径）PASS（Path C）**：默认 atol/rtol `0.02/0.02`，`mobilenetv2` 0.05，`candy`/`mosaic` 0.6 特例；严格 ≤2 ULP 仅作诊断指标，不作为 v1.0 发布阻断；通用 f32 累加 conv 列入 v1.x。
- **验收 3（性能）PARTIAL**：通用内存规划约 4.11×（6093→1482 MB）；FSR4 1080p 自动分段 62 段 14/14；ORT CPU 23 模型基线可用于主机对拍；同设备同精度 A/B 仅有单窗（n=3、未控频、差异为噪声级），尚缺手写 FSR4 链/ORT GPU/xnnl 完整基线。
- **验收 4（工程与健壮性）PARTIAL**：本地 QA 30/30、模型库/端到端注册表、错误诊断与健壮性用例已建立；部分证书/CI/文档项保留限制。
- **Gate**：M0 PASS、M1 PASS（≥15 真实模型真机）；M2 未达，延后 v1.x；M3、M4 部分完成（自动分段、内存规划、常驻 runner 等有主机/真机证据；透明融合/流水/异步等仍有限制）。
- **固定 M8N 口径**：`M=8,K=8,N=512` f32 的固定几何路径已作为 opt-in 生产路径完成；设备证据经 SHA 匹配迁移，CLI 真实 A/B、`input.bin`、非有限值/B 一致性诊断与测试已补齐。C box2、f10/C_SETUP、窗口 size 上限、dispatch×box 通用映射及通用 GEMM 仍未证，且不阻断固定 M8N，列入 v1.x 广义 AB2b 计划。
- **边界**：本版本不含训练/反向、任意动态 shape、控制流算子（If/Loop/Scan）、多 NPU 并行、4K 实时性能；设备 root 为软件 root，设备重启会丢失 root，真机操作须遵守安全约束。

验收明细、测试计数与证据索引见 `notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-toolchain-status.md`、`docs/final-report.md`；发布说明见 `docs/xmnpu-v1.0-release-notes-draft.md`。

## 目录结构

- `notes/`：613 篇 `.md`（`notes/` 共 616 个文件）逆向、设计与测试笔记；建议从 `notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-general-compiler-roadmap.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-fsr402-full-chain.md`、`notes/xmnpu-v1x-ab2b-plan.md` 开始。
- `docs/`：阶段总报告 `docs/final-report.md`、v1.0 发布说明与相关发布文档。
- `models/`：模型库与基准（基线 18 + 5 个非 CNN/异形状；`models/README.md`、`models/models.json`、`models/sources.json`、`models/reports/`；`onnx/`、`prepared/`、`golden/` 等大文件按仓库策略不随库保存，导出/下载命令见 README 与 `models/download_models.py`）。
- `.github/workflows/`：`xmnpu-local-ci.yml` 主机侧本地回归骨架（覆盖无设备/无私有工具链的 guard/preflight/QA 与模型注册表门禁；真机步骤需设备/NDK，默认不跑）。
- `tools/`：自研工具、内核生成器与测试。
  - `xmnpu_*.py` / `test_xmnpu_*.py`：xmnpu ISA、ELF、汇编、内核、图编译器、ONNX 前端、FSR4.0.2/FP8/K1、conv/gather/SDP/quant/TMA 测试等（主机模式 + `--verify` 真机模式）。
  - `tools/fsr4/`：FSR4 HLSL 解析、NumPy 参考实现（int8 balanced / FP8）、pre/post GLSL 参考与 GPU e2e demo。
  - `tools/npu/`：xnnl 图编译器/运行时与 xnnl/GPU 方案（C++ 运行时源码在 `src/`，`out/`、编译产物不随仓）。
  - `tools/fsr412/`：Lite 方案小脚本。
- `sdk/`：交付快照（`sdk/README.md`、`sdk/xmnpu/`、`sdk/npu/` 与 `sdk/device/`）；SDK 为逐轮同步快照，包含 `tools/`、`notes/`、`docs/` 与必要源码镜像；模型、golden、QA runner 与设备证据在主仓 gitignored 的 `models/` 与 `artifacts/`，不随 SDK 分发。
- `notes/xmnpu-fsr402-manifest.md` 等记录了各模型/权重的来源与重排规则；较大的权重/测试数据需按笔记中的脚本从本地工作区或公开 AMD FidelityFX SDK 重新生成。

## 快速自检（主机，无需设备）

```bash
cd "小米Pad项目"   # 仓库根目录
python3 tools/xmnpu_conv_ops.py --check-tpl          # conv raw 模板校验（17/17）
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py   # 本地 QA（30/30，约 40s；需主仓 artifacts）
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mnist.onnx --precision f16   # CLI 烟雾（11 nodes）
tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py   # P4 非 CNN 5 模型 compile+interpret（52/52，主机；需本地模型与 ORT）
tools/mlvenv/bin/python tools/test_xmnpu_noncnn_device.py   # 非 CNN 真机门禁 mock（13/13，主机）
tools/mlvenv/bin/python tools/xmnpu_noncnn_device.py --dry-run  # 5 模型主机预检（不触 adb）
python3 tools/test_xmnpu_conv_graph.py --local-only  # 自研图编译器/内核本地对拍
python3 tools/test_xmnpu_onnx_conv.py --local-only   # ONNX 前端 Conv
python3 tools/test_xmnpu_exactconv.py --full         # 精确卷积内核本地仿真
python3 tools/test_xmnpu_fsr4_fp8.py                 # FSR4 FP8 严格链本地 14/14
```

真机验证需 root adb（`adb root` / KernelSU），并先持有设备锁；例如：

```bash
python3 tools/test_xmnpu_exactconv.py --verify
python3 tools/test_xmnpu_fsr402_full.py --verify     # 960x544 精确全链（耗时较长）
```

依赖：Python 3 + NumPy；部分 C++ 探针/运行时需主机 `g++` 与 Android NDK（不随仓，见 `notes/xmnpu-runner.md`）。设备测试脚本默认使用项目内记录的设备地址与 `/data/local/tmp/fsr4_npu` 工作目录，可按需通过参数/环境覆盖。

## 未随仓库分发的内容

- `rom/`：HyperOS 官方卡刷包与解包分区（约 36 GB，专有固件）。
- `nx/`、`out/`、`artifacts/`：GPU/NX 工具链、编译输出、全量测试产物/数据（约 8 GB）。
- `tools/` 下的 Android NDK、交叉编译工具链、venv、轮子与二进制（约 4.6 GB）。
- `sdk/npu/lib`、`sdk/npu/bin`、`sdk/npu/fsr412_lite`、`sdk/xmnpu` 中大于 5 MB 的模型/缓存数据（npz/pkl）与厂商闭源库。
- 设备专用二进制和从设备 `/data/local/tmp` 抓取的文件需通过笔记中的命令重建/推送。

## QA / 证据复现声明

- 本地 QA 当前为 **30/30**；QA runner `artifacts/xmnpu/qa/run_local_tests.py` 被 `.gitignore` 忽略（未入库），干净检出无法直接复现 QA；复现需主工作区（`tools/mlvenv` + `models/prepared` + `models/golden` + `artifacts/xmnpu`）。
- 大体积设备证据与全量测试 JSON 仍在 gitignored `artifacts/`，不随仓分发；小体积选定报告 JSON（14 项、约 200,875 B）及校验清单已归档入库 `models/reports/evidence_archive_20261229/`，见 `notes/xmnpu-v1-d7-evidence-archive.md`。
- 证据复现与归档说明见 `notes/xmnpu-qa-reproducibility.md`、`notes/xmnpu-v1-evidence-archive-proposal.md`；验收 3 证据见 `notes/xmnpu-v1-perf-evidence-final-audit.md`（同精度设备 A/B 为单窗、噪声级，验收 3 仍为 PARTIAL）。

## 合规与免责声明

- 本仓库仅用于兼容性研究、安全研究与自用设备上的逆向分析，**不包含**官方 OTA/固件、小米/玄戒厂商驱动与库、VeriSilicon 专有库、Arm 闭源组件或用户数据。
- FSR4 模型描述/权重文件与 HLSL/GLSL/WGSL 片段来源于公开的 AMD FidelityFX SDK 及本机驱动/程序的分析结果，仅作研究对照；相关商标与版权归其权利人所有。
- 本仓库未附开源许可证；在公开传播前请自行确认各地区法律、设备许可与第三方权利。逆向/真机执行有风险，作者不对设备损坏或数据丢失负责。

## 下载 / Releases

- [v0.1-fsr4-graphs](https://github.com/Orangeeeeeeeeee/xiaomi-pad9-pro-max-xmnpu/releases/tag/v0.1-fsr4-graphs)：玄戒 O3 NPU 的 **FSR4 4.0.2** 精确全链图计划（`fsr4-4.0.2-graphs.zip`，含 5 形状 `plan.xkg`/ELF/runner）与 **FSR4 Lite** xnnl 全图计划（`fsr4-lite-graphs.zip`，含 slim/高分辨率 `.xfg4`/运行时/权重）。
- xmnpu v1.0 发布说明：`docs/xmnpu-v1.0-release-notes-draft.md`（最终发布口径；tag `xmnpu-v1.0`）。
