# xmnpu 自研内核编译器 / 汇编器 / 图工具链（SDK 快照）

> SDK 快照：同步自主仓的 `tools/`、`notes/`、`docs/` 与必要源码镜像。模型、golden、模型库大数据、QA runner、设备证据与大型中间产物保留在主仓 gitignored 的 `models/`、`artifacts/`，不随 SDK 分发。

## 概览

xmnpu 是面向小米平板 9 Pro Max（玄戒 O3 / `yingtian`，VeriSilicon VIP9000）的自研 NPU 编译器与运行时工具链。SDK 提供：

- ONNX（opset 13–17 子集、静态 shape）到 `.mida` plan/ELF 的编译入口（`xmnpu_compile` CLI + Python API）；
- 图 IR（Graph IR v2）、图优化与 lowering、通用内存规划、自动分段、量化与守卫检查；
- 汇编器、内核生成器、运行时与设备探针工具；
- 设计与验收笔记、发布说明与阶段报告镜像。

## 快速开始

SDK 单独可用（需 Python 3 + NumPy；ONNX 解析与部分工具需按环境安装依赖）：

```bash
python3 tools/xmnpu_compile.py --help
python3 tools/xmnpu_compile.py <model.onnx> --precision f16 --out out/
```

固定几何 f32 GEMM（`M=8,K=8,N=512`，B 为模型 initializer，A 为运行时输入）的 opt-in 路径：

```bash
python3 tools/xmnpu_compile.py <model.onnx> --precision f32 --gemm-backend ab2b-m8n \
  --m8n-a <a.bin> --out out/            # 或 --m8n-ab <packed_ab.bin>；详见 --help
```

说明：通用 f32 MatMul/Gemm 在选择 `ab2b-m8n` 之外默认 fail-closed；Route A 的 f32 MatMul 走现有 conv 路由时需显式 `--precision f16`。固定 M8N 是固定几何 opt-in 路径，不等同于任意 GEMM。

## 内容与目录

- `tools/`：编译器、汇编器、内核/图工具、测试与设备探针脚本（`xmnpu_compile.py`、`xmnpu_lowering.py`、`xmnpu_graph_compiler.py`、`xmnpu_guard.py`、`xmnpu_p2_tma_probe_*.py` 等）。
- `notes/`：设计、验收、字段逆向、探针台账与复现说明（建议从 `xmnpu-v1-acceptance.md`、`xmnpu-toolchain-status.md`、`xmnpu-general-compiler-roadmap.md` 开始）。
- `docs/`：阶段报告与发布说明（`final-report.md`、`xmnpu-v1.0-release-notes-draft.md`）。
- `src/`、`out/`、`artifacts/`：SDK 随附源码镜像与必要的构建/产物目录；大型产物与主仓设备证据不在 SDK 内。
- `CHANGELOG.md`：SDK 同步与发布记录。

## 能力与限制（v1.0）

按 `docs/xmnpu-v1.0-release-notes-draft.md` 的最终发布口径：

- 验收 1 PASS：15 个真实 f16 模型真机通过，2 个 int8 模型逐位一致；另有非 CNN/异形状合成模型单列。
- 验收 2 PASS（Path C）：默认 atol/rtol `0.02/0.02`，`mobilenetv2` 0.05、`candy`/`mosaic` 0.6 为声明特例；严格 ≤2 ULP 仅作诊断。
- 验收 3 PARTIAL：内存规划约 4.11×；FSR4 1080p 自动分段 14/14；同精度设备 A/B 仅有单窗、差异为噪声级，尚缺手写 FSR4/ORT GPU/xnnl 完整基线。
- 验收 4 PARTIAL：工程、模型库、诊断与健壮性测试部分完成；仍有已知限制。
- Gate：M0/M1 PASS；M2 未达并延后 v1.x；M3/M4 部分完成。
- 固定 M8N 路径完成；C box2、f10/C_SETUP、窗口 size 上限、dispatch×box 通用映射及通用 GEMM 未证，列入 v1.x 广义 AB2b 计划（`notes/xmnpu-v1x-ab2b-plan.md`），不阻断固定 M8N。

完整 e2e、guard/QA 与设备复现需要主仓工作区（`tools/mlvenv`、`models/prepared`、`models/golden`、`artifacts/xmnpu`）以及 root adb/设备；设备操作须遵守项目安全约束（不写系统分区、串行持 `.devlock`、超时与异常即停）。

## 文档索引

- 发布说明：`docs/xmnpu-v1.0-release-notes-draft.md`
- 验收明细：`notes/xmnpu-v1-acceptance.md`
- 当前能力与状态：`notes/xmnpu-toolchain-status.md`
- 路线图：`notes/xmnpu-general-compiler-roadmap.md`
- 阶段报告：`docs/final-report.md`
- M8N 生产路径：`notes/xmnpu-p2-ab2b-m8n-production-impl.md`、`notes/xmnpu-p2-ab2b-m8n-input-review.md`
- v1.x 广义 AB2b 计划：`notes/xmnpu-v1x-ab2b-plan.md`
- QA 与证据复现：`notes/xmnpu-qa-reproducibility.md`、`notes/xmnpu-v1-d7-evidence-archive.md`

## 合规与免责声明

本 SDK 仅用于兼容性研究、安全研究与自用设备上的逆向分析；不包含官方固件、厂商驱动/闭源库或用户数据。FSR4 相关模型描述/权重与着色器片段来自公开 AMD FidelityFX SDK 与本机驱动分析结果，仅作研究对照；相关商标与版权归其权利人所有。本仓库未附开源许可证；公开传播前请自行确认法律、设备许可与第三方权利。
