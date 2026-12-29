# xmnpu v1.0 SDK 快照干净提取冒烟与打包审计（Q79）

- 基线 main `f0c8ac2`（R127）；2026-12-29；分支 `qwen/v1-sdk-package-smoke`。仅主机/离线只读，未触设备/push，未改已有文件/代码/验收，仅新增本笔记。
- 方法：`git archive f0c8ac2 sdk/xmnpu` → `/vol1/.../.tmp_q79/sdk_clean`（1010 文件/26MB，无 artifacts/models/venv）；解释器用主仓 `tools/mlvenv/bin/python`；TMPDIR 设 /vol1 下；测后删除临时目录。

## 干净提取测试矩阵
| # | 命令（干净 SDK 内） | exit | 结果/分类 |
|---|---|---|---|
| 1 | 导入 11 核心模块（compile/graph_compiler/onnx_min/lowering/ir/guard/conv_ops/e2e_model/ulp_report/qa_repro/doc_counts） | 0 | 全部可导入（自包含） |
| 2 | `tools/xmnpu_compile.py --help` | 0 | 成功 |
| 3 | `tools/xmnpu_compile.py <用户 mnist.onnx> --precision f16 --out …` | 0 | plan=26354B/0.079s（用户模型可用） |
| 4 | `tools/xmnpu_e2e_model.py --local-only` | 1 | `E_CASE_FILES_MISSING`（models/golden 不随 SDK，诊断清晰） |
| 5 | `tools/xmnpu_e2e_model.py --model <任意路径>` | 2 | `unknown model id`（仅接受注册表 ID，非任意文件） |
| 6 | `xmnpu_guard/conv_ops/ulp_report --help` | 0 | 成功 |
| 7 | `tools/xmnpu_qa_repro.py --check` | 0 | 11 项：1 齐备、10 缺失（诊断按设计工作） |
| 8 | `tools/test_xmnpu_guard.py` | 1 | 214 run，116f/68e（需 artifacts/ ELF 夹具，非自包含） |
| 9 | `tools/test_xmnpu_e2e_registry.py` | 1 | 缺 `models/models.json`（SDK 无 models/） |
| 10 | QA runner `artifacts/xmnpu/qa/run_local_tests.py` | — | SDK 中不存在（artifacts/ 被 gitignore） |

结论：**SDK 不能独立安装/运行完整工具链**；SDK 内单独 `xmnpu_compile.py` 可编译用户提供的 ONNX（项 3 实测），但 e2e/guard/QA 均需主仓夹具（models/golden/artifacts ELF/venv）。无崩溃、无静默降级、诊断清晰。

## README 引用与大小/合规
- README 438 条唯一路径引用：422 存在/16 缺失；缺失全为 `artifacts/*`（7：QA runner/设备冒烟/fsr402 结果）与 `models/*`（9：模型文件/golden/reports/manifest）——即 gitignored 产物与主仓模型，SDK 本就不含；README 未明示这些指向主仓。
- SDK README（1608 行）完整保留逐轮历史（Round 7→127，175 个 Round 标题），独立于根 README（365 行），非覆写 ✓；但标题仍「SDK 快照 2026-12-25 · Round 65」（过期，正文已至 R127）。
- `tools/xmnpu_doc_counts.py --json`（主仓实测）：`sdk_xmnpu.tracked count=1010 file_bytes=24,560,422`；`disk count=1742 file_bytes=302,973,785`；`du_bytes=303,050,561`。
- 合规：tracked/打包口径 24.5MB ≪ 274MB 目标 ✓；最大 tracked 文件 `xmnpu_guard.py` 743KB，无大二进制；无 venv/pyc/tmp/log/so；`out/` 空；`src/` 28 个 C++ 文件。磁盘 289MB 超 274MB，超出全为 gitignored 产物（fsr402_scale npz ~225M + kernels.pkl 9.7M）——**打包须用 git archive 或排除 artifacts/**，目录拷贝会带出 267M ignored 产物。
- CHANGELOG/README 无「完整可独立安装」声明（无 pip/standalone 措辞）✓；但也无「快照+需主仓」定位声明（缺口）。

## Q33 对比（R114→R127）
- 已修复：3 篇缺失笔记补齐（含验收 1 证据 `xmnpu-p4-device-rerun-20261228.md`）；notes 镜像 507=507；tools 镜像 375/399 全部字节一致（diff=0，Q33 的 6 处 diff 已修复）；R115 批补齐 compile/lowering/test 镜像滞后。
- 仍在：README 标题过期；payload-dumper-go `tools/README.md`+`CHANGELOG.md` 仍在（误导）；golden 27 npz 无获取脚本；QA runner/证据 gitignored；无 LICENSE；无快速开始/定位章节；24 个 tools 未镜像（FSR4/NX 时代驱动，疑有意排除，需 lead 确认）。

## 缺口与最小修复建议
- **P0**：无（无崩溃/静默降级/真实代码缺陷）。
- **P1（发布前须声明/修复）**：① QA runner+设备证据 gitignored → 干净检出无法复现 QA 26/26 或设备证据（Q78 D2/D7），须声明「证据不随仓分发，复现需主工作区」；② golden 27 npz 无生成/获取脚本 → golden 验证链断裂，建议补生成脚本或归档说明；③ SDK 缺 `models/`（models.json/manifest/sources 未镜像）→ e2e registry 一致性测试在 SDK 内不可跑，建议镜像 models.json 或声明「模型需主仓/download_models.py」。
- **P2（建议）**：① README 标题过期（Round 65→R127）+ 无独立快速开始/定位章节；② payload-dumper-go tools/README+CHANGELOG 建议移除/替换；③ 磁盘 289M>274M 建议清理或重定义打包口径（以 git archive 为准）；④ 无 LICENSE，对外发布需许可证决策。

## README 最小声明草案（不实施）
> 本 SDK 为逐轮同步快照（非单一最终快照），含 tools/notes/docs/src 镜像。模型、golden 数据、QA runner 与设备证据在主仓 gitignored 的 `models/` 与 `artifacts/`，不随 SDK 分发。SDK 内单独可用 `tools/xmnpu_compile.py` 编译用户提供的 ONNX 模型（opset 13–17 子集、静态 shape）；完整 e2e/guard/QA 复现需主仓工作区（mlvenv + models/prepared + models/golden + artifacts/xmnpu）。打包请用 `git archive` 或排除 `artifacts/`，避免带出 ignored 产物。

## 边界/限制
- 仅主机/离线；未触设备/adb/su/NPU；未 push。
- 基线 `f0c8ac2`（R127），不含 R128/R129（M1+ds flatten/batch 结果、P2-1/Q74/评审/Q75）；Q76/Q77/Q78 未入 main；那些集成后可能需复核。
- 冒烟用主仓 mlvenv 解释器运行干净 SDK 脚本（干净 SDK 自身无 venv——此本身即夹具依赖，计入矩阵）；mnist.onnx 从主仓 `models/prepared/` 只读复制作「用户输入」，不算 SDK 包内容。
- 临时目录 `.tmp_q79` 测后已删除，未提交任何 artifacts/临时内容。