# xmnpu v1.0 发布包/SDK 干净检出冒烟与一致性审计（Q33）

- 审计基线：main `3ad1cb4`（Round 114）；审计日期 2026-12-28。
- 范围：仅主机/离线只读审计。未触设备/adb/su/NPU，未 push，未修改任何现有源码/文档/脚本/README/SDK/.gitignore；本文件为唯一新增。
- 未包含 R115 正在集成的 Q29/Q30/Q32/ds 笔记变更（lead 口径）；仅存在于未合入笔记的内容在 §7「待 R115/R116」标注，不计为缺陷。
- 工作位置：worktree `.worktrees/qwen_release_bundle_dryrun`，分支 `qwen/v1-release-bundle-dry-run`。

## 1. 审计方法与可复现命令

干净检出（不含任何 gitignored 夹具）：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
mkdir -p .tmp_q33_clean/tmp
git archive 3ad1cb4 | tar -x -C .tmp_q33_clean
# 实测：2364 文件；archive 88,852,480 B；解包后磁盘 88M
# 验证：artifacts/、models/prepared/、models/onnx/、tools/mlvenv/、sdk/xmnpu/artifacts/、sdk/tools/ 均不存在
```

冒烟解释器：干净树自身无 `tools/mlvenv/`（gitignored），故用主仓 `tools/mlvenv/bin/python` 运行干净树脚本；`TMPDIR` 设在 `/vol1` 下（`.tmp_q33_clean/tmp`）。测后已 `rm -rf .tmp_q33_clean` 清理，未提交任何临时内容。

## 2. 干净检出冒烟结果（9 条命令）

| # | 命令（干净树内） | exit | 结果摘要 | 分类 |
|---|---|---|---|---|
| 1 | `tools/xmnpu_compile.py --help` | 0 | 正常输出 CLI 帮助（含 `--bundle-dir`/`--bundle-only` 等） | 成功 |
| 2 | `tools/test_xmnpu_perf_ab.py` | 0 | 17 tests OK（合成 fixture，host-only，不触设备） | 成功 |
| 3 | `tools/xmnpu_doc_counts.py --json` | 0 | 正常输出 JSON 计数 | 成功 |
| 4 | `tools/xmnpu_qa_repro.py` | 1 | 11 项检查：1 齐备、10 缺失（qa_entry/qa_dir/mlvenv_python/fsr4_tests_npz/npu_out/xmnpu_kernels/mac_analysis_kernels/tileir/models_prepared/models_golden），逐项给出获取建议 | 成功（诊断按设计工作） |
| 5 | `artifacts/xmnpu/qa/run_local_tests.py` | 2 | `[Errno 2] No such file or directory`——`artifacts/` 被 .gitignore 忽略 | 夹具缺失 |
| 6 | `tools/xmnpu_compile.py models/prepared/mnist.onnx --precision f16` | 2 | `[E_MODEL_PARSE] model file not found`——模型未随仓分发 | 夹具缺失（诊断清晰，非崩溃） |
| 7 | `tools/test_xmnpu_e2e_registry.py` | 0 | 5/5 passed（CI 自包含项阳性对照） | 成功 |
| 8 | `sdk/xmnpu/tools/xmnpu_compile.py --help` | 0 | SDK 内 CLI 独立可用 | 成功 |
| 9 | `models/download_models.py --help` | 0 | 正常输出（`--only`/`--jobs`） | 成功 |

结论：冒烟未发现真实代码/文档缺陷。两处失败均为 gitignored 夹具缺失且诊断清晰（符合路线图「缺算子/形状时清晰诊断而非崩溃」口径）；QA 26/26 与 e2e 全量依赖夹具的事实已在发布草案 §4 与 Q26/Q28 笔记声明。

## 3. SDK（sdk/xmnpu）一致性

镜像扫描（root `git ls-files` vs `sdk/xmnpu/` 同名文件）：

- notes：root 443 vs SDK 440；SDK 缺 3 篇：`notes/xmnpu-p2-reduce-anyd-optin.md`、`notes/xmnpu-p2-tma-loop-decision.md`、`notes/xmnpu-p4-device-rerun-20261228.md`（后者被发布草案引为验收 1 证据）。
- tools/*.py（含子目录）：same=327、diff=6、missing=44。
  - DIFF 6：`tools/xmnpu_compile.py`（root 多 reduce_anyd opt-in，b67f330 2026-12-28，SDK 停在 bdd7dc6/R54）；`tools/xmnpu_lowering.py`（diff 143 行，root b67f330 vs SDK 最后同步 70972f7/R111）；`tools/test_xmnpu_fsr402_scale.py`、`tools/test_xmnpu_int8_qadd.py`、`tools/test_xmnpu_onnx_argmaxmin.py`、`tools/test_xmnpu_onnx_gather_k64.py`（root 侧最后均为 a2355e1 2026-12-25「测试卫生：收紧异常吞错与静默跳过」，SDK 副本更旧）。
  - MISSING 44：多为 FSR4/NX/GPU 时代驱动（fsr4_ref*、tosa_mlir、wgsl_*、nxhost、parse_hlsl*、prepost_gl、run_full、fx_prepost_ref、e2e_demo、extract_weights、build.py、fsr412/lite_demo.py 等）+ `tools/npu/` xnnlc 系列 21 个 + `tools/test_xmnpu_reduce_anyd_optin.py`。`tools/fsr4/`（110 文件）已全镜像；`tools/npu/` C++ 源经 `sdk/xmnpu/src/`（28 文件）镜像。这些排除是否为有意的范围选择，需 lead 确认。
- SDK 内 tracked `__pycache__`/`.pyc`/`.tmp`/`.log` = 0；最大 tracked 文件 `sdk/xmnpu/tools/xmnpu_guard.py` 649,396 B——无临时/大文件污染。
- 独立可理解性：`sdk/xmnpu/README.md`（302KB）为逐轮状态日志，无独立快速开始章节；标题仍标「SDK 快照 2026-12-25 · Round 65」而正文已更新至 R114（标题过期）。`sdk/xmnpu/tools/README.md` 与 `sdk/xmnpu/tools/CHANGELOG.md` 实为 payload-dumper-go（无关第三方 Go 工具）的文件（实测：「An android OTA payload dumper written in Go」、dm-verity FEC/#69）——易误导，建议移除或替换。

## 4. 体积数据

| 口径 | 数值 |
|---|---|
| 工作区总 du | 64G（artifacts 15G、tools 4.7G、models 976M、sdk 1.3G、notes 8.5M、docs 104K） |
| `git archive 3ad1cb4` | 88,852,480 B（≈84.7 MiB）；tracked 总字节 86,990,216 B（≈83 MiB）；2364 文件 |
| sdk/xmnpu tracked | 916 文件 / 22,729,216 B（≈21.7 MiB） |
| sdk/xmnpu 磁盘 | 291M（artifacts 267M 全部 gitignored；tools 14M、notes 8.5M、src 1.5M、out 0） |
| sdk 整体 tracked | 1203 文件 / 24,287,403 B；sdk/npu tracked 242 文件 / 磁盘 105M |

与 AGENTS.md:83「控制 274MB 体积」对照：sdk/xmnpu 磁盘 291M 已超 274M（超出 ~17M，增量几乎全为 ignored artifacts 累积）；tracked 口径 21.7MB 远低于目标。若以 `git archive`/干净检出打包，发布包 ≈85MB，与 274MB 无冲突；风险在于按目录拷贝打包会把 267M ignored artifacts 一并带出。

## 5. 交付缺口（README/docs 承诺 vs tracked 可获取性）

- 脚本：`tools/*.py` 541 文件 tracked ✓；CLI/API 骨架、图编译器、ONNX 前端、内核库均在 tracked 文件内。
- 模型清单：`models/manifest.json`、`models/models.json`、`models/sources.json` tracked ✓；模型文件本体不分发（gitignored），需 `models/download_models.py`（tracked，--help 实测可用，需网络）；**golden 27 个 npz 无获取脚本**（qa_repro 明示「golden 为本地生成，无获取脚本」）→ 干净检出无法复现 golden 验证链。
- 许可证：无任何 LICENSE tracked；README.md:300 已明示「本仓库未附开源许可证；在公开传播前请自行确认…」——非对文档承诺的缺口，但对外发布前需许可证决策。
- 报告：`docs/final-report.md`、`models/reports/*.json`（含 e2e_evidence_20261223/ 8 项证据）tracked ✓；QA 运行 JSON 在 gitignored `artifacts/`（发布草案 §4 已承认）。
- CHANGELOG：`sdk/xmnpu/CHANGELOG.md`、`tools/CHANGELOG.md` tracked ✓；无根级 CHANGELOG。

## 6. 缺口清单（P0/P1/P2）

- **P0（阻断）**：本次审计未发现。干净检出冒烟全部通过或带清晰诊断；无崩溃、无静默降级、无真实代码/文档缺陷。
- **P1（发布前应处理）**：
  1. SDK 镜像滞后：`sdk/xmnpu/tools/xmnpu_compile.py`/`xmnpu_lowering.py` 未同步 b67f330（reduce_anyd opt-in）；4 个测试文件未同步 a2355e1（测试卫生）。发布前需 SDK 重同步，或确认由 R115/R116 批次处理。
  2. golden 数据不可从 tracked 文件复现（无生成/获取脚本）→ 发布验证链断裂；建议补 golden 生成脚本或归档说明。
  3. SDK 缺 3 篇笔记，含被发布草案引为验收 1 证据的 `notes/xmnpu-p4-device-rerun-20261228.md`。
- **P2（建议）**：
  1. `sdk/xmnpu/tools/README.md`+`CHANGELOG.md` 为 payload-dumper-go 无关文件，建议移除/替换。
  2. `sdk/xmnpu/README.md` 标题过期（Round 65 标签）且无独立快速开始章节。
  3. sdk/xmnpu 磁盘 291M > 274M 目标（ignored artifacts 累积），建议清理或重定义打包口径（以 git archive 为准）。
  4. 44 个 tools/*.py 未镜像（多为 FSR4/NX 时代），确认是否为有意范围排除并在 SDK README 说明。
  5. 无根级 CHANGELOG；对外发布需许可证决策（README:300 已声明现状）。

## 7. 待 R115/R116 处理

- reduce_anyd（b67f330）的 SDK 镜像同步与真机验证（Q29 §5 P1-3；默认 off，不阻断发布）。
- 发布说明草案刷新（Q32；草案基线仍为 `3305dde`/R112，见 `docs/xmnpu-v1.0-release-notes-draft.md`）。
- Q29/Q30/Q32/ds 笔记集成（lead 分派）；本审计未将其中尚未合入的内容计为缺陷。

## 8. 限制

- 仅主机/离线；未触设备/adb/su/NPU；未 push。
- 基线 `3ad1cb4`，不含 R115 变更。
- 冒烟用主仓 mlvenv 解释器运行干净树脚本（干净树自身无 mlvenv——此本身即夹具依赖，已计入 §2 分类）。
- `models/download_models.py` 仅验证 --help，未实际下载（需网络）；golden 复现缺口据此判定。
- 临时目录 `.tmp_q33_clean` 测后已清理，未提交任何 artifacts/临时内容。