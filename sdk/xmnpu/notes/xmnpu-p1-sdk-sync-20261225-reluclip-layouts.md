# Round 50 P1 Relu/Clip 布局扩展集成同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 50（集成 `free-beam/reluclip-layout`，`tools/xmnpu_lowering.py::_lower_relu` /
  `_lower_clip` 复用 `_f32_activation_layout` / `_ready_after_f32_activation`，支持 rank-4 NHWC、
  rank-3 NLC、rank-2 NC）的工具、测试与文档同步进 SDK 快照。**仅主机/离线**；未触设备/ADB、
  无新 ELF/plan、未改 guard/preflight 规则或 waiver；未使用 iceman。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,426 文件**（字节以最终求和为准）
  （247 tools / 302 notes.md；notes/ 305 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_lowering.py`（修改：`_lower_relu`/`_lower_clip` 布局/ready + strategy） | 287283 | `e25cc1a72b46ef98` |
| `tools/test_xmnpu_lowering.py`（合并：Neg/Abs + Relu/Clip tests，291 checks） | 139619 | `5cf41b0f0b5410ae` |
| `notes/xmnpu-p1-reluclip-layouts.md`（更新主笔记） | 2523 | `c8a93e3e75e13446` |
| `notes/xmnpu-toolchain-status.md`（追 §104） | 251693 | `2fd960fd68ae2dba` |
| `notes/xmnpu-v1-acceptance.md`（Round 50 校准） | 105790 | `8b83f616464584b9` |
| `notes/xmnpu-p1-sdk-sync-20261225-reluclip-layouts.md`（新增同步记录） | — | — |

- 同步文件数：工具 2 个（均修改）、notes 4 篇（新增 1、修改 3）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 247 | 247 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 300 | 302 |
| `sdk/xmnpu/notes/` 中文件数 | 303 | 305 |
| `sdk/xmnpu/` 总文件数 | 1424 | **1426** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 297020678 | 以最终求和为准 |

说明：tools 数本轮不变（仅修改）；notes 新增主笔记更新与同步记录两篇 .md；未新增二进制/模型资产。

## 3. 验证证据

- **实现**：`tools/xmnpu_lowering.py::_lower_relu` / `_lower_clip` 复用
  `_f32_activation_layout` + `_ready_after_f32_activation`；支持 rank-4 NCHW/NHWC、rank-3 NLC、rank-2 NC；
  默认 `tile_backend` 行为不变。
- **测试**：`tools/test_xmnpu_lowering.py` 286→**291/291 PASS**（Neg/Abs 5 + Relu/Clip 11，无漏/重）；
  `tools/test_xmnpu_tilegen.py` **190/190 PASS**；`py_compile` 通过。
- **全量主机回归** `/tmp/free_eval/lead_integrate_reluclip/regress.log`（`OVERALL_RC=0`）：IR 35/35（8.49s）、
  lowering 291/291、passes 29/29（31.78s）、compile 32/32、guard 209/209、preflight 65/65（3.114s）、
  robustness 40/40、QA 26/26（37.8s）、tilegen 190/190。
- **lead 核对**：branch lowering 286/0、tilegen 190；集成后 lowering 291/0；free-beam 只读复核
  **PASS（无阻断 bug）**；未修改仓库、未触设备/ADB/NPU、未使用 iceman。
- **未触设备/ADB、无新 ELF/plan、未真机**；未改编译器规则或 waiver；只改 lowering、测试与文档。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的共享文件一致；`git status` 只包含
  本轮文档/同步文件与 2 个工具/1 个测试改动。

## 4. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_tilegen.py
sha256sum tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py \
  notes/xmnpu-p1-reluclip-layouts.md notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md notes/xmnpu-p1-sdk-sync-20261225-reluclip-layouts.md
```

## Erratum（2026-12-25，Round 50 证据更正）

- 原 Round 50 集成报告引用 `/tmp/free_eval/lead_integrate_reluclip/regress.log` 的 QA 段为 26/26，
  但该日志 QA 实际为 17/26：worktree 未链接未跟踪资产 `tools/fsr4/tests/fsr4_ref_64x40_seed0.npz`、
  `tools/npu/out/xmnpu_kgraph_run` 等，9 项因缺资产失败；`artifacts/xmnpu/qa/run_local_tests.py`
  在 FAILS 非空时仍退出 0，故 `QA_RC=0` 被误判为通过。
- lead 在主仓 HEAD `175af9c`（资产齐备）独立复跑得到 **26/26**（日志 `/tmp/free_eval/lead_qa_main_175af9c.log`）。
- 同时修复 `artifacts/xmnpu/qa/run_local_tests.py`：FAILS 非空或 0 个测试时非零退出（最小 hunk）；
  CI（`.github/workflows/xmnpu-local-ci.yml`）已有 `set -e` 语义，无需额外改动。
- 本 erratum 不篡改旧 regress.log；仅修正文档/证据口径。主机/离线，未触设备/ADB/NPU。
