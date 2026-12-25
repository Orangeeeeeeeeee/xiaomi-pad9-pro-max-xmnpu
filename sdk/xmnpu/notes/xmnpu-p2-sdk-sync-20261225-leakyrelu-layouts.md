# Round 47 P2 LeakyRelu 布局通用化同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 47（`tools/xmnpu_lowering.py::_lower_leakyrelu` 复用
  `_f32_activation_layout` / `_ready_after_f32_activation`，让 LeakyRelu 的 legacy 四算子与
  TileBackend hook 两条路径都支持 rank-4 NCHW/NHWC、rank-3 NLC、rank-2 NC）的工具、测试与文档
  同步进 SDK 快照。**仅主机/离线**；未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或
  waiver；未使用 iceman。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,420 文件 / 296985710 B**
  （247 tools / 296 notes.md；notes/ 299 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_lowering.py`（修改：`_lower_leakyrelu` 布局/ready + strategy） | 287694 | `8f338648c4105858` |
| `tools/test_xmnpu_lowering.py`（修改：新增 2 checks） | 126126 | `925de669f1d1b914` |
| `notes/xmnpu-p2-leakyrelu-layouts.md`（新增主笔记） | 9013 | `de16ba109e38b47a` |
| `notes/xmnpu-toolchain-status.md`（追 §101） | 244068 | `acbc938bcaac7e47` |
| `notes/xmnpu-v1-acceptance.md`（09:10 校准） | 102634 | `84a1b9ff60d62a95` |
| `notes/xmnpu-p2-sdk-sync-20261225-leakyrelu-layouts.md`（新增同步记录） | — | — |

- 同步文件数：工具 2 个（均修改）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/beam_r47/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 247 | 247 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 294 | 296 |
| `sdk/xmnpu/notes/` 中文件数 | 297 | 299 |
| `sdk/xmnpu/` 总文件数 | 1418 | **1420** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 296961864 | **296985710** |

说明：tools 数本轮不变（仅修改）；notes 新增主笔记与同步记录两篇 .md；未新增二进制/模型资产。
字节总数先以 9 位占位符写入，最终值对全部普通文件 `st_size` 求和后统一替换（替换前后长度相同）。

## 3. 验证证据

- **实现**：`tools/xmnpu_lowering.py::_lower_leakyrelu` 改用
  `_f32_activation_layout(node, "LeakyRelu")` + `_ready_after_f32_activation(...)`；TileBackend hook
  与 legacy 四算子均支持 rank-4 NCHW/NHWC、rank-3 NLC、rank-2 NC；默认 `tile_backend=None` 不变。
- **测试**：`tools/test_xmnpu_lowering.py` 273→**275/275 PASS**（NHWC 链/rank-3/rank-2 parity 与
  NumPy accuracy）；`tools/test_xmnpu_tilegen.py` **190/190 PASS**；`py_compile` 通过。
- **全量主机回归** `/tmp/round47_regress.log`（`OVERALL_RC=0`）：IR 35/35（5.86s）、lowering 275/275（5s）、
  passes 29/29（24.85s）、compile 32/32（6s）、guard 209/209（7.954s）、preflight 65/65（3.041s）、
  robustness 40/40（`--no-write`，26s）、QA 26/26（37.8s）。
- **独立复核**：free-beam 只读复核 **PASS（无阻断 bug）**，报告 `/tmp/free_eval/beam_r47/review.md`
  （未修改仓库、未触设备/ADB/NPU、未使用 iceman）：lowering 275/275、tilegen 190/190；全 65536 f16 位型
  direct generated bitwise equal（alpha=0.2/0.0/-0.3/1000.0）；NCHW/NHWC/rank3/rank2 parity 通过；
  fallback 探针完整 legacy（`legacy_tile_ops=4`）；空张量 6 种空 shape 均 `E_LOWERING`；alpha=inf 在
  importer 阶段 `E_ATTR_VALUE` 拒绝。非阻断：legacy/TileIR ±0 符号差异、alpha 按 f16 舍入、f32 输出
  未接入、stats 按 backend 调用计数、仅主机离线。
- **未触设备/ADB、无新 ELF/plan、未真机**；未改编译器规则或 waiver；只改 lowering、测试与文档。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的共享文件一致；无 9 位占位符
  残留；`git status` 只包含本轮文档/同步文件与 2 个工具/1 个测试改动；`models/reports/p4_robustness.json`
  未被写脏。

## 4. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_tilegen.py
sha256sum tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py \
  notes/xmnpu-p2-leakyrelu-layouts.md notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md notes/xmnpu-p2-sdk-sync-20261225-leakyrelu-layouts.md
```
