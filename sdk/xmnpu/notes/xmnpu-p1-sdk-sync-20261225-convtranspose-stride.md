# Round 55 P1 ConvTranspose 一般 stride / output_padding 主机 lowering同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 55（集成 `free-beam/ct-stride`，commits `519fcbe` + `3335f95`）的 ConvTranspose 一般
  stride/output_padding 主机 lowering、测试与文档同步进 SDK 快照。**仅主机/离线**；未触设备/ADB/NPU；
  无新 ELF/plan；未改 guard/preflight 规则或 waiver；未使用 iceman。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版计数见 §2（合并后校验）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_lowering.py`（ConvTranspose general stride/output_padding） | 289764 | `aa125163ab3c885f` |
| `tools/test_xmnpu_convtranspose.py`（32/32） | 17571 | `3ce4b33a72098d46` |
| `notes/xmnpu-p1-convtranspose-stride.md`（计数/限制校准） | 3108 | `07d86c8a20d630c4` |
| `notes/xmnpu-toolchain-status.md`（追 §108） | 264059 | `32b5cf9d714145a5` |
| `notes/xmnpu-v1-acceptance.md`（Round 55 校准） | 109935 | `09bae6c23035cfc4` |
| `notes/xmnpu-p1-sdk-sync-20261225-convtranspose-stride.md`（本同步记录） | — | — |

- 同步文件数：工具 2 个（修改）、notes 4 篇（新增 1、修改 3）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 249 | 249 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 308 | 310 |
| `sdk/xmnpu/notes/` 中文件数 | 311 | 313 |
| `sdk/xmnpu/` 总文件数 | 1435 | **1437** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 297151190 | 以合并后最终求和为准 |

说明：tools 数不变；notes 新增主笔记与同步记录两篇 .md；未新增二进制/模型资产。

## 3. 验证证据

- **实现**：ConvTranspose general stride/output_padding；校验 stride>=1、`0 <= output_padding < max(stride,dilation)`；
  等效 Conv padding 加入 output_padding；strided transpose 零插值上采样后 stride=1 等效 Conv。
- **测试**：`tools/test_xmnpu_convtranspose.py` 32/32；`tools/test_xmnpu_lowering.py` 291/291；
  IR 35/35；passes 29/29；compile 32/32；guard 209/209；preflight 65/65；robustness 40/40；
  memplan 40/40；int8_quant_dd PASS、int8_qdq 6/6、int8_graph_compile 14/14；tilegen 190/0；QA 26/26。
- **lead 核对**：free-beam 只读复核待/已按 Round 55 任务执行；未使用 iceman；未触设备/ADB/NPU。
- **限制**：仅主机/离线，未真机；仍仅 rank-4 NCHW、N=1、常量权重/偏置；rank-3/5、N>1、动态权重拒绝；
  strided transpose 物化上采样激活，当前无内存上限；ONNX auto_pad 仍由 importer 解析；
  等效 Conv pads 任一侧 <0 仍拒绝；主机 f16 容差 2e-2。不得声称 device proven。
  未新增 ELF/plan，未改 guard/preflight 规则或 waiver。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的共享文件一致；`git status` 只包含
  本轮新增/修改文件。

## 4. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_convtranspose.py
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
sha256sum tools/xmnpu_lowering.py tools/test_xmnpu_convtranspose.py \
  notes/xmnpu-p1-convtranspose-stride.md notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md notes/xmnpu-p1-sdk-sync-20261225-convtranspose-stride.md
```
