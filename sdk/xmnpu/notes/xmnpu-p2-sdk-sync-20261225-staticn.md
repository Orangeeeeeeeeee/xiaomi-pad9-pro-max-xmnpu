# Round 52 P2 静态 N 行 TMA 离线生成器集成同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 52（集成 `free-beam/loop8-staticn`，commits `dd93fdf` + `bf27354`）的生成器、测试与文档
  同步进 SDK 快照。**仅主机/离线**；未触设备/ADB、无新 ELF/plan 入库、未改 guard/生产内核、
  未使用 iceman。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,431 文件**（字节以最终求和为准）
  （249 tools / 304 notes.md；notes/ 307 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_p2_staticn_variants.py`（新增：静态 N 行 TMA 生成器） | 26457 | `2072ff7c7ad5616d` |
| `tools/test_xmnpu_p2_staticn_variants.py`（新增：105 checks） | 7495 | `639a362c8134cc5a` |
| `notes/xmnpu-p2-staticn-variants.md`（更新主笔记） | 6669 | `6a9c1e5fe31e0621` |
| `notes/xmnpu-toolchain-status.md`（追 §105） | 255169 | `12dc823d1dea5a03` |
| `notes/xmnpu-v1-acceptance.md`（Round 52 校准） | 106792 | `6357381f9eb562db` |
| `notes/xmnpu-p2-sdk-sync-20261225-staticn.md`（新增同步记录） | — | — |

- 同步文件数：工具 2 个（新增）、notes 4 篇（新增 1、修改 3）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 247 | 249 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 302 | 303 |
| `sdk/xmnpu/notes/` 中文件数 | 305 | 306 |
| `sdk/xmnpu/` 总文件数 | 1427 | **1431** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 297048269 | 297100656 |

说明：tools 数 +2（新增生成器与测试）；notes 新增主笔记更新与同步记录两篇 .md；未新增二进制/模型资产。

## 3. 验证证据

- **实现**：N=1..8 静态 N 行 TMA 生成器；N=8 与 static8 字节一致；N<8 仅离线、不注册 guard、不上机。
- **测试**：`tools/test_xmnpu_p2_staticn_variants.py` **105/0**；py_compile 通过。
- **全量主机回归** `/tmp/free_eval/lead_integrate_staticn/regress.log`（`OVERALL_RC=0`）：IR 35/35（6.43s）、
  lowering 291/291、passes 29/29（27.10s）、compile 32/32、guard 209/209、preflight 65/65（3.121s）、
  robustness 40/40、convtranspose 22/0、staticn 105/0、tilegen 190/0、QA 26/26（38.0s，exit 0）。
- **lead 核对**：free-beam 只读复核 PASS（未使用 iceman）；未修改仓库、未触设备/ADB/NPU。
- **未触设备/ADB、无新 ELF/plan 入库、未改 guard/preflight 规则或 waiver**；N<8 不注册/不上机。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的共享文件一致；`git status` 只包含
  本轮新增/修改文件。

## 4. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_p2_staticn_variants.py
sha256sum tools/xmnpu_p2_staticn_variants.py tools/test_xmnpu_p2_staticn_variants.py \
  notes/xmnpu-p2-staticn-variants.md notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md notes/xmnpu-p2-sdk-sync-20261225-staticn.md
```
