# Round 54 P3 memplan slack-read opt-in 同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 54（集成 `free-beam/mem-slack`，commits `3b6e286` + `0983187`）的 memplan slack-read opt-in、
  测试与文档同步进 SDK 快照。**仅主机/离线**；未触设备/ADB/NPU；不新增 ELF/内核字节；默认 memplan 行为不变；
  未使用 iceman。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版计数见 §2（合并后校验）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_memplan.py`（slack-read opt-in 证明与开关） | 118599 | `aea8900e6a535e29` |
| `tools/xmnpu_compile.py`（`--memplan-slack-reads`） | 54605 | `21bb209cf7e997ab` |
| `tools/test_xmnpu_memplan.py`（40/40） | 85635 | `f33afaffde9b6c45` |
| `notes/xmnpu-p3-memplan-slack-reads.md`（新增主笔记） | 3849 | `35f4eaa81ba99c96` |
| `notes/xmnpu-toolchain-status.md`（追 §107） | 261396 | `cc11fac971370c22` |
| `notes/xmnpu-v1-acceptance.md`（Round 54 校准） | 108838 | `2a83354362f506ca` |
| `notes/xmnpu-p3-sdk-sync-20261225-memplan-slack.md`（本同步记录） | — | — |

- 同步文件数：工具 3 个（修改）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 249 | 249 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 306 | 308 |
| `sdk/xmnpu/notes/` 中文件数 | 309 | 311 |
| `sdk/xmnpu/` 总文件数 | 1433 | **1435** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 297122994 | 以合并后最终求和为准 |

说明：tools 数不变；notes 新增主笔记与同步记录两篇 .md；默认 memplan 行为不变；
mnist unproven 20→7、mobilenetv2 144→95，本地 E2E 逐位一致；设备 md5/性能未验证。

## 3. 验证证据

- **实现**：opt-in slack-read 证明；M1 unknown/full-view reader 修复；M2 overlap/gap 掩盖移除；
  M3 `plan_memory(..., slack_reads=False)` / `compile_model(..., memplan_slack_reads=False)` / CLI 开关 / stats 暴露。
- **测试**：`tools/test_xmnpu_memplan.py` **40/40**；新增 gather 默认 unproven/opt-in proven、尾部不足、非 gather、
  多 writer、unknown/full-view reader、self read-write、默认 vs opt-in、compile/CLI 开关与 stats 暴露。
- **全量主机回归** `/tmp/free_eval/lead_integrate_mem/regress.log`（`OVERALL_RC=0`）：memplan 40/40、
  compile 32/32、IR 35/35（5.99s）、lowering 291/291、passes 29/29（25.76s）、guard 209/209（7.901s）、
  preflight 65/65（3.028s）、robustness 40/40、int8_quant_dd PASS、int8_qdq 6/6、
  int8_graph_compile 14/14、QA 26/26（35.6s）。
- **lead 核对**：free-beam 只读复核 PASS（未使用 iceman）；未修改仓库、未触设备/ADB/NPU。
- **限制**：仅主机/离线；设备 md5/性能未验证，不得声称 device proven。GC +4096 假设若改动，equality 条件必须同步收紧；
  gather 输出尾部未来若被解释为语义数据，放行会破坏正确性，因此仅 gather 输出、单 writer 放行。
  其他模型收益尚未系统量化；不新增 ELF/plan 入库、不改 guard/preflight 规则或 waiver。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的共享文件一致；`git status` 只包含
  本轮新增/修改文件。

## 4. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_memplan.py
tools/mlvenv/bin/python tools/xmnpu_compile.py ... --memplan --memplan-slack-reads
tools/mlvenv/bin/python tools/xmnpu_memplan.py ... --memplan-slack-reads
sha256sum tools/xmnpu_memplan.py tools/xmnpu_compile.py tools/test_xmnpu_memplan.py \
  notes/xmnpu-p3-memplan-slack-reads.md notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md notes/xmnpu-p3-sdk-sync-20261225-memplan-slack.md
```
