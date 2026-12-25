# Round 48 P4 CI 自包含主机回归 17→21 项同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 48（`.github/workflows/xmnpu-local-ci.yml` self-contained 步骤 17→21；新增
  `test_xmnpu_phase.py`、`test_xmnpu_kgraph_runner_cli.py`、`test_xmnpu_p3_queue.py`、
  `test_xmnpu_p4_queue.py`）的文档与 SDK 快照同步。**仅 CI/文档**；无工具/测试改动（workflow 仅
  根仓库，不入 SDK）；未触设备/ADB、无新 ELF/plan；未使用 iceman。
- 结论：所有共享 notes 文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,422 文件 / 297003629 B**
  （247 tools / 298 notes.md；notes/ 301 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `notes/xmnpu-p4-ci-more.md`（新增主笔记） | 6411 | `884da92d1246f8dc` |
| `notes/xmnpu-toolchain-status.md`（追加 §102） | 246856 | `fb98fff52f09af98` |
| `notes/xmnpu-v1-acceptance.md`（09:33 校准） | 103588 | `cc5ecacc6a437333` |
| `notes/xmnpu-p4-sdk-sync-20261225-ci-more.md`（新增同步记录） | — | — |

- 同步文件数：工具 0 个、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`.github/workflows/xmnpu-local-ci.yml`（仅根仓库）、`README.md`、
  `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md`（手工维护交付说明，按本轮结果更新）。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/复核报告（`/tmp/free_eval/beam_r46/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 247 | 247 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 296 | 298 |
| `sdk/xmnpu/notes/` 中文件数 | 299 | 301 |
| `sdk/xmnpu/` 总文件数 | 1420 | **1422** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 296985710 | **297003629** |

说明：tools 数本轮不变；notes 新增主笔记与同步记录两篇 .md；未新增二进制/模型资产。
字节总数先以 9 位占位符写入，最终值对全部普通文件 `st_size` 求和后统一替换（替换前后长度相同）。

## 3. 验证证据

- **改动**：`.github/workflows/xmnpu-local-ci.yml` 新增 4 条 self-contained 命令（17→21）；
  `test_xmnpu_ops_kernels.py` 与编译器/lowering/内核/guard/preflight 未改。
- **干净归档**：`/tmp/round46_clean_ci.log`（job `bash-5602ffcf4b344c8c`）`git archive HEAD`
  （da5cea2）+ 覆盖 workflow，无 artifacts/prepared/golden，21/21 rc=0、`OVERALL_RC=0`；
  新增 4 项：phase 37/37、kgraph_runner_cli 19/19、p3_queue OK（19 tests）、p4_queue OK（13 tests）。
  PyYAML 解析 OK（jobs=host-local,device-smoke、self_contained_commands=21）。
- **主仓全量回归**：`/tmp/round46_regress.log`（job `bash-1665d58a13db4b0a`，`OVERALL_RC=0`）：
  IR 35/35（5.93s）、lowering 275/275、passes 29/29（23.96s）、compile 32/32、guard 209/209（7.770s）、
  preflight 65/65（2.963s）、robustness 40/40（`--no-write`）、QA 26/26（34.5s）。
- **只读复核**：free-beam **PASS**（Timeline `p4-ci-more-review`、报告 `/tmp/free_eval/beam_r46/review.md`；
  未修改仓库、未触设备/ADB/NPU、未使用 iceman）：独立干净归档 21/21 rc=0、YAML 21 项、新增测试结果一致、
  文档与 workflow 一致；依赖审计确认无 NDK/设备依赖（kgraph_runner_cli 宿主 C++ CLI 需 g++，runner 自带）。
- **未触设备/ADB、无新 ELF/plan、未真机**；未改 guard/preflight 规则或 waiver。
- **同步校验（复制后）**：root/SDK 共享 notes SHA-256 一致；无 9 位占位符残留；`git status` 仅含本轮
  workflow、README、notes 与 SDK 同步文件；`models/reports/p4_robustness.json` 未被写脏。

## 4. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python - <<'PY'
import yaml
from pathlib import Path
w=yaml.safe_load(Path('.github/workflows/xmnpu-local-ci.yml').read_text())
assert w['jobs']['host-local']['steps']
PY
sha256sum notes/xmnpu-p4-ci-more.md notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md notes/xmnpu-p4-sdk-sync-20261225-ci-more.md
```
