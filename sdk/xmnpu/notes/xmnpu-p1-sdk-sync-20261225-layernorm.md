# Round 57 P1 ONNX 前端 v2（LayerNormalization importer 分解）SDK 同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 57（`ice/integrate-frontend`，基线 `6778e1b`；按序 cherry-pick `free-beam/frontend-v2 @ e7dff22`
  的 `d5c028c`/`b924ae8`/`a0ad874`/`e7dff22`）的 LayerNormalization importer 分解与测试、调查/笔记同步进 SDK 快照。
- 事实口径：LayerNormalization 仅 importer 分解与常量折叠（f16/f32；stash_type 默认/仅 1；Scale 必填；f64 拒绝）。
  标准 LayerNorm 在 P1 lowering 仍**不可**端到端 interpret（ReduceMean 通道轴、elementwise 非恒定广播、Cast f32 alias；
  返回 `E_LOWERING`）。**仅主机/离线**；未触设备/ADB/NPU；不得写 device proven。未新增 ELF/plan；未改 lowering/guard
  阈值/默认行为/设备路径；未改默认 memplan/runner 行为。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_onnx_importer.py` | 239888 | `ba2688bb8e044ff1` |
| `tools/test_xmnpu_ir.py` | 156130 | `3b818560fa3e4695` |
| `notes/xmnpu-p1-frontend-v2-survey.md` | 1633 | `73dbd3ab8c084af3` |
| `notes/xmnpu-p1-layernorm-decomp.md` | 4356 | `257f79547b3705b1` |
| `notes/xmnpu-toolchain-status.md`（追 §110） | 见文件 | 见 `sha256sum` |
| `notes/xmnpu-v1-acceptance.md`（Round 57 校准） | 见文件 | 见 `sha256sum` |
| `notes/xmnpu-p1-sdk-sync-20261225-layernorm.md`（本记录） | — | — |

- 同步文件数：工具 2 个（修改）、notes 4 篇（新增 3、修改 2，含本记录）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`（除已跟踪基线外）、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/`）。

## 2. 本轮同步计数

| 项 | 同步前（Round 56） | 终版 |
|---|---:|---:|
| `tools/` 顶层 `.py` 数 | 256 | 256 |
| `notes/` 中 `.md` 数 | 312 | 315 |
| `notes/` 中文件数 | 315 | 318 |
| `sdk/xmnpu/tools/` 中顶层 `.py` 数 | 256 | 256 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 312 | 315 |
| `sdk/xmnpu/notes/` 中文件数 | 315 | 318 |
| `sdk/xmnpu/` 总文件数（本 worktree 磁盘 rglob） | 714（worktree 基线，不含主仓未入库 artifacts） | **717** |
| `sdk/xmnpu/` 总字节（本 worktree 磁盘 rglob） | 18,850,235 | **18,886,714** |
| `sdk/xmnpu/` 总文件数（Round56 主仓磁盘口径，含主仓未入库 sdk/xmnpu/artifacts） | 1,446 | **1,449（合入主仓后预计）** |
| `sdk/xmnpu/` 总字节（同上口径） | 297,263,598（主仓实测） | **297,300,077（合入主仓后预计）** |

说明：tools 数不变（2 个修改）；notes 新增 3 篇 .md（survey、layernorm decomp、本 sync note）；未新增二进制/模型资产。

## 3. 验证证据（主机/离线）

- **IR/lowering**：`test_xmnpu_ir.py` 36/36（含 LayerNorm 语义/诊断/边界）；`test_xmnpu_lowering.py` 291/291。
- **全量主机回归** `/tmp/free_eval/lead_integrate_frontend/regress.log`：
  passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、memplan 40/40、
  int8_quant_dd PASS、int8_qdq 6/6、int8_graph_compile 14/14、runner_preflight 14、frame_manifest 13、
  io_cache_plan 17、kgraph_runner_lifecycle 4/4、kgraph_runner_cli 19/19、tilegen 190/0、QA 26/26。
- **限制**：仅主机/离线；未触设备/ADB/NPU；不得写 device proven。标准 LayerNorm 在 P1 lowering 仍不可端到端 interpret
  （ReduceMean 通道轴、elementwise 非恒定广播、Cast f32 alias；返回 E_LOWERING）。未新增 ELF/plan；未改 lowering/guard
  阈值/默认行为/设备路径。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的共享文件一致；`git status` 只包含本轮新增/修改文件。

## 4. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_ir.py
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
# 全量主机回归见 /tmp/free_eval/lead_integrate_frontend/regress.log
sha256sum tools/xmnpu_onnx_importer.py tools/test_xmnpu_ir.py \
  notes/xmnpu-p1-frontend-v2-survey.md notes/xmnpu-p1-layernorm-decomp.md \
  notes/xmnpu-p1-sdk-sync-20261225-layernorm.md \
  notes/xmnpu-toolchain-status.md notes/xmnpu-v1-acceptance.md
```
