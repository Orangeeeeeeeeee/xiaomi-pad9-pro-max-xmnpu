# Round 35 P1 Reduce batch/rank-2 轴延伸同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：将 Round 35（P1 Reduce batch/rank-2 轴延伸，仅主机 lowering）的工具、测试与文档
  同步进 SDK 快照；**仅主机/离线**，未触设备/ADB、无新 ELF/plan、未改 guard/preflight
  规则或 waiver；未使用 iceman（按用户指示）。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,396 文件 /
  296656648 B**（247 tools / 272 notes.md；notes/ 275 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 |
|---|---:|
| `tools/xmnpu_lowering.py`（修改） | 252261 |
| `tools/test_xmnpu_lowering.py`（修改） | 90056 |
| `notes/xmnpu-p1-reduce-batch.md`（新增） | 8344 |
| `notes/xmnpu-toolchain-status.md`（追 §89） | 203109 |
| `notes/xmnpu-v1-acceptance.md`（04:31 校准） | 91140 |
| `notes/xmnpu-p1-sdk-sync-20261225-reduce-batch.md`（新增） | 见 §3 复制后校验 |

- 同步文件数：工具 2 个（均为修改）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针（`/tmp/free_eval/beam_r35/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools` 顶层 `.py` | 247 | **247** |
| `sdk/xmnpu/notes/*.md` | 270 | **272** |
| `sdk/xmnpu/notes/` 文件 | 273 | **275** |
| `sdk/xmnpu` 文件总数 | 1394 | **1396** |
| `sdk/xmnpu` 字节总数（逐文件求和） | 296627478 | **296656648** |

## 3. 验证证据

- 全量自动同步范围逐文件 SHA-256 比较：root/SDK 无差异（含新增 2 篇 notes）；比较命令记录
  于本轮 shell 输出（`compare_all_ok`）。
- 手动计数：`tools` 顶层 `.py` 247、`notes/*.md` 272、`notes/` 文件 275、
  `sdk/xmnpu` 总文件 1396；字节总数为逐文件 `os.path.getsize` 求和。
- 占位替换：`296656648` 仅在 Round 35 同步/文档条目中替换为最终 9 位字节数；
  文档内不残留其它占位。
- 本轮主证据：`tools/test_xmnpu_lowering.py` **196/196**；主机回归 IR 35/35、
  lowering 196/196、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
  robustness 40/40、QA 26/26；free-beam 只读复核 PASS（独立探针 62/62）。
- 日志/报告：`/tmp/round35_regress.log`（本轮回归，仅主机）；
  `/tmp/free_eval/beam_r35/review.md`（free-beam 复核，未入库）。
- 本轮 `tools/xmnpu_lowering.py` / `tools/test_xmnpu_lowering.py` 的 SHA-256 见本轮
  同步命令输出与最终回复；文档以实际文件为准。

## 4. SDK 文档与更新

- `sdk/xmnpu/README.md`：标题追加 Round 35；最新条目置顶，Round 34 去掉「（最新）」；
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 Round 35 条目；
- `sdk/README.md`：新增 Round 35 补同步段落；
- `sdk/xmnpu/notes/xmnpu-toolchain-status.md` §89 与 acceptance 已同步。
- 工具/说明要点：`_lower_reduce` 新增 rank-4 `{0}/{0,2}/{0,2,3}` keepdims=1、
  rank-3 `{0}` keepdims 0/1 与 `{0,1}` keepdims=1、rank-2 `{0}` keepdims=1；
  outer=1、D=N/N*H/N*H*W/N*L、inner=H*W*Cp/W*Cp/Cp/L*Cp/Cp；
  既有空间轴/rank-3 轴 1/空 axes noop 不变；仅主机/离线、未真机。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_lowering.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_ir.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_passes.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_compile.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_guard.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_preflight.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_robustness.py --no-write
PYTHONDONTWRITEBYTECODE=1 $PY artifacts/xmnpu/qa/run_local_tests.py
```

## 6. 限制与未决

- 仅 Round 35 结果入快照；未做真机验证，未新增冻结 plan/ELF；
- channel 轴/全轴归约/其它多轴组合、rank-4 batch keepdims=0、NHWC 逻辑视图与
  rank-2 channel 归约仍拒绝；
- rank-3 batch keepdims=0 输出 rank-2 NC `(L,C)`，若下游需要 rank-3 语义需显式 reshape；
- 未来轮次继续 P1 量化/Shape、P2 循环/TMA/生成内核、P3 runner/融合/内存、
  P4 模型/CI/文档。
