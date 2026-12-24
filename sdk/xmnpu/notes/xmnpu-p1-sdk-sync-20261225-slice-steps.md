# Round 36 P1 Slice 非通道轴正步长同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：将 Round 36（P1 Slice 非通道轴正步长，仅主机 lowering）的工具、测试与文档
  同步进 SDK 快照；**仅主机/离线**，未触设备/ADB、无新 ELF/plan、未改 guard/preflight
  规则或 waiver；未使用 iceman（按用户指示，free-beam 只读复核）。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,398 文件 /
  296689099 B**（247 tools / 274 notes.md；notes/ 277 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_lowering.py`（修改） | 258667 | `1cda662ea69dfc85` |
| `tools/test_xmnpu_lowering.py`（修改） | 93825 | `078c90e245f63f02` |
| `notes/xmnpu-p1-slice-steps.md`（新增） | 10038 | `c122e57e23fe9839` |
| `notes/xmnpu-toolchain-status.md`（追 §90） | 206348 | `82ed474fca35ff85` |
| `notes/xmnpu-v1-acceptance.md`（04:57 校准） | 92235 | `9c9a4a9b73de823c` |
| `notes/xmnpu-p1-sdk-sync-20261225-slice-steps.md`（新增） | 见 §3 复制后校验 | — |

- 同步文件数：工具 2 个（均为修改）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针（`/tmp/free_eval/beam_r36/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools` 顶层 `.py` | 247 | **247** |
| `sdk/xmnpu/notes/*.md` | 272 | **274** |
| `sdk/xmnpu/notes/` 文件 | 275 | **277** |
| `sdk/xmnpu` 文件总数 | 1396 | **1398** |
| `sdk/xmnpu` 字节总数（逐文件求和） | 296656648 | **296689099** |

## 3. 验证证据

- 全量自动同步范围逐文件 SHA-256 比较：root/SDK 无差异（含新增 2 篇 notes）；
  比较结果见本轮 shell 输出。
- 手动计数：`tools` 顶层 `.py` 247、`notes/*.md` 274、`notes/` 文件 277、
  `sdk/xmnpu` 总文件 1398；字节总数为逐文件 `os.path.getsize` 求和。
- 占位替换：`296689099` 在根 README / toolchain §90 / SDK 文档 / 本同步记录中统一替换为
  最终 9 位字节数；文档内不残留其它占位。
- 本轮主证据：`tools/test_xmnpu_lowering.py` **218/218**；主机回归 IR 35/35、
  lowering 218/218、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
  robustness 40/40、QA 26/26（`/tmp/round36_regress2.log`，EXIT=0）；
  free-beam 只读复核 PASS（复核时点 212/212、独立探针 51/51、无阻断 bug）。
- 日志/报告：`/tmp/round36_regress2.log`（最终回归，仅主机）；
  `/tmp/free_eval/beam_r36/review.md`、`probe.py`（free-beam 复核，未入库）。
- 本轮 `tools/xmnpu_lowering.py` / `tools/test_xmnpu_lowering.py` / notes 的 SHA-256 见
  上表；复制后以实际文件重新比对。

## 4. SDK 文档与更新

- `sdk/xmnpu/README.md`：标题追加 Round 36；最新条目置顶，Round 35 去掉「（最新）」；
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 Round 36 条目；
- `sdk/README.md`：新增 Round 36 补同步段落；
- `sdk/xmnpu/notes/xmnpu-toolchain-status.md` §90 与 acceptance 已同步。
- 工具/说明要点：`_lower_slice` 支持 rank-4 N/H/W、rank-3 N/L、rank-2 N 的 `step>1`；
  通道轴 step=1 保持，负步长/多轴/NHWC/空结果/shape 不符拒绝；新增长度公式与输出
  shape 校验；复核后加 4096 显式 copy2d 调用上限（六个 strided 分支 fail-closed）。
  仅主机/离线、未真机。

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

- 仅单轴正步长；不支持负步长、多轴组合、通道轴 step>1、任意 rank/NHWC 逻辑视图；
  未真机验证；无新内核；未改变 P2/P3 冻结项。
- 复核后 4096 cap 是本轮新增（复核时点 212/212 不含），由主代理补 6 个拒绝用例并完成
  218/218 与全量回归，未进行第二轮独立复核。
- SDK 快照为同步时点；本轮提交后的 git 状态见仓库与最终汇报。
