# Round 37 P1 Transpose 通道轴保持布局扩展同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：将 Round 37（P1 Transpose 通道轴保持布局扩展，仅主机 lowering）的工具、测试与文档
  同步进 SDK 快照；**仅主机/离线**，未触设备/ADB、无新 ELF/plan、未改 guard/preflight
  规则或 waiver；未使用 iceman（按用户口径，free-beam 只读复核）。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,400 文件 /
  296724553 B**（247 tools / 276 notes.md；notes/ 279 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_lowering.py`（修改） | 266928 | `9872ffd45869b762` |
| `tools/test_xmnpu_lowering.py`（修改） | 100390 | `200b3f5d29c31362` |
| `notes/xmnpu-p1-transpose-channel-last.md`（新增） | 7703 | `3bb7e11174d55a94` |
| `notes/xmnpu-toolchain-status.md`（追 §91） | 209723 | `6b6b0c290956c64d` |
| `notes/xmnpu-v1-acceptance.md`（05:28 校准） | 93394 | `06794da67db13b23` |
| `notes/xmnpu-p1-sdk-sync-20261225-transpose-channel-last.md`（新增） | 见 §3 复制后校验 | — |

- 同步文件数：工具 2 个（均为修改）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针（`/tmp/free_eval/beam_r37/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools` 顶层 `.py` | 247 | **247** |
| `sdk/xmnpu/notes/*.md` | 274 | **276** |
| `sdk/xmnpu/notes/` 文件 | 277 | **279** |
| `sdk/xmnpu` 文件总数 | 1398 | **1400** |
| `sdk/xmnpu` 字节总数（逐文件求和） | 296689099 | **296724553** |

## 3. 验证证据

- 全量自动同步范围逐文件 SHA-256 比较：root/SDK 无差异（含新增 2 篇 notes）；
  比较结果见本轮 shell 输出。
- 手动计数：`tools` 顶层 `.py` 247、`notes/*.md` 276、`notes/` 文件 279、
  `sdk/xmnpu` 总文件 1400；字节总数为逐文件 `os.path.getsize` 求和。
- 占位替换：`296724553` 在根 README / toolchain §91 / SDK 文档 / 本同步记录中统一替换为
  最终 9 位字节数；文档内不残留其它占位。
- 本轮主证据：`tools/test_xmnpu_lowering.py` **232/232**；主机回归 IR 35/35、
  lowering 232/232、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
  robustness 40/40、QA 26/26（`/tmp/round37_regress2.log`，EXIT=0）；
  free-beam 只读复核 PASS（复核时点 231/231、独立探针 24 置换/13 支持路径 max abs
  ≤ 8.13e-4、无阻断 bug；Medium/Low 已修）。
- 日志/报告：`/tmp/round37_regress2.log`（最终回归，仅主机）；
  `/tmp/free_eval/beam_r37/review.md`、`probe_transpose.py`（free-beam 复核，未入库）。
- 本轮 `tools/xmnpu_lowering.py` / `tools/test_xmnpu_lowering.py` / notes 的 SHA-256 见
  上表；复制后以实际文件重新比对。

## 4. SDK 文档与更新

- `sdk/xmnpu/README.md`：标题追加 Round 37；最新条目置顶，Round 36 去掉「（最新）」；
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 Round 37 条目；
- `sdk/README.md`：新增 Round 37 补同步段落；
- `sdk/xmnpu/notes/xmnpu-toolchain-status.md` §91 与 acceptance 已同步。
- 工具/说明要点：`_lower_transpose` 扩展 rank-4 NHWC 逻辑输入/输出
  （NHWC→NCHW `p[1]==3`、NCHW→NHWC `p[3]==1`、NHWC→NHWC `p[3]==3`）与 rank-3 NLC
  `p[2]==2`，NCHW `p[1]==1` 统一走 helper；复用 `xmnpu_layout_ops.transpose` + dry-run，
  `expand_ir`/材化 `SystemExit` 转 `E_LOWERING`；修复 `unpack_output` 的 NHWC 4D 解包；
  通道轴被置换的 rank-4/rank-3 仍拒绝。仅主机/离线、未真机。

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

- 仅通道轴保持布局族（rank-4 NCHW/NHWC 指定置换 + rank-3 NLC 末轴）；不支持通道轴被置换的
  rank-4（如 `[0,2,1,3]`）或 rank-3 非末轴；未真机验证；无新内核；未改变 P2/P3 冻结项。
- 复核残余风险：各布局族测试以代表性置换为主，C 非 16 倍数只覆盖 C=5，TMA 行步长只测了
  4097×4097 节点上限；已按 review 修 Low/Medium（统一 helper、捕获材化 SystemExit、
  rank-3 清理 H/W、docstring）。
- SDK 快照为同步时点；本轮提交后的 git 状态见仓库与最终汇报。
