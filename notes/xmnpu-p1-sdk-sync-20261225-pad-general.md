# Round 38 P1 Pad 四维零填充扩展同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：将 Round 38（P1 Pad 四维零填充扩展，仅主机 lowering）的工具、测试与文档同步进
  SDK 快照；**仅主机/离线**，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或
  waiver；未使用 iceman（按用户口径，free-beam 只读复核）。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,402 文件 /
  296752556 B**（247 tools / 278 notes.md；notes/ 281 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_lowering.py`（修改） | 268409 | `1cdf6c12e553d8e8` |
| `tools/test_xmnpu_lowering.py`（修改） | 105382 | `907a28c9605c614f` |
| `notes/xmnpu-p1-pad-general.md`（新增） | 8829 | `a64a4cb2cf9e4047` |
| `notes/xmnpu-toolchain-status.md`（追 §92） | 213581 | `0f5286eac98a3997` |
| `notes/xmnpu-v1-acceptance.md`（05:47 校准） | 94430 | `a03a05b57ac25fc4` |
| `notes/xmnpu-p1-sdk-sync-20261225-pad-general.md`（新增） | 见 §3 复制后校验 | — |

- 同步文件数：工具 2 个（均为修改）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针（`/tmp/free_eval/beam_r38/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools` 顶层 `.py` | 247 | **247** |
| `sdk/xmnpu/notes/*.md` | 276 | **278** |
| `sdk/xmnpu/notes/` 文件 | 279 | **281** |
| `sdk/xmnpu` 文件总数 | 1400 | **1402** |
| `sdk/xmnpu` 字节总数（逐文件求和） | 296724553 | **296752556** |

## 3. 验证证据

- 全量自动同步范围逐文件 SHA-256 比较：root/SDK 无差异（含新增 2 篇 notes）；
  比较结果见本轮 shell 输出。
- 手动计数：`tools` 顶层 `.py` 247、`notes/*.md` 278、`notes/` 文件 281、
  `sdk/xmnpu` 总文件 1402；字节总数为逐文件 `os.path.getsize` 求和。
- 占位替换：根 README / toolchain §92 / acceptance / SDK 文档 /
  本同步记录中统一写入最终 9 位字节数；文档内不残留其它占位。
- 本轮主证据：`tools/test_xmnpu_lowering.py` 232→239→**243/243**；主机回归 IR 35/35、
  lowering 243/243、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
  robustness 40/40、QA 26/26（`/tmp/round38_regress2.log`，EXIT=0）；
  free-beam 只读复核 PASS（复核时点 239/239、独立探针 5 代表+30 随机均通过，
  max abs err ≤0.00065135956；空维度/上限边界 Medium 已修；未使用 iceman）。
- 日志/报告：`/tmp/round38_regress2.log`（最终回归，仅主机）；
  `/tmp/free_eval/beam_r38/review.md`、`probe_pad.py`、`probe_fuzz.py`、
  `probe_empty.py`、`probe_reject.py`（free-beam 复核，未入库）。
- 本轮 `tools/xmnpu_lowering.py` / `tools/test_xmnpu_lowering.py` / notes 的 SHA-256
  见上表；复制后以实际文件重新比对。

## 4. SDK 文档与更新

- `sdk/xmnpu/README.md`：标题追加 Round 38；最新条目置顶，Round 37 去掉「（最新）」；
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 Round 38 条目；
- `sdk/README.md`：新增 Round 38 补同步段落；
- `sdk/xmnpu/notes/xmnpu-toolchain-status.md` §92 与 acceptance 已同步。
- 工具/说明要点：`_lower_pad` 支持 rank-4 NCHW constant-0 的 8 值 pads 四维
  （batch/channel/H/W）；无 channel pad 走 per-N spatial 快路径，有 channel pad 按
  `(n,h)` copy2d（`rows=W, copy=C, src_row=Cp, dst_row=Cp_out`，`N*H<=4096`）；
  空张量输入/输出以 `E_LOWERING` 拒绝；reflect 仍仅 spatial H/W；非零 constant/edge/
  负 pads/rank!=4 仍拒绝。仅主机/离线、未真机。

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
