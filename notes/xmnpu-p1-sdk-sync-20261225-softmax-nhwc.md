# Round 39 P1 Softmax rank-4 NHWC 最后一轴同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：将 Round 39（P1 Softmax rank-4 NHWC 逻辑布局最后一轴，仅主机 lowering）的工具、测试与
  文档同步进 SDK 快照；**仅主机/离线**，未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则
  或 waiver；未使用 iceman（按用户口径，free-beam 只读复核）。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,404 文件 /
  296777403 B**（247 tools / 280 notes.md；notes/ 283 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_lowering.py`（修改） | 270810 | `4dedd66f1d638abc` |
| `tools/test_xmnpu_lowering.py`（修改） | 107908 | `dbb43156b54f47c9` |
| `notes/xmnpu-p1-softmax-nhwc.md`（新增） | 7135 | `55a5f267b08012a0` |
| `notes/xmnpu-toolchain-status.md`（追 §93） | 217029 | `e2c88123ea4852ef` |
| `notes/xmnpu-v1-acceptance.md`（06:05 校准） | 95601 | `05af5c93ed12e47e` |
| `notes/xmnpu-p1-sdk-sync-20261225-softmax-nhwc.md`（新增） | 见 §3 复制后校验 | — |

- 同步文件数：工具 2 个（均为修改）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针（`/tmp/free_eval/beam_r39/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools` 顶层 `.py` | 247 | **247** |
| `sdk/xmnpu/tools/xmnpu_*.py` | 132 | **132** |
| `sdk/xmnpu/notes/*.md` | 278 | **280** |
| `sdk/xmnpu/notes/` 文件 | 281 | **283** |
| `sdk/xmnpu` 文件总数 | 1402 | **1404** |
| `sdk/xmnpu` 字节总数（逐文件求和） | 296752556 | **296777403** |

## 3. 验证证据

- 全量自动同步范围逐文件 SHA-256 比较：root/SDK 无差异（含新增 2 篇 notes）；
  比较结果见本轮 shell 输出。
- 手动计数：`tools` 顶层 `.py` 247、`notes/*.md` 280、`notes/` 文件 283、
  `sdk/xmnpu` 总文件 1404；字节总数为逐文件 `os.path.getsize` 求和。
- 占位替换：根 README / toolchain §93 / SDK 文档 / 本同步记录中统一写入最终 9 位字节数；
  文档内不残留其它占位。
- 本轮主证据：`tools/test_xmnpu_lowering.py` 243→**248/248**；主机回归 IR 35/35、
  lowering 248/248、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
  robustness 40/40、QA 26/26（`/tmp/round39_regress2.log`，EXIT=0）；
  free-beam 只读复核 PASS（复核时点 246/246；8 个 NHWC + 3 个 NCHW + rank2/3 探针通过，
  max abs err ≤0.00028800964；NHWC 非末轴与 NCHW axis=3/-1 结构化拒绝；未使用 iceman）；
  空张量/rows=0 的 Low 项已用 guard + 2 checks 修复并终版回归。
- 日志/报告：`/tmp/round39_regress2.log`（最终回归，仅主机）；
  `/tmp/free_eval/beam_r39/review.md`、`probe_softmax.py`（free-beam 复核，未入库）。
- 本轮 `tools/xmnpu_lowering.py` / `tools/test_xmnpu_lowering.py` / notes 的 SHA-256
  见上表；复制后以实际文件重新比对。

## 4. SDK 文档与更新

- `sdk/xmnpu/README.md`：标题追加 Round 39；最新条目置顶，Round 38 去掉「（最新）」；
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 Round 39 条目；
- `sdk/README.md`：新增 Round 39 补同步段落；
- `sdk/xmnpu/notes/xmnpu-toolchain-status.md` §93 与 acceptance 已同步。
- 工具/说明要点：`_lower_softmax` 支持 rank-4 逻辑 NHWC `[N,H,W,C]`（物理
  `[N,H,W,Cp]`）的 `axis=3/-1`；校验 ready shape/Cp，复用 `xmnpu_ops.softmax_f16`
  （`rows=N*H*W, cols=C, cp=Cp`），输出保持 NHWC 逻辑布局并由既有 `unpack_output`
  解包；空张量以 `E_LOWERING` 拒绝；NCHW `axis=1`、rank-2/rank-3 不变；NHWC 非末轴
  仍拒绝。仅主机/离线、未真机。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
PYTHONDONTWRITEBYTECODE=1 $PY -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_lowering.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_ir.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_passes.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_compile.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_guard.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_preflight.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_robustness.py --no-write
PYTHONDONTWRITEBYTECODE=1 $PY artifacts/xmnpu/qa/run_local_tests.py
```
