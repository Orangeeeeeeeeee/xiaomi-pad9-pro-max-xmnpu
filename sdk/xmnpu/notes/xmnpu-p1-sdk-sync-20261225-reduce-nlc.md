# Round 34 P1 Reduce rank-3 NLC 轴 1 同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的
  自动同步范围（顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：将 Round 34（P1 Reduce rank-3 NLC 轴 1 主机 lowering）的工具、测试与文档
  同步进 SDK 快照；**仅主机/离线**，未触设备/ADB、无新 ELF/plan、未改
  guard/preflight 规则或 waiver；未使用 iceman。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,394 文件 /
  296627478 B**（247 tools / 270 notes.md；notes/ 273 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | SHA-256 | 字节 |
|---|---|---:|
| `tools/xmnpu_lowering.py` | `3a830e19874e413aacd73a3870fb650cb4c34d799e913ffcb3da7f4530340508` | 248787 |
| `tools/test_xmnpu_lowering.py` | `66df7dbe2fcf89b2219844df91deafea9b540dc6d499c4d43a24912da1ddd389` | 84593 |
| `notes/xmnpu-p1-reduce-nlc.md`（新增） | `cf71826bcbd33ebd947f909de4d6bd16c3515452a045610004771917a06ae5f7` | 8278 |
| `notes/xmnpu-toolchain-status.md`（§88） | `b1f9a197b5136f36818939619539eb5aa9599909d27ca31fc1873a55512e8458` | 199669 |
| `notes/xmnpu-v1-acceptance.md`（04:07 校准） | `09eac5be7b60da678cf8bed3586eaa2454f2076cd348b190b563a72c15519cd0` | 90192 |
| `notes/xmnpu-p1-sdk-sync-20261225-reduce-nlc.md`（新增） | 见 §3 复制后校验 | — |

- 同步文件数：工具 2 个（均为修改）、notes 4 篇（新增 2、修改 2）。
- 不在同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针（`/tmp/free_eval/beam_r34/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools` 顶层 `.py` | 247 | **247** |
| `sdk/xmnpu/notes/*.md` | 268 | **270** |
| `sdk/xmnpu/notes/` 文件 | 271 | **273** |
| `sdk/xmnpu` 文件总数 | 1392 | **1394** |
| `sdk/xmnpu` 字节总数（逐文件求和） | 296603181 | **296627478** |

## 3. 验证证据

- 全量自动同步范围逐文件 SHA-256 比较：root/SDK 无差异（含新增 2 篇 notes）。
- 手动计数：`tools` 顶层 `.py` 247、`notes/*.md` 270、`notes/` 文件 273、
  `sdk/xmnpu` 总文件 1394；字节总数为逐文件 `os.path.getsize` 求和。
- 占位替换：`000000000` 仅在 Round 34 同步/文档条目中替换为最终 9 位字节数；
  文档内不残留其它占位。
- 本轮主证据：`tools/test_xmnpu_lowering.py` 179/179；主机回归 IR 35/35、
  lowering 179/179、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
  robustness 40/40、QA 26/26；free-beam 只读复核 PASS（独立探针 22/22）。
- 日志/报告：`/tmp/round34_regress.log`（本轮回归，仅主机）；
  `/tmp/free_eval/beam_r34/review.md`（free-beam 复核，未入库）。

## 4. SDK 文档与更新

- `sdk/xmnpu/README.md`：标题追加 Round 34；最新条目置顶，Round 33 去掉「（最新）」；
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 Round 34 条目；
- `sdk/README.md`：新增 Round 34 补同步段落；
- `sdk/xmnpu/notes/xmnpu-toolchain-status.md` §88 与 acceptance 已同步。
- 工具/说明要点：`_lower_reduce` 支持 rank-3 NLC 轴 1（-2）、keepdims 0/1，
  复用 `xmnpu_ops.reduce(outer=N,D=L,inner=Cp)`；空 axes 非 noop 全轴集合修正为
  `range(rank)`；rank-4 既有行为不变；仅主机/离线、未真机。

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

- 仅 Round 34 结果入快照；未做真机验证，未新增冻结 plan/ELF；
- rank-3 其它 axes、全轴、rank-2、NHWC 逻辑视图及 rank-4 单轴 keepdims=0 仍拒绝；
- 未来轮次需继续推进 P1 量化/Shape、P2 循环/TMA/生成内核、P3 runner/融合/内存、
  P4 模型/CI/文档。
