# Round 56 P3 async Phase A.1–A.4 host-only 增量同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 56（集成 `free-beam/async-survey`，commits `51ebdbd`、`d5ad192`、`c9636a9`、`984d1e5`）
  的 runner preflight、帧 manifest、IO cache plan、runner 生命周期 host mock 测试与调查报告同步进 SDK 快照。
  **仅主机/离线**；未触设备/ADB/NPU；未新增 ELF/plan；未改 guard/preflight 规则或 waiver；
  未改默认 memplan/runner 行为；未使用 iceman。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版计数见 §2（合并后校验）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_runner_preflight.py`（Phase A.1） | 19257 | `93150a0ddf3f12b1` |
| `tools/test_xmnpu_runner_preflight.py`（14 PASS） | 6284 | `4978cf2bb48915d1` |
| `tools/xmnpu_frame_manifest.py`（Phase A.2） | 15503 | `cc576c18245381ae` |
| `tools/test_xmnpu_frame_manifest.py`（13 PASS） | 6586 | `8e6c80ebb04ccde3` |
| `tools/xmnpu_io_cache_plan.py`（Phase A.3） | 10688 | `93abd7fac1f0de61` |
| `tools/test_xmnpu_io_cache_plan.py`（17 PASS） | 8660 | `faae960f3cd9b626` |
| `tools/test_xmnpu_kgraph_runner_lifecycle.py`（4/4） | 7814 | `ba63a7ca94380c4a` |
| `notes/xmnpu-p3-async-survey.md` | 11246 | `020c50902e5d76d1` |
| `notes/xmnpu-toolchain-status.md`（追 §109） | 266252 | `35d178296be9e5ce` |
| `notes/xmnpu-v1-acceptance.md`（Round 56 校准） | 110909 | `531f38b0b57cc340` |
| `notes/xmnpu-p3-sdk-sync-20261225-async-survey.md`（本同步记录） | — | — |

- 同步文件数：工具 7 个（新增）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 249 | 256 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 310 | 312 |
| `sdk/xmnpu/notes/` 中文件数 | 313 | 315 |
| `sdk/xmnpu/` 总文件数 | 1437 | **1445** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 297168685 | 以最终求和为准 |

说明：tools 数 +7（新增 3 个实现 + 4 个测试）；notes 新增调查报告与同步记录两篇 .md；
未新增二进制/模型资产；这些仅 host-only 工具/测试，不代表常驻 runner/权重常驻/双缓冲/零拷贝或设备性能。

## 3. 验证证据

- **Phase A.1–A.4**：runner_preflight 14 PASS、frame_manifest 13 PASS、io_cache_plan 17 PASS、
  kgraph_runner_lifecycle 4/4、kgraph_runner_cli 19/19。
- **全量主机回归** `/tmp/free_eval/lead_integrate_async/regress.log`（`OVERALL_RC=0`）：
  IR 35/35、lowering 291/291、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
  robustness 40/40、memplan 40/40、int8_quant_dd PASS、int8_qdq 6/6、int8_graph_compile 14/14、
  tilegen 190/0、QA 26/26。
- **lead 核对**：free-beam 只读复核待/已按 Round 56 任务执行；未使用 iceman；未触设备/ADB/NPU。
- **限制**：仅主机/离线；未触设备/ADB/NPU；不得写 device proven。这些仅 host-only 工具/测试增量，
  不代表已实现常驻 runner、权重常驻、双缓冲或零拷贝，也不代表设备性能。
  未新增 ELF/plan；未改 guard/preflight 规则或 waiver；未改默认 memplan/runner 行为。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的共享文件一致；`git status` 只包含
  本轮新增/修改文件。

## 4. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_runner_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_frame_manifest.py
tools/mlvenv/bin/python tools/test_xmnpu_io_cache_plan.py
tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_lifecycle.py
tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py
sha256sum tools/xmnpu_runner_preflight.py tools/test_xmnpu_runner_preflight.py \
  tools/xmnpu_frame_manifest.py tools/test_xmnpu_frame_manifest.py \
  tools/xmnpu_io_cache_plan.py tools/test_xmnpu_io_cache_plan.py \
  tools/test_xmnpu_kgraph_runner_lifecycle.py \
  notes/xmnpu-p3-async-survey.md notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md notes/xmnpu-p3-sdk-sync-20261225-async-survey.md
```
