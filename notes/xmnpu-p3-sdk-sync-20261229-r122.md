# R122 SDK/文档同步记录（2026-12-29，host-only）

- **基线**：main `f0ad84a`（R121）/ worktree `ice/batch-r122`（分支 `ice/batch-r122`）。
- **范围**：仅集成 Q56/Q57 两篇 Qwen 只读审计笔记并做文档/SDK/计数同步；不改编译器代码/合同/豁免/阈值/验收判定；不触设备、不 push。

## 1) Cherry-pick 映射（按序）

| # | 源提交 | 源分支/基线 | 内容 | 本地提交 | 冲突 |
|---|---|---|---|---|---|
| 1 | `f6cbe45` | `qwen/p2-ab2b-prod-gap-refresh` / `c45838b` | 新增 `notes/xmnpu-p2-ab2b-production-gap-refresh.md`（51 行）Q56 AB2b 生产化差距刷新 | `36f2815` | 无 |
| 2 | `c0ef6a0` | `qwen/p2-gemm-route-a-host-audit` / `c45838b` | 新增 `notes/xmnpu-p2-gemm-route-a-host-audit.md`（74 行）Q57 Route A（f16 conv GEMM）主机覆盖/差距审计 | `4ba0cfe` | 无 |

## 2) Q57 P1-1/P1-2 文档说明（仅文档，不改代码/CLI 默认值）

- 当前 Route A f32 MatMul 走 CLI 需显式 `--precision f16`（默认 auto/f32 会 exit 3 且诊断清晰；门控见 `tools/xmnpu_compile.py:483`）。
- f16 GEMM route 数值契约采用 Path C 声明的 `atol/rtol=2e-2`（`notes/xmnpu-p2-gemm-shapes.md` §5）；与既有无冲突，不改写旧历史事实/验收判定。
- ULP/验收口径仍以 `notes/xmnpu-v1-acceptance.md` 与 `notes/xmnpu-general-compiler-roadmap.md` §0 为准；未改 `AGENTS.md`。
- 同步位置：`README.md`、`sdk/xmnpu/README.md`（最小 hunk 追加，保留历史）、`docs/xmnpu-v1.0-release-notes-draft.md`（+sdk 镜像）、`sdk/xmnpu/CHANGELOG.md`、`docs/final-report.md`（+sdk 镜像）、`notes/xmnpu-toolchain-status.md` §176（+sdk 镜像）。

## 3) 文档/SDK 变更文件

- 根/SDK README：追加 R122 段（Q56/Q57 集成 + Q57 P1-1/P1-2 说明；SDK README 保留历史，未整文件覆盖）。
- `sdk/xmnpu/CHANGELOG.md`：新增 R122 条目。
- `docs/xmnpu-v1.0-release-notes-draft.md` + `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md`：R122 事实同步。
- `docs/final-report.md` + `sdk/xmnpu/docs/final-report.md`：R122 事实补注。
- `notes/xmnpu-toolchain-status.md` + `sdk/xmnpu/notes/xmnpu-toolchain-status.md`：新增 §176。
- 笔记镜像：`sdk/xmnpu/notes/xmnpu-p2-ab2b-production-gap-refresh.md`、`sdk/xmnpu/notes/xmnpu-p2-gemm-route-a-host-audit.md`、`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261229-r122.md`（本记录镜像）。
- 未触碰：`notes/xmnpu-p2-qlinearmatmul-int8-audit.md`（Q58 保留）、`notes/xmnpu-v1-acceptance.md`、`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` §0。

## 4) 计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）

- `tools_top_level_py=350`
- `notes_md=486`（+2：Q56/Q57）
- `notes_top_level_files=489`
- `sdk_xmnpu.tracked count=983 file_bytes=24139175`（+3 相对 R121 tracked 980：Q56/Q57 + R122 sync note）
- `sdk_xmnpu.disk count=983 file_bytes=24139175`
- `sdk_xmnpu.du_bytes=24188805`

## 5) 回归

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS（FAILS: []） |
| `git diff --check` | 通过（无输出） |

说明：worktree 缺 gitignored `tools/mlvenv` 与 `artifacts/` 夹具；为跑 QA 临时创建只读 symlink 指向主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/{tools/mlvenv,artifacts}`，验证后已删除，工作树恢复 clean（仅预期新增/修改纳入提交）。

## 6) 限制 / 需 lead 裁决

- 本轮未触设备/未 push/未改编译器代码、合同、豁免、阈值、验收判定。
- Q57 P1-1（auto/f32 MatMul → exit 3）与 P1-2（2e-2 vs ULP 口径）**仅文档说明**；是否调整 CLI 默认路由或验收口径由 lead/用户裁决（不在本批范围）。
- Q56：AB2b 生产化核心差距未变（无 GEMM f32 IR 节点、tileir box_rows=1/row_tiles>1 拒绝、B 窗口 0x2000 硬编码、无 8 节点共享 B lowerer、oracle/interpret 无 AB2b f32、guard 不校验 p3[1]/f00/f10）；Route B（M8N f32 IR）暂不建议，Route A 可作第一增量（均需后续独立任务/裁决）。
- Gate M2 未达成、验收 3/4 仍 PARTIAL；不得宣称 device proven / M2 达成 / 生产化完成 / 发布就绪。
- Q58 `notes/xmnpu-p2-qlinearmatmul-int8-audit.md` 保留下一批，未触碰。
