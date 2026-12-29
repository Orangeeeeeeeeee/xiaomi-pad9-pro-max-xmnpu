# xmnpu R130 P3 SDK/文档同步记录（2026-12-29）

- 分支：`ice/batch-r130`（worktree `.worktrees/ice_batch_r130`）
- 基线：main `6568c9f`（R129：P2-1 lower_graph f32 fail-closed + Q74/beam 评审 + Q75 审计；QA 30/30 37.3s）
- R130：本批 docs-only 同步，hash 待本批提交后确定（不写死）
- 设备：未触设备/未 push；仅主机/离线

## 纳入（cherry-pick，按序）
- `dcb88b9`（qwen/v1-acceptance-final-audit）→ worktree `b71bb42`：`notes/xmnpu-v1-acceptance-124-final-audit.md`
- `86b7c18`（qwen/v1-docs-sync-plan）→ worktree `8dad804`：`notes/xmnpu-v1-final-doc-sync-plan.md`
- `9b60043`（qwen/v1-release-decision-brief）→ worktree `a761d0f`：`notes/xmnpu-v1-release-decision-brief.md`
- `3561662`（qwen/v1-sdk-package-smoke）→ worktree `983fcaa`：`notes/xmnpu-v1-sdk-package-smoke.md`
- `8a5eee5`（qwen/v1-evidence-archive-manifest）→ worktree `37b5f84`：`notes/xmnpu-v1-evidence-archive-proposal.md`
- `c1839d1`（qwen/v1-final-docs-draft）→ worktree `0c1c930`：`notes/xmnpu-v1-final-docs-replacement-draft.md`

（6 笔记提交在本 worktree 分支上已存在；本批未重复 cherry-pick，仅做 SDK 镜像/文档同步。）

## Q81 [可立即应用] 已应用（最小 hunk）
- `README.md`：补 R130 近期更新节；payload-dumper-go 标注为非 xmnpu SDK 主线交付物（保留/待决，不删除）；新增“QA / 证据复现声明（当前状态，D7 未批准前默认）”（QA 30/30 R128+、runner gitignored/Q73 未实施；证据分发 ① 默认 gitignored+Q80 清单，D7 未批准不写“已归档”；perf-audit Q75 交叉引用，验收 3 仍 PARTIAL）。
- `sdk/xmnpu/README.md`：标题更新到 R129/main 6568c9f（R130 待定）；补 R130 更新节；补 Q79 SDK 定位/快速开始（SDK 单独可用范围）；payload-dumper 非主线注。
- `sdk/xmnpu/CHANGELOG.md`：新增 R130 条目（docs-only，hash 待定）。
- `notes/xmnpu-v1-acceptance.md` + `sdk/xmnpu/notes/xmnpu-v1-acceptance.md`：顶部时间补 R129 main 6568c9f/R130 待定；新增 2026-12-29 当前事实注（不改验收判定/阈值）。
- `notes/xmnpu-toolchain-status.md` + `sdk/xmnpu/notes/xmnpu-toolchain-status.md`：§2 QA 计数注释更新为 30 项（R128+，runner gitignored，Q73 方案）；新增 §184 R130 记录。
- `docs/final-report.md` + `sdk/xmnpu/docs/final-report.md`：补 R130 docs-only 事实注（D7 未批准不写“已归档”）。
- `docs/xmnpu-v1.0-release-notes-draft.md` + `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md`：补 R129/R130 事实同步注、§6 可用性评估更新到 R129 main 6568c9f、§7 补 R118-R129/R130 最小批次表；D1-D9 待决。
- `sdk/xmnpu/notes/` 镜像 Q76-Q81 六篇笔记（与 root 同名逐字节一致）。
- 根/SDK 同名文档 cmp 校验：release-notes/final-report/toolchain-status/acceptance SAME；Q76-Q81 notes SAME。

## Q81 [待用户批准] 未应用（严格保留）
- 未改 `AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`、`.gitignore`、验收判定/阈值/guard/代码/CLI/默认行为。
- 未改 README 当前 QA 计数声明中的历史“26/26”表述（Q81 标注 D2 待裁决）；仅新增段落声明当前 QA 30/30（R128+）。
- 未应用 D7 版本②（未写“已归档”）；未应用 D1/D3-D6/D8/D9；未把未决决策写成已定。
- 未改历史 26/26 断言；R130 hash 未写死（写“待定/本批”）。

## 验证
- `git diff --check`：通过（无输出）。
- root/SDK 同名文档 cmp：release-notes/final-report/toolchain-status/acceptance SAME。
- 本地 QA（`artifacts/xmnpu/qa/run_local_tests.py`）：本 worktree 缺少 `artifacts/` 夹具与 `tools/fsr4/tests/fsr4_ref_64x40_seed0.npz` 等数据，直接运行 21/30 PASS；在主仓同 runner + 完整夹具环境下最近基线为 R129 `30/30 PASS (37.3s)`（main 6568c9f）。本批仅 docs/notes/SDK 文档同步，无代码/测试逻辑变更；未在 worktree 内伪造夹具入库。**建议 lead 在主仓/完整夹具环境复跑 QA 30/30 确认。**
- `tools/xmnpu_doc_counts.py --json`（主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目` 实测，2026-12-29）：

```json
{
  "counts": {
    "notes_md": {
      "source": "os.scandir(notes/) 顶层，仅 *.md 文件",
      "value": 519
    },
    "notes_top_level_files": {
      "source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）",
      "value": 522
    },
    "sdk_xmnpu": {
      "disk": {
        "count": 1755,
        "file_bytes": 303079605,
        "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）",
        "status": "ok"
      },
      "du": {
        "du_bytes": 303157455,
        "source": "du -sb /vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）",
        "status": "ok"
      },
      "tracked": {
        "count": 1023,
        "file_bytes": 24666242,
        "source": "git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和",
        "status": "ok"
      }
    },
    "tools_top_level_py": {
      "source": "os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）",
      "value": 357
    }
  },
  "extra_dirs": {},
  "root": "/vol1/1000/DeepSeek 工作区/小米Pad项目",
  "schema_version": 1
}
```

## 边界/残留
- 未触设备/未 push/未改验收判定。
- Q73（QA runner 入库/`.gitignore` 放行）未实施；D1-D9 待用户决策。
- main 仍为 `6568c9f`（本提交后可 `git merge --ff-only ice/batch-r130`）。
