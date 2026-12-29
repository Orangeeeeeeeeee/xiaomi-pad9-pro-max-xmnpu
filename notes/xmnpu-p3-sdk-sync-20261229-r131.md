# xmnpu R131 P3 SDK/文档同步记录（2026-12-29）

- 分支：`ice/batch-r131`（worktree `.worktrees/ice_batch_r131`）
- 基线：main `96e31f1`（R130：Q76–Q81 文档/SDK/证据声明同步，docs-only；QA 30/30）
- R131：本批 docs/notes/SDK 镜像同步，hash 待本批提交后确定（不写死）
- 设备：未触设备/未 push；仅主机/离线

## 纳入（cherry-pick，按序；无冲突）
- `bd4e749`（qwen/v1-release-hygiene）→ `a5f929e`：`notes/xmnpu-v1-release-hygiene-audit.md`（Q82）
- `24e5a9f`（qwen/v1-release-hygiene-fixes）→ `f876a80`：Q83 掩码 `sdk/docs/onfix_1063667.html` 两处会话级 CSRF token 为 `[REDACTED]`；同步 4 篇 SDK notes（`xmnpu-general-compiler-roadmap.md`、`xmnpu-mimo-xiaoai-assets-inventory.md`、`xmnpu-p3-sdk-sync-20261228-r109.md`、`xmnpu-v1-release-matrix.md`）；新增 `notes/xmnpu-v1-release-hygiene-fixes.md`
- `ff2e648`（qwen/v1-release-runbook）→ `87d341a`：`notes/xmnpu-v1-release-runbook.md`（Q84）
- `a2846f7`（qwen/v1-sdk-tools-mirror-audit）→ `dfe7d33`：`notes/xmnpu-v1-sdk-tools-mirror-audit.md`（Q85）
- `9d32588`（qwen/v1-release-runbook-validation）→ `1a05e21`：`notes/xmnpu-v1-release-runbook-validation.md`（Q86）
- `ae0cb8d`（qwen/v1-release-runbook-update）→ `c95c340`：更新 `notes/xmnpu-v1-release-runbook.md`（Q87）

## 额外独立提交
- `2aaadae` `docs/notes: R131 同步 2 篇 notes 漂移`：修复 root↔SDK 同名不一致（以 root `notes/` 为源，逐字节同步）——`notes/xmnpu-p1-sdk-sync-20261225-layernorm.md`、`notes/xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`（SDK 侧多余历史头部对齐 root）。同步后两篇 root/SDK SAME。

## Q83 安全核查（token）
- `sdk/docs/onfix_1063667.html`：两处已掩码（line 6 `meta name="csrf-token" content="[REDACTED]"`；line 462 `_token: '[REDACTED]'`）。root 无 `docs/onfix_1063667.html`。
- 仓内敏感串 grep 命中均为 `[REDACTED]`/禁令文本/审计记录说明；**未见真实 token 残留**。

## B/C 决策标注（未纳入，待用户/lead 决策）
- B 类：**不新增** `test_xmnpu_reduce_anyd_optin.py` 到 SDK（Q85 审计标注）。
- C 类：**不新增** `tools/npu` / `tools/fsr412` 文件到 SDK（Q85 审计标注）。
- 本批不改 guard/合同/waiver/CLI/验收判定/阈值/默认行为；不改代码。

## 文档/SDK 同步（本批）
- 根/SDK 镜像同步：`README.md`、`sdk/xmnpu/README.md`（标题更新到 R130/96e31f1；新增 R131 节；R130 “hash 待定”补实为 96e31f1）、`sdk/xmnpu/CHANGELOG.md`（新增 R131 条目）、`docs/final-report.md`+SDK、`docs/xmnpu-v1.0-release-notes-draft.md`+SDK（R130 hash 补实、补 R131 事实、§7/索引已含 R127–R130 且本批补 R131 事实）、`notes/xmnpu-v1-acceptance.md`+SDK、`notes/xmnpu-toolchain-status.md`+SDK（新增 §185 R131）。
- Q82–Q87 六篇笔记镜像到 `sdk/xmnpu/notes/`（与 root 同名逐字节一致）。
- 新增本记录 `notes/xmnpu-p3-sdk-sync-20261229-r131.md`（并镜像到 SDK）。
- 未改：`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`、`.gitignore`、`tools/` 代码/guard/CLI/验收判定/阈值/合同/waiver、`artifacts/`；未新增 B/C 文件。

## root/SDK cmp 结果（排除 README；README 根/SDK 有意不同）
- 同名 notes：DIFF_COUNT 0（全部 SAME）。
- 关键 docs 同名一致：`docs/final-report.md`、`docs/xmnpu-v1.0-release-notes-draft.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-release-runbook.md`、`notes/xmnpu-p3-sdk-sync-20261229-r131.md` 均 SAME。

## 验证
- `git diff --check`：通过（无输出）。
- `git diff --name-only 96e31f1..HEAD`：仅 docs/notes/sdk docs/notes/README/CHANGELOG/onfix 掩码；无 `AGENTS.md`、无 `notes/xmnpu-general-compiler-roadmap.md`、无 `.gitignore`、无 `tools/` 代码、无 `artifacts/`、无 `test_xmnpu_reduce_anyd_optin.py`/`tools/npu`/`tools/fsr412` 新增。
- 本地 QA（`/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py`）：`30/30 PASS (37.3s)`，FAILS: []（worktree 缺 gitignored 夹具，使用临时只读 symlink 指向 main 跑测，结束后清理）。
- `tools/xmnpu_doc_counts.py --json`（主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目` 实测，2026-12-29）：

```json
{
  "counts": {
    "notes_md": {
      "source": "os.scandir(notes/) 顶层，仅 *.md 文件",
      "value": 526
    },
    "notes_top_level_files": {
      "source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）",
      "value": 529
    },
    "sdk_xmnpu": {
      "disk": {
        "count": 1767,
        "file_bytes": 303226759,
        "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）",
        "status": "ok"
      },
      "du": {
        "du_bytes": 303305688,
        "source": "du -sb /vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）",
        "status": "ok"
      },
      "tracked": {
        "count": 1035,
        "file_bytes": 24813396,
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
- 未触设备/未 push/未改验收判定/阈值/guard/代码/CLI/默认行为。
- B/C（`test_xmnpu_reduce_anyd_optin.py`、`tools/npu`/`tools/fsr412`）仍待用户/lead 决策。
- D1–D9 待用户/lead 决策（见 `notes/xmnpu-v1-release-decision-brief.md`）；Q73 runner 入库/`.gitignore` 放行未实施。
- 验收 1/2 PASS，3/4 PARTIAL，M2 未达成；不宣称发布就绪/已归档。
- main 仍为 `96e31f1`（本提交后可 `git merge --ff-only ice/batch-r131`）。
