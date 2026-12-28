# xmnpu P3/SDK 同步记录 — 2026-12-29 Round 127（Q66/Q67/Q68/M8N 方案/ds flatten+batch 工具/Q69 集成，host-only）

## 范围
- 基线：main `6a118e5`（R126）。
- worktree：`.worktrees/ice_batch_r127` / 分支 `ice/batch-r127`。
- 仅本地集成；不 push；未触设备/adb/su/NPU/重启；不改验收判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）；不改编译器/guard/合同/waiver/阈值/验收判定。
- **不纳入**：M1（另一任务）、Q70（运行中）、ds 设备结果（batch/flatten 设备结果另行 R128，本批不声称任何新设备 PASS/FAIL）。

## cherry-pick（按序，无冲突）
| 源提交 | worktree 提交 | 内容 |
|---|---|---|
| `49472da`（`qwen/p2-gemm-flatten-batch-dev-prep`） | `1765a73` | Q66：`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-prep.md`（44 行）双单窗预审。 |
| `884505b`（`qwen/r113-docs-twin-table-audit`） | `5ea961c` | Q67：`notes/xmnpu-r113-docs-twin-table-audit.md`（33 行）R113 twin-table 审计（只读）。 |
| `1cc4385`（`qwen/r113-docs-cleanup`） | `2b7a54c` | Q68：应用 release-notes §7 最小清理（`docs/xmnpu-v1.0-release-notes-draft.md` + `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md`，镜像逐字节一致）+ `notes/xmnpu-r113-docs-cleanup-applied.md`（16 行）；不改验收判定/历史事实。 |
| `fc4c8dd`（`beam/p2-m8n-production-plan`） | `cee067a` | M8N 生产化设计方案：`notes/xmnpu-p2-m8n-production-plan.md`（76 行）；推荐固定几何 opt-in M=8,K=8,N=512；Route A 仍默认；仅设计/待 lead 用户决策，不实施、不宣称 M2/v1.0。 |
| `e7e0cb9`（`ds/p2-gemm-flatten-batch-verify`） | `b47161f` | ds 工具：`tools/xmnpu_dev_verify_gemm_flatten_batch.py`、`tools/test_xmnpu_dev_verify_gemm_flatten_batch.py`、`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify.md`。 |
| `c59f13a`（`qwen/p2-gemm-flatten-batch-safety-audit`） | `fc95534` | Q69：`notes/xmnpu-p2-gemm-route-a-flatten-batch-safety-audit.md`（49 行）flatten/batch 真机验证工具单窗前安全审计（主机侧只读离线，未触设备）。 |

## 事实/边界（必须保持）
- Q67/Q68 仅文档/草稿清理（R113 twin-table 审计与 release-notes §7 最小清理），未改验收判定/历史事实；根与 SDK release notes 经 `cmp` 逐字节一致。
- M8N 方案（beam）仅为设计建议，未实现、未验证；Route A 仍默认；Gate M2 未达成；不得宣称生产化完成。
- ds flatten/batch 工具（`xmnpu_dev_verify_gemm_flatten_batch.py`）仅主机自测/host-offline precheck 通过；**设备窗结果不写入本批**（另行 R128）；不得声称任何新设备 PASS/FAIL。Q69 为主机侧只读安全审计记录，不等于设备执行授权。
- f00/f10、C box>1、B 窗口仍阻塞（历史事实不变）。
- 不写 Gate M2/验收达成；不改旧历史事实。

## 验证（主机/离线，实跑）
- `tools/test_xmnpu_dev_verify_gemm_flatten_batch.py`：36/36 OK（10.896s）。
- `tools/test_xmnpu_gemm_oc_bundle.py`：23/23 PASS。
- `tools/test_xmnpu_guard.py`：214/214 OK（5.863s，修复 worktree 缺 gitignored artifacts 后复跑）。
- `artifacts/xmnpu/qa/run_local_tests.py`：PASS（FAILS: []；total 38.1s）。
- ds 工具 host/offline precheck（不触设备，不传 `--run-device`）：`--shape batch` PASS（conv_width_pad=1、W=16/OC=128>64、interpret max_abs=0.0013804435729980469）；`--shape flatten` PASS（conv_width_pad=1、W=19/OC=128>64、interpret max_abs=0.000881195068359375）；均未创建未跟踪产物（out-dir 指向 /tmp）。
- `git diff --check`：通过（最终提交前复核）。
- 根/SDK `docs/xmnpu-v1.0-release-notes-draft.md`：`cmp` 一致。
- worktree 缺 gitignored 夹具（`tools/mlvenv`、`artifacts/xmnpu`、`artifacts/mac-analysis`、`artifacts/web/fsr4`、`tools/npu/out/xmnpu_kgraph_run`、`tools/fsr4/tests/*.npz`）时使用临时只读 symlink 指向 main；测试后已清理，worktree `git status --short` 干净（无遗留 symlink）。

## 文档/SDK 同步
- 根+SDK README：新增 R127 小节（最小 hunk，保留 SDK README 历史；未用根 README 覆盖 SDK README）。
- `sdk/xmnpu/CHANGELOG.md`：新增 R127 条目。
- `docs/final-report.md` + `sdk/xmnpu/docs/final-report.md`：新增 R127 事实补注。
- `docs/xmnpu-v1.0-release-notes-draft.md` + `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md`：新增 R127 事实更新（保持 cmp 一致）。
- `notes/xmnpu-toolchain-status.md` + `sdk/xmnpu/notes/xmnpu-toolchain-status.md`：新增 §181。
- 新笔记/工具镜像至 `sdk/xmnpu/`：Q66/Q67/Q68/M8N/ds-dev-verify/Q69 6 篇笔记 + `tools/xmnpu_dev_verify_gemm_flatten_batch.py` + `tools/test_xmnpu_dev_verify_gemm_flatten_batch.py`。
- 本记录镜像：`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261229-r127.md`。

## 计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）
```json
{
  "counts": {
    "notes_md": {
      "source": "os.scandir(notes/) 顶层，仅 *.md 文件",
      "value": 506
    },
    "notes_top_level_files": {
      "source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）",
      "value": 509
    },
    "sdk_xmnpu": {
      "disk": {
        "count": 1010,
        "file_bytes": 24456213,
        "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）",
        "status": "ok"
      },
      "du": {
        "du_bytes": 24507357,
        "source": "du -sb .../sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）",
        "status": "ok"
      },
      "tracked": {
        "count": 997,
        "file_bytes": 24341147,
        "source": "git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和",
        "status": "ok"
      }
    },
    "tools_top_level_py": {
      "source": "os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）",
      "value": 356
    }
  },
  "schema_version": 1
}
```

（计数采集时 worktree HEAD=`fc95534`，即 6 个 cherry-pick 后、SDK 镜像与 R127 文档/同步记录写入后、最终提交前；本轮新增 sdk 同步记录/§181/README/changelog/final-report/release-notes 更新及 SDK 镜像文件尚未计入 tracked，提交后 tracked 将增加。）
