# xmnpu P3/SDK 同步记录（R135，2026-12-29）

## 基线
- main：`ad18c98`（R134）
- 集成分支：`beam/batch-r135`（worktree `.worktrees/beam_batch_r135`）
- 本批：仅本地集成，不 push / 不触设备 / 不改验收判定/阈值/AGENTS/roadmap/.gitignore

## Cherry-pick 映射（按序，无冲突）
1. `54bfb28` → `d2d5034`（qwen/p2-window-parser-decode）：新增 `notes/xmnpu-p2-window-parser-decode.md`（Q95 窗口语义静态逆向，53 行）
2. `2e83137` → `08cfd8d`（ds/p2-ab2b-p0a-p0d）：新增 `notes/xmnpu-p2-ab2b-p0d-b8-device-result.md`（P0-D-safe 单窗 PASS 结果，34 行）
3. `bf3818d` → `0fbdd4c`（ds/p2-ab2b-p0a-p0d）：P0-A runner 清理 REMOTE_GONE/FROZEN（runner 清理改动；`tools/test_xmnpu_p2_tma_probe_p0a.py` +37、`tools/xmnpu_p2_tma_probe_p0a_run.py` +25/-6）
4. `40d7849` → `81ec1c4`（ds/p2-ab2b-p0a-p0d）：新增 `notes/xmnpu-p2-ab2b-p0a-v1-device-result.md`（P0-A V1 单窗 FAIL 结果，36 行）
5. `670ff62` → `a5262f2`（beam/p2-ab2b-p0a-p0d-review）：更新 `notes/xmnpu-p2-ab2b-p0a-p0d-safety-review.md`（安全评审更新）
6. `2fad531` → `ae06ddb`：新增 `notes/xmnpu-p2-ab2b-p0a-v1-failure-review.md`（V1 FAIL 分析，26 行）
7. `bc9ab5e` → `d9baecb`：新增 `notes/xmnpu-p2-ab2b-f00-f10-decode.md`（f00/f10 深解码，43 行）
8. `b354e49` → `222ff82`：新增 `notes/xmnpu-p2-ab2b-window-hold-reassessment.md`（窗语义暂缓重评，29 行）
9. `10ba5d3` → `293cd53`（qwen/p2-ab2b-ledger-v2）：更新 `notes/xmnpu-ab2b-probe-ledger.md`（Q96 台账）
10. `fb87471` → `6eb6b15`（qwen/p2-ab2b-ledger-review-v2）：新增 `notes/xmnpu-p2-ab2b-ledger-update-review-v2.md`（23 行）
11. `5abe363` → `4428cd9`：Q97 修正（台账 §9 lead 复核标注/Q94 行数/V3 暂不批准/dump 限定）
12. `1514414` → `a68c909`：Q97 修正补文（§1.10/§8.5/页脚 V3 口径统一暂不批准）

## 集成内容与事实
- **P0-D-safe 单窗 PASS**：h1_exact、rows2..7 零、Path C max_abs 0；证据 `artifacts/xmnpu/qa/ab2b_p0d_evidence_20261229_120000/`。
- **P0-A V1 单窗 FAIL**：fail-closed FROZEN、row0 garbage/nan；证据 `artifacts/xmnpu/qa/ab2b_p0a_v1_evidence_20261229_120500/`。
- **V3 暂不批准**；V2 deferred/不可排窗；P0-B C box2 暂缓；W4b-lite 不运行（已被 P0-D-safe 取代）。
- **Q95 窗口语义部分采信**：lo32 基址/size 由 box 推导仍 **[推断]**；f00/f10 未完全解码。
- **Route A 参考不入 AB2b 验收**；D1–D9 待用户；Q93/Q94/beam/Q95 已 lead 复核。
- **不宣称 M2/验收变化/发布就绪**；不改 AGENTS/roadmap/.gitignore/阈值/验收判定；不触设备/不 push。

## 验证（host-only；worktree 缺 gitignored 夹具用临时只读 symlink 指向 main，跑后清理）
- `artifacts/xmnpu/qa/run_local_tests.py`：30/30 PASS（real 42.6s，FAILS: []）
- `tools/test_xmnpu_p2_tma_probe_p0a.py`：34/34 PASS（23.967s）
- `tools/test_xmnpu_p2_tma_probe_p0d_b8.py`：31/31 PASS（11.757s）
- `tools/test_xmnpu_guard.py`：214/214 PASS（57.991s，failures=0 errors=0 skipped=0）
- `git diff --check`：通过

## 文档/SDK
- 镜像到 `sdk/xmnpu/notes/`：window-parser-decode、p0d-b8-device-result、p0a-v1-device-result、p0a-p0d-safety-review、p0a-v1-failure-review、f00-f10-decode、window-hold-reassessment、ab2b-probe-ledger、ledger-update-review-v2（root/SDK cmp 通过）。
- 根+SDK 同步：README/CHANGELOG、docs/final-report、docs/xmnpu-v1.0-release-notes-draft（R135 事实补注）、notes/xmnpu-toolchain-status.md（§189）、notes/xmnpu-v1-acceptance.md（事实补注）、本同步记录（根+SDK）。
- 未改：AGENTS.md / roadmap / .gitignore / 验收判定 / 阈值 / 默认行为；未触设备；未 push。

## 文档计数（`tools/xmnpu_doc_counts.py --json`）
（见下方 JSON）
```json
{
  "counts": {
    "notes_md": {
      "source": "os.scandir(notes/) 顶层，仅 *.md 文件",
      "value": 556
    },
    "notes_top_level_files": {
      "source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）",
      "value": 559
    },
    "sdk_xmnpu": {
      "disk": {
        "count": 1066,
        "file_bytes": 25291861,
        "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）",
        "status": "ok"
      },
      "du": {
        "du_bytes": 25347479,
        "source": "du -sb /vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/beam_batch_r135/sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）",
        "status": "ok"
      },
      "tracked": {
        "count": 1058,
        "file_bytes": 25264016,
        "source": "git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和",
        "status": "ok"
      }
    },
    "tools_top_level_py": {
      "source": "os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）",
      "value": 369
    }
  },
  "extra_dirs": {},
  "root": "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/beam_batch_r135",
  "schema_version": 1
}
```
