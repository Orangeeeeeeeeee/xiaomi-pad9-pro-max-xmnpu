# xmnpu R133 P3 SDK/文档同步记录（2026-12-29）

- 分支：`ice/batch-r133`（worktree `.worktrees/ice_batch_r133`）
- 基线：main `480846c`（R132：Q88/Q89+P0-B/W4b-lite 文档/SDK/计数同步，Q90 暂缓注记，host-only；QA 30/30）
- R133：本批 cherry-pick 集成（Q90 独立复核 + beam Q90 重排设计/实现规格 + Q91/Q92 台账修正）+ docs/notes/SDK 镜像同步，hash 见本文 git 段（ff 后 main hash 亦见回报）
- 设备：**未触设备/未 push**；仅主机/离线

## 纳入（cherry-pick，按序；无冲突）
- `2be7ad2`（qwen/p2-tma-vendor-decode-review）→ `ad7fb28`：新增 `notes/xmnpu-p2-tma-vendor-decode-review.md`（29 行，Q90 独立复核；把“窗口低32=基址”降为[待证/推断]，P0-B 风险重述，f10 bits3:1 推断，不支持当前 P0-B 单窗）。
- `e6723d7`（beam/p2-ab2b-q90-replan）→ `69b2d25`：新增 `notes/xmnpu-p2-ab2b-p0-design-pack.md`（+104 行；Q90 后重排：P0-B/原 P0-D 暂缓，P0-A V1→V3→V2，P0-D-safe B box8 窗 `[0x8000,0xC000)`）。
- `43c3cb8`（beam/p2-ab2b-q90-replan）→ `48864b5`：同一设计包 +17 行（实现级规格，总 121 行）。
- `ef51f29`（qwen/p2-ab2b-ledger-update）→ `be5ebc2`：修改 `notes/xmnpu-ab2b-probe-ledger.md`（Q91：校正 4 处 size/5 处过期记录、新增 M8N/W2 SHA、§8 核对补记；+67/-10）。
- `8c57dc2`（qwen/p2-ab2b-ledger-review）→ `e4a79e9`：新增 `notes/xmnpu-p2-ab2b-ledger-update-review.md`（32 行，Q92 独立复核：PASS 但 2 P1）。
- `fd2910e`（qwen/p2-ab2b-ledger-review）→ `b217d6f`：修改 `notes/xmnpu-ab2b-probe-ledger.md`（Q92 P1 修正落地 +7/-6：Probe-A 证据路径、§8.5 顺序改 Q90 重排、可选项；须在 ef51f29 之后应用；e6723d7 的 +104 行为 git 实测，保留不改为 +34）。

## 未纳入（明确）
- **不纳入** ds 的 P0-A/P0-D-safe 实现（仍在另一工作树进行，另批 R134）。
- **不纳入** Q93 设计独立复核（进行中）。
- 不纳入任何设备运行结果/新设备 PASS/FAIL 结论/设备窗批准；不触设备。

## Q90/Q91/Q92 事实注记（关键；不改历史评审原文）
- Q90（本批纳入，`2be7ad2`）将 Q89 “窗口字低32=基址”由[强推断]降为**[待证/推断]**，并指出：若低32=基址且窗 size 固定（C box1 `[0x4000,0x4800)` size=0x800），则 P0-B 的 C box2 `0x1000>0x800` 存在溢出风险；原 W4b-lite 的 B 窗 `[0x8000,0x9000)` 亦需在同一语义下重审。f10 bits3:1=setup mode 仍为[推断]；Q90 不支持当前 P0-B 单窗。
- beam 重排设计包（`e6723d7`+`43c3cb8`，总 121 行）给出：P0-B/原 P0-D 设备窗暂缓；顺序 P0-A V1→V3→V2 → P0-D-safe（B box8 窗 `[0x8000,0xC000)`，plan SHA 必新）→ 窗语义确定后再评 P0-B/P0-C；仅设计/实现级规格，未实施、未触设备。
- Q91/Q92 仅更新/复核 AB2b 台账事实（size/路径/SHA/顺序措辞）；Q92 2 个 P1 已由 `fd2910e` 落地修正。
- **边界**：P0-B/W4b-lite 设备窗暂缓、未经批准不得 `--run`；窗口语义未定前不做 P0-B/P0-C/原 W4b-lite。下一步为 P0-A V1/V3/V2 + P0-D-safe（B box8）离线实现（不在本批 R133）。不宣称 M2/v1.0 达成。D1–D9 待决。

## 验证（worktree 缺 gitignored 夹具：用指向主仓的临时只读 symlink；结束后仅删 symlink，git status 干净）
- 临时只读 symlink（仅 QA 期间）：`artifacts`、`tools/mlvenv`、`fsr4`、`tests`、`tools/fsr4/tests`、`tools/npu/out` -> 主仓同名路径；QA 完成后全部删除，`git status --short` 恢复为文档变更。
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py`：**30/30 PASS**，FAILS=[]，total 40.5s（中途因缺 `tools/fsr4/tests` 与 `tools/npu/out` 夹具先后补临时只读 symlink 后复跑全绿）。
- `git diff --check`：通过（无输出）。
- 根/SDK 同名文档 `cmp`：`docs/final-report.md` SAME、`docs/xmnpu-v1.0-release-notes-draft.md` SAME、`notes/xmnpu-toolchain-status.md` SAME、`notes/xmnpu-v1-acceptance.md` SAME、`notes/xmnpu-ab2b-probe-ledger.md` SAME；`README.md` 为 root/sdk 不同形态（历史即不同，本批各自更新 R133 事实）；`CHANGELOG.md` 仅 `sdk/xmnpu/CHANGELOG.md` 存在（与 R132 一致）。
- `git diff --name-only 480846c..HEAD`：仅 4 篇 cherry-pick 笔记/台账 + docs/notes/sdk docs/sdk notes/R133 同步记录（见下）；**无代码/guard/AGENTS/roadmap/.gitignore/验收判定改动**。

## 文档/SDK 同步（本批）
- 根/SDK 镜像同步：`README.md`（root+sdk 各自补 R133 节）、`sdk/xmnpu/CHANGELOG.md`（新增 R133 条目）、`docs/final-report.md`+SDK、`docs/xmnpu-v1.0-release-notes-draft.md`+SDK（补 R133 事实补注）、`notes/xmnpu-toolchain-status.md`+SDK（新增 §187 R133）、`notes/xmnpu-v1-acceptance.md`+SDK（仅事实补注，不改 PASS/PARTIAL 判定/门禁/阈值/ULP 口径）。
- 4 篇笔记镜像到 `sdk/xmnpu/notes/`（与 root 同名一致）：`xmnpu-p2-tma-vendor-decode-review.md`（Q90）、`xmnpu-p2-ab2b-p0-design-pack.md`（beam 121 行）、`xmnpu-ab2b-probe-ledger.md`（Q91/Q92 修正后）、`xmnpu-p2-ab2b-ledger-update-review.md`（Q92）。
- 新增本记录 `notes/xmnpu-p3-sdk-sync-20261229-r133.md`（根+SDK 镜像）。
- 未改：`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`、`.gitignore`、验收判定/阈值/默认行为/guard/合同/waiver/代码；未触设备/未 push。

## tools/xmnpu_doc_counts.py --json（worktree `/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r133` 实测，2026-12-29）
```json
{
  "counts": {
    "notes_md": {
      "source": "os.scandir(notes/) 顶层，仅 *.md 文件",
      "value": 542
    },
    "notes_top_level_files": {
      "source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）",
      "value": 545
    },
    "sdk_xmnpu": {
      "disk": {
        "count": 1052,
        "file_bytes": 25187238,
        "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）",
        "status": "ok"
      },
      "du": {
        "du_bytes": 25241874,
        "source": "du -sb /vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r133/sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）",
        "status": "ok"
      },
      "tracked": {
        "count": 1049,
        "file_bytes": 25162298,
        "source": "git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和",
        "status": "ok"
      }
    },
    "tools_top_level_py": {
      "source": "os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）",
      "value": 363
    }
  },
  "extra_dirs": {},
  "root": "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r133",
  "schema_version": 1
}
```

## 边界/残留
- **Q90 已纳入（本批）**；P0-B/W4b-lite 设备窗暂缓（未批准），不得宣称 PASS/设备验证；离线 plan/工件不作生产/验收。
- **不纳入** ds P0-A/P0-D-safe 实现（另一工作树，R134）与 Q93 设计独立复核（进行中）。
- 未触设备/未 push/未改验收判定/阈值/guard 语义/CLI/默认行为/代码/AGENTS/roadmap/.gitignore。
- D1–D9 待用户/lead 决策；Q73 runner 入库/`.gitignore` 放行未实施。
- 验收 1/2 PASS，3/4 PARTIAL，M2 未达成；不宣称发布就绪/已归档。
- main 仍为 `480846c`（本提交后可 `git merge --ff-only ice/batch-r133`）。
