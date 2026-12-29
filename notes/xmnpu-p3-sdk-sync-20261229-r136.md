# xmnpu P3/SDK 同步记录（R136，2026-12-29）

## 基线
- main：`d939d0d`（R135）
- 集成分支：`beam/batch-r136`（worktree `.worktrees/beam_batch_r136`）
- 本批：仅本地集成，不 push / 不触设备 / 不改验收判定/阈值/AGENTS/roadmap/.gitignore

## Cherry-pick 映射（按序，无冲突）
1. `fda382c`（qwen/p2-tma-cbox-gt1-repo-scan）：新增 `notes/xmnpu-p2-tma-cbox-gt1-repo-scan.md`（Q98 全仓/可读工作区盲区扫描，60 行）
2. `ab1f6e6`（qwen/p2-ab2b-bell-apk-scan）：新增 `notes/xmnpu-p2-ab2b-bell-apk-npu-scan.md`（Q99 .bell/APK/截断 mida 主机只读静态扫描，47 行）
3. `67f1a61`（qwen/p2-ab2b-bell-apk-review，lead 通知后追加）：新增 `notes/xmnpu-p2-ab2b-bell-apk-review.md`（Q100 有界独立复核，40 行）

## 集成内容与事实
- **Q98**：扫描 262,477 文本文件（22,919 含 TMA 标记、5,549,696 node 行）+ 厂商库/ELF：3-desc C box>1 非探针 0 例（仅 P0-B 探针 2 例）；3-desc C_SETUP f10 bits3:1≠3 变体 0 例（厂商库 libxnnl f10 仅 `0x1006`×3/`0x100c`×67/`0x1a00e`×12）。
- **Q99**：18 .bell OMDL、2 APK、8 截断 mida、3 完整 mida、>20MB 代表样本有界扫描；精确描述符计数全 0，零命中。
- **Q100**（引脚 `67f1a61`）：抽样 2 主 .bell + 2 APK + 8 截断 mida，8B LE 全 0，支持 Q99 零命中；offset 仅近似值差异（0x5c18/0x5da8 vs ~0x5c14；0xb0700 vs 0xb0800）；P0-B/P0-C 维持暂缓无反证。
- **不能据此称"不存在"**（设备端样本、部分大文件、缺失 `.tmp_device_queue/run/work/efficientnet_lite4/plan.xkg` 仍为盲区）；**主机静态侧已穷尽，无更多可挖**。
- **P0-B C box2 维持暂缓**；P0-C 维持原状态；V3 暂不批准；V2 deferred/禁排窗；W4b-lite 不运行；P0-D-safe PASS 完成（ts `20261229_120000`）；P0-A V1 FAIL（fail-closed FROZEN，ts `20261229_120500`）。
- **不宣称 M2/验收变化/发布就绪**；不改 AGENTS/roadmap/.gitignore/阈值/验收判定；不触设备/不 push。

## 验证（host-only；worktree 缺 gitignored 夹具用临时只读 symlink 指向 main，跑后清理）
- `artifacts/xmnpu/qa/run_local_tests.py`：30/30 PASS（real 39.0s，FAILS: []）
- `tools/test_xmnpu_guard.py`：214/214 PASS（57.846s，failures=0 errors=0 skipped=0）
- `git diff --check`：通过
- `tools/xmnpu_doc_counts.py --json`：notes_md=558；sdk_xmnpu tracked count=1066, file_bytes=25,309,395；tools_top_level_py=369

## 文档/SDK
- 镜像到 `sdk/xmnpu/notes/`：Q98/Q99/Q100 三篇笔记 + `xmnpu-ab2b-probe-ledger.md`（§10 + §10.5）+ `xmnpu-toolchain-status.md`（§R136）+ `xmnpu-v1-acceptance.md`（R136 事实补注）。
- 根+SDK 同步：README/CHANGELOG、docs/final-report、docs/xmnpu-v1.0-release-notes-draft（R136 事实补注）、notes/xmnpu-toolchain-status.md（§R136）、notes/xmnpu-v1-acceptance.md（事实补注）、本同步记录（根+SDK）。
- 未改：AGENTS.md / roadmap / .gitignore / 验收判定 / 阈值 / 默认行为；未触设备；未 push。

## 台账
- `notes/xmnpu-ab2b-probe-ledger.md` §10（Q98/Q99 核对补记）+ §10.5（Q100 复核补记）；Q98 commit `fda382c`、Q99 commit `ab1f6e6`、Q100 commit `67f1a61`；主机静态侧已穷尽，无更多可挖。
