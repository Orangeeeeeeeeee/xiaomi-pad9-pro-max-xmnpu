# R115（2026-12-28）docs/notes-only 发布事实同步批次（Q29/Q30/Q32/Q33 + ds mnist/googlenet perf notes）+ SDK/计数同步（主机/离线）

- 基线：`3ad1cb4`（R114 后 main / `ice/batch-r115`）。
- 源提交（cherry-pick / 已在 main 则跳过；内容不改）：
  - `9772c3f`（Q29 发布就绪清单，基线 6b243c9）→ **已在 main（`9ad333f`，R112）**，跳过。
  - `f07d602`（Q30 发布说明草案刷新）→ **已在 main（`aa14473`，R113）**，跳过。
  - `d6b1901`（Q32 perf host-prep + protocol refresh，分支 `qwen/v1-perf-ab-host-prep`）→ `c894026`。**Q31 `9b95e5e` 被 Q32 取代**（Q32 已包含 Q31 host-prep 主体并刷新到 Q25/3ad1cb4 口径），本批**不单独 cherry-pick Q31**。
  - `25faa5b`（ds mnist perf A/B 协议验证，分支 `ds/v1-perf-ab-mnist`）→ `2e3c008`。
  - `87b7144`（ds googlenet perf A/B off/on 单窗，分支 `ds/v1-perf-ab-mnist`）→ `dd3f932`。
  - `a131d72`（Q33 发布包 dry-run 审计，分支 `qwen/v1-release-bundle-dry-run`）→ `8a10425`。

## 集成内容（事实）
- 纳入 Q32：新增 `notes/xmnpu-v1-perf-ab-host-prep.md`（host-side perf A/B 主机准备清单；真机执行未跑），追加 `notes/xmnpu-v1-perf-ab-protocol.md` 受控频率/环境记录位 + host-prep 引用。
- 纳入 ds mnist：新增 `notes/xmnpu-v1-perf-ab-mnist.md`（R1c runner、同 bundle/sha256 `68b069c5...`、base vs base 单窗协议验证；8 runs 全 exit 0，outputs 全部 `MISMATCH 0` 且 max_abs=0；timed n=3 中位 total 1172.0ms vs 1171.7ms；**仅协议验证、非验收 3 结论**；证据在 ignored `artifacts/` 未提交）。
- 纳入 ds googlenet：新增 `notes/xmnpu-v1-perf-ab-googlenet.md`（f16 tileir off/on 单窗；同 bundle/sha256 `c59a3a8c...`；8 runs 全 exit 0，输出 sha `5a5ddc84...` 相同；timed n=3 中位 total off 4658.4ms vs on 4705.6ms，+1.01%，范围重叠、未控频；**不构成退化/提升或验收 3 PASS**；证据在 ignored `artifacts/` 未提交）。
- 纳入 Q33：新增 `notes/xmnpu-v1-release-bundle-dry-run.md`（dry-run 审计；P0 none；P1 SDK 镜像滞后 6+3、golden 无脚本、缺失笔记含发布草案引用的 rerun note；P2 payload-dumper-go 无关文件/SDK README title stale）。
- 发布草案/清单事实同步（不改未授权发布决定）：`docs/xmnpu-v1.0-release-notes-draft.md` 刷新为 R115 事实同步（基线/已合入项/Q32+Q31 取代说明/mnist+googlenet 协议验证状态/Q33 结论；明确不宣称验收 3 完成、不宣称验收通过/发布就绪；用户待决项保留）。`notes/xmnpu-v1-release-readiness-checklist.md` 追加 R115 同步注记（保留原 6b243c9 审计主体）。
- Q33 P1 修复（本批落地）：SDK 镜像补齐 6 个 diff（`sdk/xmnpu/tools/xmnpu_compile.py`、`xmnpu_lowering.py`、`test_xmnpu_fsr402_scale.py`、`test_xmnpu_int8_qadd.py`、`test_xmnpu_onnx_argmaxmin.py`、`test_xmnpu_onnx_gather_k64.py` 对齐 b67f330/a2355e1 语义）与 3 篇缺失笔记（`xmnpu-p2-reduce-anyd-optin.md`、`xmnpu-p2-tma-loop-decision.md`、`xmnpu-p4-device-rerun-20261228.md`）；同时补齐 R115 新笔记与 `docs/xmnpu-v1.0-release-notes-draft.md` 镜像。
- P2 待决未处理（仅记录）：`sdk/xmnpu/tools/README.md` 与 `sdk/xmnpu/tools/CHANGELOG.md` 为 payload-dumper-go 无关文件（本批不删除）；`sdk/xmnpu/README.md` 顶部历史标题/无 quickstart 仍待后续决策。

## 测试 / QA（主机，离线）
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS, total 34.75s, FAILS: []**。worktree 缺少 ignored 夹具（`artifacts/`、`tools/fsr4/tests`、`tools/npu/out`、`models/prepared`、`models/golden/*.npz`），使用指向主仓的只读临时 symlink 执行，**跑后已清理**。
- `python3 tools/test_xmnpu_doc_counts.py`：**18/18 PASS**。
- `python3 tools/xmnpu_doc_counts.py --json`：执行通过（见下方计数）。
- `git diff --check`：通过（无输出）。

## doc_counts（`tools/xmnpu_doc_counts.py --json`，commit 前实测，worktree）
- `tools_top_level_py=334`
- `notes_md=444`
- `notes_top_level_files=447`
- `sdk_xmnpu.tracked count=916 file_bytes=22742212`（commit 前 tracked 基线；本批新增 sdk 文件 commit 后将增加）
- `sdk_xmnpu.disk count=924 file_bytes=22856211`
- `sdk_xmnpu.du du_bytes=22902359`（含目录 inode/未跟踪项；disk/du 非 tracked 口径）
- commit/ff 后以 main 实测为准。

## SDK / 文档同步（根↔`sdk/xmnpu/`）
- 同步/新增：`notes/xmnpu-v1-release-readiness-checklist.md`、`notes/xmnpu-v1-perf-ab-protocol.md`、`notes/xmnpu-v1-perf-ab-host-prep.md`、`notes/xmnpu-v1-perf-ab-mnist.md`、`notes/xmnpu-v1-perf-ab-googlenet.md`、`notes/xmnpu-v1-release-bundle-dry-run.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p2-reduce-anyd-optin.md`、`notes/xmnpu-p2-tma-loop-decision.md`、`notes/xmnpu-p4-device-rerun-20261228.md`、`notes/xmnpu-p3-sdk-sync-20261228-r115.md`（本记录）、`docs/xmnpu-v1.0-release-notes-draft.md`（新增 sdk docs 镜像）、6 个工具/测试镜像（见上）。
- 更新镜像：`README.md`（根）、`sdk/xmnpu/README.md`（保留历史头部，仅追加 R115 段）、`sdk/xmnpu/CHANGELOG.md`、`notes/xmnpu-toolchain-status.md` §169。
- 未同步/未删除（记录）：`sdk/xmnpu/tools/README.md`、`sdk/xmnpu/tools/CHANGELOG.md`（payload-dumper-go 无关文件，待决）；`artifacts/`/`.tmp`/临时 symlink（均未入库/已清理）。

## 限制 / 未做项
- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不 rebase 源分支；未动其他 `.worktrees/` 或主仓工作区。
- **不得写 device proven**（mnist/googlenet 为源 note 既有单窗协议验证记录，本轮未复测；未做受控 A/B）。不得把验收 3/4 PARTIAL 改为 PASS；不得宣称 M2/M3/验收通过/发布就绪。
- 未修改 `AGENTS.md`；未删除 `sdk/xmnpu/tools/README.md`、`sdk/xmnpu/tools/CHANGELOG.md`。
- 性能结论仍待严格受控 A/B（tileir off vs on，同环境/同 build/同负载/同电源-频率档、足够重复）；mnist/googlenet 单窗结果不作为验收 3 证据。
