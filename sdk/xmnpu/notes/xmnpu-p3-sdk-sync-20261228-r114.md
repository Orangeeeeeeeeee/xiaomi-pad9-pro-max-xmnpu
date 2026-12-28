# R114（2026-12-28）Q25 e2e runner flags（--runner-*）批次集成与 SDK/文档同步（主机/离线）

- 基线：`fd551b8`（R113 后 main / `ice/batch-r114`）。
- 源提交（cherry-pick，内容不改，无冲突）：
  - `80297ee`（Q25 e2e 安全 runner 参数透传，分支 `qwen/v1-e2e-runner-flags`，基底 `532a825`；`tools/xmnpu_e2e_model.py` +133/-4、`tools/test_xmnpu_e2e_model.py` +194（5 项新测）、`notes/xmnpu-e2e-runner-flags.md` +93）→ `51ac5db`

## 集成内容（事实）
- 纳入 Q25 e2e runner flags：`tools/xmnpu_e2e_model.py` 新增 `_runner_extra_args(...)` 与 6 个安全 runner 参数（固定顺序）`--runner-timing/--runner-iters N/--runner-reuse N/--runner-frames N/--runner-reuse-stream/--runner-quiet`；参数校验（iters/reuse 正整数>=1、frames 1..1000000、reuse/frames 互斥、reuse-stream 需 reuse/frames、reuse 需 iters=1）失败抛 `E_RUNNER_ARGS`/`ModelE2EError`；`stage_device_artifacts()`/`run_case()` 新增 6 个可选 kwarg（默认 None/False，兼容旧调用），flags 追加在 `--split-nodes` 后并在 `--in-list` 重写中保留；`main()` 在 `run_case` 前校验非法组合（`ap.error` exit 2）。默认 `runner_args`/默认参数路径保持不变（`_runner_extra_args()==[]`，`run_case/stage_device_artifacts` 默认 runner_timing=False、runner_iters/reuse/frames=None、runner_reuse_stream/quiet=False）。未放开风险 flag（`--reuse-subgraph*`/`--reuse-fd-budget`/`--reuse-progress` 等）。
- 证据性质：**主机/离线集成与回归**；未触设备/adb/su/NPU/重启，**不得写 device proven**（runner flags 的真机透传行为未在本轮复测，仅按源码/测试/`--help`/默认值检查核验）。

## 测试 / QA（主机，TMPDIR=$PWD/.tmp on /vol1，mlvenv）
- `tools/test_xmnpu_e2e_model.py`：**34/34 PASS**（含 Q25 新增 5 项：`test_runner_flag_defaults_unchanged`、`test_runner_flags_reach_device_command`、`test_runner_flags_survive_in_list_rewrite`、`test_runner_flag_validation_rejects_bad_combos`、`test_run_case_runner_flags_device_passthrough`）。
- `artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS, total 88.55s, FAILS: []**。worktree 缺少 `artifacts/`、`tools/fsr4/tests`、`tools/npu/out`、`models/prepared` 及 `models/golden/*.npz` 夹具，按 R113 方式使用只读临时 symlink 指向主仓同名路径（`artifacts`、`tools/fsr4/tests`、`tools/npu/out`、`models/prepared`，并将 27 个 `models/golden/*.npz` 链到主仓），并用临时补丁副本 `.tmp/run_qa.py`（WS=worktree、PY=主仓 mlvenv、logs=.tmp/qa/logs，测试清单与原 runner 一致）执行；**跑后清理全部 symlink 与 `.tmp/`**，工作区干净。
- `--help` 核验（`tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --help`）：显示 `--runner-timing`、`--runner-iters N`、`--runner-reuse N`、`--runner-frames N`、`--runner-reuse-stream`、`--runner-quiet` 及约束说明；默认参数/默认 runner_args 与 Q25 note 一致（未改默认路径）。
- `git diff --check`：通过（无输出）。

## doc_counts（`tools/xmnpu_doc_counts.py --json`，mlvenv，TMPDIR on /vol1）
- cherry-pick 后 / SDK 文件同步后、文档同步前（实测）：`tools_top_level_py=334`，`notes_md=439`，`notes_top_level_files=442`；`sdk_xmnpu.tracked count=914 file_bytes=22709963`，`sdk_xmnpu.disk count=915 file_bytes=22716277`，`sdk_xmnpu.du du_bytes=22761867`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径）。
- 文档/SDK 同步后 / commit 前（实测，`git diff --check` 通过）：`tools_top_level_py=334`，`notes_md=440`，`notes_top_level_files=443`；`sdk_xmnpu.tracked count=914 file_bytes=22717702`（commit 前 tracked 基线；本批新增 sdk 文件 commit 后将增加），`sdk_xmnpu.disk count=916 file_bytes=22728928`，`sdk_xmnpu.du du_bytes=22774586`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径）。
- commit/ff 后以 main 实测为准。

## SDK 同步（根↔`sdk/xmnpu/`，字节一致/最小增量）
- 同步（已与根一致）：`tools/xmnpu_e2e_model.py`、`tools/test_xmnpu_e2e_model.py`、`notes/xmnpu-e2e-runner-flags.md`。
- 更新镜像：`README.md`（根）、`sdk/xmnpu/README.md`（保留历史头部，仅追加 R114 段）、`sdk/xmnpu/CHANGELOG.md`、`notes/xmnpu-toolchain-status.md` §168、`notes/xmnpu-v1-acceptance.md` 顶部 R114 事实注（不改验收判定/阈值/waiver）、`notes/xmnpu-p3-sdk-sync-20261228-r114.md`（本记录）。
- 未同步：`.tmp/`、临时 QA 补丁副本（均已清理，不入库）。

## 冲突处理
- `git cherry-pick 80297ee`：**无冲突**，直接应用为 `51ac5db`（3 files changed, 416 insertions(+), 4 deletions(-)）。

## 限制 / 未做项
- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不 rebase 源分支；未动其他 `.worktrees/` 或主仓工作区。
- **不得写 device proven**（runner flags 真机透传本轮未复测）；不得把验收 3/4 PARTIAL 改为 PASS；不得宣称 M2/M3 达成；不改验收判定/门禁/阈值/AGENTS ULP 口径。
- 未修改 `AGENTS.md`；未修改 `docs/xmnpu-v1.0-release-notes-draft.md`（仍待 Q32 刷新）。
