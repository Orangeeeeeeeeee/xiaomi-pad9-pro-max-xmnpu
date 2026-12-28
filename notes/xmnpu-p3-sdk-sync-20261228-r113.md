# R113（2026-12-28）P4 dev-verify GEMM→stock 1×1 conv + Q30 发布说明草案事实更新 批次集成与 SDK/文档同步（主机/离线）

- 基线：`3305dde`（R112 后 main / `ice/batch-r113`）。
- 源提交（按序 cherry-pick，内容不改，无冲突）：
  - `f07d602`（Q30 发布说明草案事实更新，分支 `qwen/v1-release-notes-update`；仅 `docs/xmnpu-v1.0-release-notes-draft.md` +72/-43）→ `aa14473`
  - `57c4170`（P4 GEMM→stock 1×1 conv 主机+单窗真机验证工具与记录，分支 `ds/p4-dev-verify-gemm-conv`；新增 `tools/xmnpu_dev_verify_gemm_conv.py`、`tools/test_xmnpu_dev_verify_gemm_conv.py`、`notes/xmnpu-dev-verify-gemm-conv.md`）→ `600f71f`

## 集成内容（事实）
- 纳入 Q30 发布说明草案事实更新（仅随源提交带入 `docs/xmnpu-v1.0-release-notes-draft.md`，本轮不做额外改写；后续 Q32 刷新）。
- 纳入 P4 dev-verify 工具/证据：`tools/xmnpu_dev_verify_gemm_conv.py`（GEMM→stock 1×1 conv 单窗主机/真机验证工具）+ `tools/test_xmnpu_dev_verify_gemm_conv.py`（15 项主机测试，fake adb，不触设备）+ `notes/xmnpu-dev-verify-gemm-conv.md`。
- 证据性质（保持源 note 口径，不升级）：**仅单窗本地证据**（M=4,K=64,N=32 f16、1 节点 stock conv、1 次真机执行）；f16-operand 参考 127/128 逐位、max 1 ULP；对 f32-logical 参考 16/128 >2 ULP；§5 atol/rtol gate 通过（atol=rtol=2e-2，sanity gate，非 ULP-bound）。**不代表全模型/其他形状/convgen 分块/性能**；证据在 worktree 的 ignored `artifacts/xmnpu/dev_verify_gemm_conv/`（不入库），源提交 `57c4170`。

## 测试 / QA（主机，TMPDIR=$PWD/.tmp on /vol1，mlvenv）
- `tools/test_xmnpu_dev_verify_gemm_conv.py`：**15/15 PASS**（4.238s，OK）。
- `artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS, total 92.79s, FAILS: []**。worktree 缺少 `artifacts/`、`tools/fsr4/tests`、`tools/npu/out` 夹具，按 R112 方式使用只读临时 symlink 指向主仓同名路径（`artifacts`、`tools/fsr4/tests`、`tools/npu/out`），并用临时补丁副本 `.tmp/run_qa.py`（WS=worktree、PY=主仓 mlvenv、logs=.tmp/qa/logs，测试清单与原 runner 一致）执行；**跑后清理全部 symlink 与 `.tmp/`**，工作区干净。
- `git diff --check`：通过（无输出）。

## doc_counts（`tools/xmnpu_doc_counts.py --json`，mlvenv，TMPDIR on /vol1）
- cherry-pick 后 / 同步前（实测）：`tools_top_level_py=334`，`notes_md=437`，`notes_top_level_files=440`；`sdk_xmnpu.tracked count=910 file_bytes=22565386`，`sdk_xmnpu.disk count=910 file_bytes=22565386`，`sdk_xmnpu.du du_bytes=22610674`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径）。
- 文档/SDK 同步后 / commit 前（实测，`git diff --check` 通过）：`tools_top_level_py=334`，`notes_md=438`，`notes_top_level_files=441`；`sdk_xmnpu.tracked count=910 file_bytes=22576748`（commit 前 tracked 基线；本批新增 sdk 文件 commit 后将增加）、`sdk_xmnpu.disk count=914 file_bytes=22692239`、`sdk_xmnpu.du du_bytes=22737779`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径）。
- commit/ff 后以 main 实测为准。

## SDK 同步（根↔`sdk/xmnpu/`，字节一致/最小增量）
- 新增镜像：`tools/xmnpu_dev_verify_gemm_conv.py`、`tools/test_xmnpu_dev_verify_gemm_conv.py`、`notes/xmnpu-dev-verify-gemm-conv.md`、`notes/xmnpu-p3-sdk-sync-20261228-r113.md`。
- 更新镜像：`README.md`（根）、`sdk/xmnpu/README.md`（保留历史头部，仅追加 R113 段）、`sdk/xmnpu/CHANGELOG.md`、`notes/xmnpu-toolchain-status.md` §167、`notes/xmnpu-v1-acceptance.md` 顶部 R113 事实注（不改验收判定/阈值/waiver）。
- 未同步：ignored `artifacts/xmnpu/dev_verify_gemm_conv/` 证据目录（不入库）、`.tmp/`。

## 限制 / 未做项
- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不 rebase 源分支；未动其他 `.worktrees/` 或主仓工作区。
- **不得写 device proven**（dev-verify 真机 PASS 为源提交/源 note 既有单窗记录，本轮未复测）；不得把验收 3/4 PARTIAL 改为 PASS；不得宣称 M2/M3 达成；不改验收判定/门禁/阈值/AGENTS ULP 口径。
- `docs/xmnpu-v1.0-release-notes-draft.md` 仅随 Q30 带入，无额外改写（待 Q32 刷新）；Q29 清单/发布结论不变。
