# xmnpu P3/SDK 同步记录 — 2026-12-29 Round 123（Q58/Q59 集成 + 文档/SDK/计数同步，host-only）

## 范围
- 基线：main `d09e8f1`（R122）。
- worktree：`.worktrees/ice_batch_r123` / 分支 `ice/batch-r123`。
- 仅本地集成；不 push；未触设备/adb/su/NPU/重启；不改验收判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）。

## cherry-pick（按序，无冲突）
| 源提交 | worktree 提交 | 内容 |
|---|---|---|
| `658aa4e`（`qwen/p2-qlinearmatmul-audit`，基于 f0ad84a） | `69f0b28` | Q58 审计笔记 `notes/xmnpu-p2-qlinearmatmul-int8-audit.md`（64 行） |
| `2f70170`（`qwen/int8-qmm-ascale-guard`，基于 f0ad84a） | `c3f2085` | Q59：`tools/xmnpu_int8_ops.py`（+18，`_build_qmm` per-row/non-scalar `a_scale/a_zp` fail-closed）+ `tools/test_xmnpu_int8_qmm.py`（+88，4 新增共 9/9）+ `notes/xmnpu-int8-qmm-ascale-failclosed.md`（28 行） |

## 事实/边界（必须保持）
- Q58 P1（per-row/per-tensor-vector `a_scale/a_zp` 在 plan 生成阶段被静默按标量近似）已在同批由 Q59 以 fail-closed 方式收口（`E_INT8_OP_UNSUPPORTED`）——**非实现 per-row 编译**。
- 标量 `[]`/`[1]`/`[1,1]`/等价标量继续放行；`b_scale` per-channel 路径、importer 语义路由、数值语义未变。
- 仓内已 prepared 的两条 int8 模型均为标量 a_scale，验收 1 不受影响。
- per-row `a_scale/a_zp` 的编译路径仍未实现；如需支持需后续单独立项。**不得宣称已支持 per-row a_scale。**
- 不得写 device proven / M2 达成 / 生产化完成。

## 验证（主机/离线，实跑）
- `tools/test_xmnpu_int8_qmm.py`：9/9 OK。
- `tools/test_xmnpu_int8_graph_compile.py`：16/16 OK。
- `tools/test_xmnpu_onnx_int8.py`：3/3 PASS。
- `tools/test_xmnpu_int8_qdq.py`：6/6 OK。
- `artifacts/xmnpu/qa/run_local_tests.py`：26/26 PASS（total 35.4s，FAILS: []）。
- `git diff --check`：通过（最终提交前复核）。
- Q59 行为由单测覆盖：`test_scalar_ascale_compiles`、`test_perrow_ascale_failclosed`、`test_perrow_azp_failclosed`、`test_importer_rejects_mismatched_ascale_azp`。未改 Q58/Q59 代码/测试语义，仅集成。
- worktree 缺 gitignored 夹具（models/artifacts/tools/mlvenv 等）时使用临时只读 symlink 指向 main；测试后已清理，worktree `git status --short` 干净、`find . -maxdepth 4 -type l` 为空。

## 文档/SDK 同步
- 根+SDK README：新增 R123 小节（最小 hunk，保留 SDK README 历史）。
- `sdk/xmnpu/CHANGELOG.md`：新增 R123 条目。
- `docs/final-report.md` + `sdk/xmnpu/docs/final-report.md`：新增 R123 事实补注。
- `docs/xmnpu-v1.0-release-notes-draft.md` + `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md`：新增 R123 事实更新。
- `notes/xmnpu-toolchain-status.md` + `sdk/xmnpu/notes/xmnpu-toolchain-status.md`：新增 §177。
- `notes/xmnpu-p2-qlinearmatmul-int8-audit.md`、`notes/xmnpu-int8-qmm-ascale-failclosed.md`：镜像至 `sdk/xmnpu/notes/`。
- `tools/xmnpu_int8_ops.py`、`tools/test_xmnpu_int8_qmm.py`：同步至 `sdk/xmnpu/tools/`（与根一致）。
- 本记录镜像：`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261229-r123.md`。

## 计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）
```json
{"git_head":"c3f2085cb8d9bc7965808c35d8e2c6f974d9fbe8","counts":{"notes_md":489,"notes_top_level_files":492,"tools_top_level_py":350,"sdk_xmnpu":{"tracked":{"count":983,"file_bytes":24152979},"disk":{"count":986,"file_bytes":24165797},"du_bytes":24215637}}}
```
（计数采集时 worktree HEAD=`c3f2085`，即 Q59 cherry-pick 后、R123 文档/SDK 同步暂存前；本轮新增 3 个 sdk/xmnpu/notes 文件当前未跟踪，计入 disk 但未计入 tracked；最终 R123 集成提交纳入后 tracked 将变为 986、file_bytes 相应增加。）
