# xmnpu P3 SDK 同步记录（Round64，GatherElements + GatherND host MVP 集成）

- 日期：2026-12-25
- 分支：`ice/integrate-r64`（基线 `85a6222`，Round63 main）
- 目标：将 `ice/gatherelements-mvp` 与 `ice/gathernd-mvp` 的 host MVP 集成到 main（保留 Round63 ScatterElements），并完成文档/SDK 同步。
- 约束：仅主机/离线；**未触设备/adb/su/NPU；不 push；不改 guard/preflight/阈值/默认行为/ELF/kernel/runtime/设备路径；不恢复 ScatterND lowering；不触 e35488f**。

## 1) 集成提交

cherry-pick（按 hunk 解冲突，保留 Round63 ScatterElements + 两条新 op；registry 按实测 80）：
1. `9c0e05c`（`ice/gatherelements-mvp`）→ `3e04515`：GatherElements host MVP（importer+IR interpret）
2. `4fc9a80`（`ice/gatherelements-mvp`）→ `7485dfd`：GatherElements ReferenceEvaluator 对拍失败不再被吞（仅 ImportError 跳过）
3. `9a17e28`（`ice/gathernd-mvp`）→ `e5a5404`：GatherND host MVP（importer+IR interpret）
4. `a658580`（`ice/gathernd-mvp`）→ `932acfa`：GatherND ReferenceEvaluator 对拍失败不再被吞（仅 ImportError 跳过）

回归中发现并修复（本轮新增提交）：`901b583` `fix: GatherElements interpret 分支补 continue 防止误落入 GatherND`（`tools/xmnpu_ir.py`：GatherElements interpret 输出写回后补 `continue`，避免误落入 GatherND 分支触发不支持路径；由全量前定向回归发现并修复）。

冲突文件（逐 hunk 解冲突）：`tools/xmnpu_onnx_importer.py`、`tools/xmnpu_ir.py`、`tools/xmnpu_lowering.py`、`tools/test_xmnpu_ir.py`。保留 ScatterElements（Round63）+ GatherElements + GatherND；`test_xmnpu_ir.py` registry 计数按实测调和为 80（ScatterND/ScatterElements/GatherElements/GatherND 均在册）。

## 2) 语义/范围（事实）

- GatherElements（host-only MVP）：常量 indices（initializer/const）int64、静态 shape、axis 归一化（含负 axis）、负索引归一化、OOB `E_INDEX_OOB`、shape/rank/axis 约束 fail-closed（结构化诊断）；IR interpret 最小 host 执行；lowering 显式 `E_LOWERING`（host importer/interpret MVP only, no device/runtime lowering）。
- GatherND（host-only MVP）：常量 indices int64、静态 shape、`batch_dims=0`（本 MVP）、负索引归一化、OOB `E_INDEX_OOB`、`index_depth`/rank/shape 约束 fail-closed；IR interpret 最小 host 执行；lowering 显式 `E_LOWERING`（host importer/interpret MVP only, no device/runtime lowering）。
- ReferenceEvaluator 对拍：两条新测试在 ReferenceEvaluator 可导入时必须执行对拍断言；仅 `ImportError` 跳过，断言失败不吞。
- **不包含**：plan lowering / device / 新 ELF / runtime / kernel / guard / preflight / waiver / 阈值 / 默认行为改动；ScatterND lowering 仍暂停。

## 3) 回归证据（主机/离线，全部 RC=0）

环境：`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r64`，日志 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r64/logs/r64_regress.log`。

| 项目 | 结果 |
|---|---:|
| `python -m py_compile`（改动 py） | PASS |
| `tools/test_xmnpu_onnx_gather_elements.py` | 15/15 PASS |
| `tools/test_xmnpu_onnx_gather_nd.py` | 15/15 PASS |
| `tools/test_xmnpu_onnx_scatter_elements.py` | 16/16 PASS |
| `tools/test_xmnpu_onnx_scatter.py` | 12/12 PASS |
| `tools/test_xmnpu_onnx_gather.py` | 12/12 PASS |
| `tools/test_xmnpu_ir.py` | 36/36 PASS |
| `tools/test_xmnpu_lowering.py` | 311/311 PASS |
| `tools/test_xmnpu_passes.py` | 35/35 PASS |
| `tools/test_xmnpu_guard.py` | 209/209 OK |
| `tools/test_xmnpu_preflight.py` | 65/65 OK |
| `tools/test_xmnpu_runner_preflight.py` | 14/14 PASS |
| `tools/test_xmnpu_frame_manifest.py` | 13/13 PASS |
| `tools/test_xmnpu_convgen.py` | 43/43 PASS |
| `tools/test_xmnpu_ulp_accum_sim.py` + `tools/test_xmnpu_ulp_phase1_mobilenet.py` | 2 PASS |
| `tools/test_xmnpu_p1_conv_diagnostics.py`（Conv diag） | 6/6 PASS |
| `tools/test_xmnpu_convgen_phase2_combos.py`（convgen combo） | 1/1 PASS |
| `tools/test_xmnpu_io_cache_plan.py` | 17/17 PASS |
| `tools/test_xmnpu_memplan.py` | 40/40 PASS |
| `tools/test_xmnpu_tilegen.py` | 190/190 PASS |
| `tools/xmnpu_conv_ops.py --check-tpl` | 17/17 PASS |
| `tools/test_xmnpu_onnx_int8.py` | 3/3 PASS |
| `tools/test_xmnpu_int8_graph_compile.py` | 16/16 OK |
| `tools/test_xmnpu_int8_quant_dd.py` | PASS |
| `tools/test_xmnpu_int8_qdq.py` | 6/6 OK |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS（35.3s） |

说明：QA 首次因 worktree 缺少 `tools/fsr4/tests/fsr4_ref_64x40_seed0.npz`、`fsr4_ref_320x240_seed7.npz` 夹具失败（环境缺口，非代码问题）；只读 symlink 主仓同名夹具后复跑 26/26 PASS，随后移除临时 symlink（未入库）。

## 4) 文档/SDK 同步

- 更新：`README.md`、`notes/xmnpu-toolchain-status.md`（§117）、`notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`。
- 新增：`notes/xmnpu-p3-sdk-sync-20261225-r64.md`（本文件）及 `sdk/xmnpu/notes/` 镜像。
- 镜像代码/测试/notes 到 `sdk/xmnpu/`：`xmnpu_ir.py`、`xmnpu_onnx_importer.py`、`xmnpu_lowering.py`、`test_xmnpu_ir.py`、`test_xmnpu_onnx_gather_elements.py`、`test_xmnpu_onnx_gather_nd.py`、`xmnpu-p1-gatherelements-mvp.md`、`xmnpu-p1-gathernd-mvp.md`（及本同步记录）。

## 5) 计数（实测，禁止沿用旧数）

### Round64 计数校正（Round65 补记，2026-12-25 lead 合入后主仓实测）

- R64 sync note 原文记录 worktree 口径：`sdk/xmnpu` find 749/19,248,377 B、tracked 749/19,248,377 B（同步后），与主仓最终实测存在口径混用（worktree/主仓、find/tracked 差异）。
- lead 合入后主仓实测（`/vol1/1000/DeepSeek 工作区/小米Pad项目`，含未入库 artifacts）：root tools 267 py、notes 333 md/336 files、`sdk/xmnpu` tracked **746 files / 19,254,807 B**、find **1,478 files / 297,668,170 B**、`du -sb` **297,729,100 B**。
- 以主仓实测为准；不掩盖原口径差异。Round65 文档/README/CHANGELOG/acceptance/toolchain 已统一更正。

## Round63 口径校正（实测）
- R63 sync note 记录：`sdk/xmnpu find 741 / 19,191,658 B（tracked 740/19,163,149 B，du-sb 19,217,932 B）`。
- R63 lead 复核实测（main 最终 / 本轮 base `85a6222`）：`sdk/xmnpu` tracked **741 文件 / 19,193,101 B**（与本次实测 base 一致）；差额 +1,443 B（相对 R63 sync note 的 19,191,658 B）。R63 acceptance 中“tracked 740/19,163,149 B”为 worktree 预提交口径，已偏离；以 tracked 741 / 19,193,101 B 为准。
- 本轮改动前主仓基线（`/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`，含未入库 artifacts）：find **1,473 文件 / 297,606,464 B**，`du -sb` **297,667,096 B**，tracked **741 / 19,193,101 B**。

### Round64 实测（本 worktree，文档同步后）
- root：`tools` 顶层 **267** py；`notes` **333 md / 336 files**。
- `sdk/xmnpu/tools` 顶层 **267** py；`sdk/xmnpu/notes` **333 md / 336 files**。
- `sdk/xmnpu`（worktree，无未入库 artifacts）：find **749 文件 / 19,248,377 B**（以实际 `find`/`du` 为准）；`git ls-files sdk/xmnpu` tracked **749 文件 / 19,248,377 B**；`du -sb sdk/xmnpu` **19,284,185 B**。
- 主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`（含未入库 artifacts，R64 当时主仓基线）：find **1,473 / 297,606,464 B**，`du -sb` **297,667,096 B**，tracked **741 / 19,193,101 B**（R64 当时未合入主仓）。

> 口径说明：`find`/`du` 含目录/磁盘块开销差异；tracked bytes 为 `git ls-files` 对应 blob 字节和；主仓 `find/du` 含未入库 `sdk/xmnpu/artifacts`（本轮未提交/未变更）。

## 6) 限制

- 仅主机/离线；未触设备/adb/su/NPU；未真机；不得写 device proven。
- GatherElements/GatherND 仅 host importer + IR interpret MVP；lowering 显式 `E_LOWERING`；无 plan lowering/设备/ELF/runtime/kernel。
- 未改 guard/preflight/阈值/默认行为；ScatterND lowering 仍暂停；未触 e35488f；未 push。
