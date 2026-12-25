# Round65 SDK/doc 同步记录（ArgMax/ArgMin host MVP 集成 + Round64 计数校正）

- 日期：2026-12-25（主机/离线；**未触设备/adb/su/NPU/真机**）
- worktree：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r65`（`ice/integrate-r65`，base `33ac644`）
- 任务/分支：`tree=tree-0660ddd2eb4d0074`，`rel-integrate-argmax`；源 `ice/argmaxmin-mvp@783beac`（base `a61a8d0`，单提交）

## 变更范围（代码/测试）
- cherry-pick `783beac` -> `741fa0b`（`xmnpu: P1 ArgMax/ArgMin 常量/静态输入 host MVP（importer+IR interpret）`），按 hunk 解冲突保留 Round64 Gather/Scatter 全部 op（ScatterND/ScatterElements/GatherElements/GatherND）+ ArgMax/ArgMin。
- 冲突文件：`tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`、`tools/xmnpu_lowering.py`、`tools/test_xmnpu_ir.py`（`test_xmnpu_onnx_argmaxmin.py` / `notes/xmnpu-p1-argmaxmin-mvp.md` 新增无冲突）。
- IR registry 按实测调和：80 -> **82**（+ArgMax、+ArgMin）；`test_xmnpu_ir.py` 计数/断言同步更新（ArgMax/ArgMin 注册、非 lowerable、importer 实现存在）。
- 语义保留（来自 783beac，未改）：rank-0 按 ONNX 拒绝；axis/keepdims/select_last_index 校验；tie 低索引优先（`select_last_index=0` 默认）；常量折叠；`test_xmnpu_onnx_argmaxmin.py` 18 例；lowering fail-closed `E_LOWERING`；`notes/xmnpu-p1-argmaxmin-mvp.md`。

## 主机回归（全部 RC=0，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r65`，日志 `.tmp_r65/logs/r65_regress.log`）
- `python -m py_compile`（改动 py）PASS
- `test_xmnpu_onnx_argmaxmin.py` 18/18 PASS
- `test_xmnpu_onnx_gather_elements.py` 15/15 PASS
- `test_xmnpu_onnx_gather_nd.py` 15/15 PASS
- `test_xmnpu_onnx_scatter_elements.py` 16/16 PASS
- `test_xmnpu_onnx_scatter.py` 12/12 PASS
- `test_xmnpu_onnx_gather.py` 12/12 PASS
- `test_xmnpu_ir.py` 36/36 PASS（5.60s）
- `test_xmnpu_lowering.py` 311/311 PASS
- `test_xmnpu_passes.py` 35/35 PASS
- `test_xmnpu_guard.py` 209/209 OK
- `test_xmnpu_preflight.py` 65/65 OK
- `test_xmnpu_runner_preflight.py` 14/14 PASS
- `test_xmnpu_frame_manifest.py` 13/13 PASS
- `test_xmnpu_convgen.py` 43/43 PASS
- `test_xmnpu_ulp_accum_sim.py` PASS；`test_xmnpu_ulp_phase1_mobilenet.py` PASS（ULP 2 项）
- `test_xmnpu_p1_conv_diagnostics.py` 6/6 PASS（Conv diag）
- `test_xmnpu_convgen_phase2_combos.py` 1/1 PASS（convgen combo）
- `test_xmnpu_io_cache_plan.py` 17/17 PASS
- `test_xmnpu_memplan.py` 40/40 PASS
- `test_xmnpu_tilegen.py` 190/190 PASS
- `xmnpu_conv_ops.py --check-tpl` 17/17 PASS
- `test_xmnpu_onnx_int8.py` 3/3 PASS
- `test_xmnpu_int8_graph_compile.py` 16/16 OK
- `test_xmnpu_int8_quant_dd.py` PASS（`all quant_dd tests PASS`）
- `test_xmnpu_int8_qdq.py` 6/6 OK
- `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（35.4s，FAILS=[]）

QA 环境说明：首次 QA 因 worktree 缺 `tools/fsr4/tests/fsr4_ref_64x40_seed0.npz` / `fsr4_ref_320x240_seed7.npz` 失败（环境夹具缺口，非代码）；只读 symlink 主仓同名夹具后复跑 26/26 PASS，随后移除临时 symlink，worktree 保持 clean。

## Round64 计数校正（按 lead/main 实测口径，不掩盖差异）
- Round64 sync note（`notes/xmnpu-p3-sdk-sync-20261225-r64.md`）曾写 worktree sdk `find 746 / 19,248,377 B`（tracked 746）——该数字与 base 计数口径混用，且与 lead 合入后主仓实测不一致。
- lead 合入后主仓实测（2026-12-25，`/vol1/1000/DeepSeek 工作区/小米Pad项目`，含未入库 artifacts）：root tools 顶层 **267** py、notes **333 md / 336 files**、`sdk/xmnpu` tracked **746 files / 19,254,807 B**、find **1,478 files / 297,668,170 B**、`du -sb` **297,729,100 B**。
- 本 Round65 文档/README/CHANGELOG/acceptance/toolchain 统一更正 Round64 为上述主仓实测口径；同时保留“base(85a6222) tracked 741 / 19,193,101 B（R63 sync note 曾写 19,191,658 B，差 +1,443 B）”的历史校正说明。

## Round65 实测计数（worktree，文档同步后）
- root：`tools` 顶层 **268** py；`notes` **335 md / 338 files**。
- `sdk/xmnpu/tools` 顶层 **268** py；`sdk/xmnpu/notes` **335 md / 338 files**。
- `sdk/xmnpu`（worktree，无未入库 artifacts）：find **749 files / 19,293,319 B**；`git ls-files sdk/xmnpu` tracked **749 / 19,293,319 B**；`du -sb sdk/xmnpu` **19,329,299 B**（worktree 无未入库 artifacts；近似含目录元数据）。
- 主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`（含未入库 artifacts，本轮未改其 artifacts）：find **1,481 files / 297,706,412 B**，`du -sb` **297,767,514 B**，tracked **749 / 19,293,319 B**（Round65 最终 ff-only 合入 main 后实测，2026-12-25）。

## SDK 同步
- 镜像到 `sdk/xmnpu/`：`tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`、`tools/xmnpu_lowering.py`、`tools/test_xmnpu_ir.py`、`tools/test_xmnpu_onnx_argmaxmin.py`、`notes/xmnpu-p1-argmaxmin-mvp.md`、`notes/xmnpu-p3-sdk-sync-20261225-r65.md`，以及本轮更新的 README/toolchain/acceptance/CHANGELOG/sdk README 对应镜像。
- root vs `sdk/xmnpu` 逐文件 SHA256：代码/测试/关键 notes 全部 MATCH（见提交时校验输出）。

## 限制 / 未做
- 仅主机/离线；**未触设备/adb/su/NPU/真机**，不得写 device proven。
- ArgMax/ArgMin 仅 host importer + IR interpret MVP（常量/静态输入、rank-0 拒绝、axis/keepdims/select_last_index 校验、tie 低索引优先、常量折叠）；lowering 显式 `E_LOWERING`；**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**。
- ScatterND lowering 仍暂停；未触 `e35488f`；未改 guard/preflight/阈值/默认行为/ELF/kernel/runtime/设备路径；未 push；未动其他 worktree。
