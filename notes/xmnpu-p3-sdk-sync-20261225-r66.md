# Round66 P3 SDK/doc sync（2026-12-25，TopK host MVP 集成）

## 结论
- 将 `ice/topk-mvp @ e1bbf6e`（`notes: P1 TopK host MVP 多输出可行性调研`）+ `05fe7b8`（`P1: TopK host MVP（importer+IR interpret+fail-closed）`，base 85a6222）cherry-pick 到 `ice/integrate-r66`（base `fa04ddd`），按 hunk 解冲突（`tools/xmnpu_ir.py` / `tools/xmnpu_lowering.py` / `tools/test_xmnpu_ir.py`；`tools/xmnpu_onnx_importer.py` 自动合并）；保留 Round64/65 全部 Gather/Scatter/ArgMax/ArgMin 语义与 lowering fail-closed，新增 TopK。
- TopK 仅 host importer + IR interpret MVP：const int64 `K`（shape `[1]`，1<=K<=axis dim）、静态 `X` rank>=1、attrs `axis`（默认 -1，归一化）/`largest`/`sorted` ∈ {0,1}；双输出 `Values, Indices`（Indices int64）；主键按 value（largest desc / smallest asc），tie 按原索引升序（lower index first）；`sorted==0` 保持确定性选择顺序（ONNX order undefined）；importer/IR 常量约束与 shape 推导 fail-closed。lowering 显式 `E_LOWERING`（host-only，不路由 device/plan lowering）。`tools/xmnpu_passes.py` 未改（TopK 双输出保护在 TopK 测试覆盖）。
- **无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停；未触 e35488f；未触设备/adb/su/NPU；未 push。

## 回归（主机，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r66`，log=`.tmp_r66/logs/r66_regress.log`，全部 RC=0）
- `python -m py_compile`（改动 py）PASS
- `test_xmnpu_onnx_topk.py` 26/26 PASS
- `test_xmnpu_onnx_argmaxmin.py` 18/18 PASS
- `test_xmnpu_onnx_gather_elements.py` 15/15 PASS；`test_xmnpu_onnx_gather_nd.py` 15/15 PASS
- `test_xmnpu_onnx_scatter_elements.py` 16/16 PASS；`test_xmnpu_onnx_scatter.py` 12/12 PASS；`test_xmnpu_onnx_gather.py` 12/12 PASS
- `test_xmnpu_ir.py` 36/36 PASS（registry 83）
- `test_xmnpu_lowering.py` 311/311 PASS；`test_xmnpu_passes.py` 35/35 PASS
- `test_xmnpu_guard.py` 209/209 OK；`test_xmnpu_preflight.py` 65/65 OK
- `test_xmnpu_runner_preflight.py` 14/14 PASS；`test_xmnpu_frame_manifest.py` 13/13 PASS；`test_xmnpu_convgen.py` 43/43 PASS
- ULP：`test_xmnpu_ulp_accum_sim.py` PASS；`test_xmnpu_ulp_phase1_mobilenet.py` PASS（2 项）
- `test_xmnpu_p1_conv_diagnostics.py` 6/6 PASS；`test_xmnpu_convgen_phase2_combos.py` 1/1 PASS
- `test_xmnpu_io_cache_plan.py` 17/17 PASS；`test_xmnpu_memplan.py` 40/40 PASS；`test_xmnpu_tilegen.py` 190/190 PASS
- `xmnpu_conv_ops.py --check-tpl` 17/17 PASS
- `test_xmnpu_onnx_int8.py` 3/3 PASS；`test_xmnpu_int8_graph_compile.py` 16/16 OK；`test_xmnpu_int8_quant_dd.py` PASS；`test_xmnpu_int8_qdq.py` 6/6 OK
- `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS

QA/fixture 说明：worktree 缺少 `models/prepared` / `models/golden` / `tools/fsr4/tests` 部分 npz 夹具导致 lowering/passes/QA 初次失败（环境缺口，非代码）；均用只读 symlink 指向主仓同名夹具复跑通过后移除 symlink，worktree 保持 clean。

## 计数（提交后实测口径；文内数字=该口径实测）
计数实测（worktree，同步+提交后实测，最终提交口径）：root tools 269 py；notes 338 md / 341 files；sdk/xmnpu tools 269 py / notes 338 md / 341 files；sdk/xmnpu find 753/19,358,209 B；tracked `git ls-files sdk/xmnpu` 753/19,358,209 B；`du -sb sdk/xmnpu`=19,394,387 B。主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`（R66 合入后 main 1f068da 实测，含未入库 artifacts，本轮未改其 artifacts）：find 1,485/297,771,572 B，`du -sb` 297,832,872 B，tracked 753/19,358,209 B（R65 erratum 后基线为 tracked 749/19,293,319 B、find 1,481/297,706,682 B、du-sb 297,767,784 B）。

## 限制
- 仅主机/离线；未触设备/adb/su/NPU/真机，不得写 device proven。
- TopK 仅 host importer+IR interpret MVP（const K[1] int64、静态 shape、axis/largest/sorted 约束、fail-closed）；lowering 显式 `E_LOWERING`；无 plan lowering/设备/ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动。
- ScatterND lowering 仍暂停；未触 e35488f；未 push。
