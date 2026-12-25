# Round67 P3 SDK/doc sync（2026-12-25，Erf host MVP 集成 + R66 计数口径更正）

## 结论
- 在 `ice/integrate-r67`（base `1f068da` = Round66 后 main）cherry-pick `ice/erf-gelu-mvp@640cf21`（`P1: Erf host MVP（importer+IR interpret+fail-closed）`），无冲突；随后按 lead/Qwen4 本地复核补 `2fb62da`（Erf 测试/笔记/docstring 小修：ReferenceEvaluator 仅 `ImportError` 跳过、非法输入数断言结构化 `E_GRAPH`、补 f64/NaN±inf 用例与笔记、修正 `Graph.interpret` 陈旧 docstring）。未改 Erf 语义/范围；未触设备/adb/su/NPU；未 push。
- Erf 仅 host importer+IR interpret MVP（ONNX Erf，opset 13–17，单输入/单输出/无属性/elementwise float f16/f32/f64，静态 shape；float64 `math.erf` 计算后 cast 回输入 dtype；const fold 支持）。lowering 显式 `E_LOWERING` fail-closed（无 device/kernel/runtime/ELF/plan lowering）。`Gelu/Swish` 未实现（unsupported hint 保留）。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停；未触 e35488f。
- Round66 计数口径更正：R66 文档曾把“主仓 R66 后实测”写成“本轮未合入主仓/ R65 基线旧值”（find 1,481/297,706,682 B、du-sb 297,767,784 B、tracked 749/19,293,319 B）。现 main 已 ff 到 R66（`1f068da`），主仓 sdk/xmnpu 实测（含未入库 artifacts，本轮未改其 artifacts）：find 1,485/297,771,572 B、`du -sb` 297,832,872 B、tracked 753/19,358,209 B；R65 erratum 后基线仍为 tracked 749/19,293,319 B、find 1,481/297,706,682 B、du-sb 297,767,784 B。已在 README/toolchain/acceptance/R66 sync/sdk 镜像对应位置替换为可区分的“R66 合入后 main 1f068da 实测 + R65 基线”表述。

## 回归（主机，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r67`；日志见 `.tmp_r67/`，全部 RC=0；fixture 缺口用只读 symlink 主仓后复跑并移除）

- `python -m py_compile`（改动 py）PASS
- `test_xmnpu_onnx_erf.py` 12/12 PASS（f32 rank2/3/4、f16 rank2/4、f64 rank2、NaN/+inf/-inf 边界、const fold、i32 dtype 拒绝、动态 shape 拒绝、lowering E_LOWERING fail-closed、非法输入数结构化 E_GRAPH）；ReferenceEvaluator 仅 `ImportError` 跳过（不吞断言/异常）。
- `test_xmnpu_ir.py` 36/36 PASS（registry 84）
- `test_xmnpu_lowering.py` 311/311 PASS；`test_xmnpu_passes.py` 35/35 PASS
- `test_xmnpu_onnx_gather.py` 12/12；`test_xmnpu_onnx_scatter.py` 12/12；`test_xmnpu_onnx_gather_nd.py` 15/15；`test_xmnpu_onnx_gather_elements.py` 15/15；`test_xmnpu_onnx_scatter_elements.py` 16/16；`test_xmnpu_onnx_argmaxmin.py` 18/18；`test_xmnpu_onnx_topk.py` 26/26
- `test_xmnpu_guard.py` 209/209 OK；`test_xmnpu_preflight.py` 65/65 OK
- `test_xmnpu_runner_preflight.py` 14/14 PASS；`test_xmnpu_frame_manifest.py` 13/13 PASS
- `test_xmnpu_convgen.py` 43/43 PASS；`test_xmnpu_p1_conv_diagnostics.py` 6/6 PASS；`test_xmnpu_convgen_phase2_combos.py` 1/1 PASS
- ULP：`test_xmnpu_ulp_accum_sim.py` PASS；`test_xmnpu_ulp_phase1_mobilenet.py` PASS（2 项）
- `test_xmnpu_io_cache_plan.py` 17/17 PASS；`test_xmnpu_memplan.py` 40/40 PASS；`test_xmnpu_tilegen.py` 190/190 PASS
- `xmnpu_conv_ops.py --check-tpl` 17/17 PASS
- `test_xmnpu_onnx_int8.py` 3/3 PASS；`test_xmnpu_int8_graph_compile.py` 16/16 OK；`test_xmnpu_int8_quant_dd.py` PASS；`test_xmnpu_int8_qdq.py` 6/6 OK
- `test_xmnpu_compile.py` 32/32 PASS
- `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（post-fix QA 日志：`.tmp_r67/qa_local_postfix.txt`）

## 计数（实测；final main ff 后复核一致）
- 最终 main（ff 后实测，主仓含未入库 artifacts）：root tools 270 py；notes 340 md / 343 files；sdk/xmnpu tools 270 py / notes 340 md / 343 files；`git ls-files sdk/xmnpu` tracked 756/19,385,579 B；`find sdk/xmnpu -type f` 1,488/297,799,198 B；`du -sb sdk/xmnpu`=297,860,646 B。
- 集成 worktree（同代码提交链，无未入库 artifacts）实测：`git ls-files sdk/xmnpu` tracked 756/19,385,385 B；`find sdk/xmnpu -type f` 756/19,385,385 B；`du -sb sdk/xmnpu`=19,421,711 B（与 main tracked 文件数一致；find/du 差异仅因主仓未入库 artifacts）。
- R66 合入后 main（`1f068da`）实测基线：root tools 269 py；notes 338 md / 341 files；sdk/xmnpu tracked 753/19,358,209 B；`find sdk/xmnpu -type f` 1,485/297,771,572 B；`du -sb sdk/xmnpu`=297,832,872 B（主仓含未入库 artifacts，本轮未改其 artifacts）。
- 校准：R67 文档/SDK 已按 main `1f068da` 实测修正 Round66 “未合入主仓/R65 基线”过时口径；ff main 后按最终 main 实测校准本段数字，现与最终 main 一致。

## 限制
- 仅主机/离线；未触设备/adb/su/NPU/真机，不得写 device proven。
- Erf 仅 host importer+IR interpret MVP；lowering 显式 `E_LOWERING`；Gelu/Swish 未实现；无 plan lowering/设备/ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动。
- ScatterND lowering 仍暂停；未触 e35488f；未 push。
