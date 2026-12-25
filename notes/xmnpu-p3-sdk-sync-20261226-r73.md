# xmnpu P3/集成：Round73 MatMul rank-2 M>1 host lowering 集成（主机/离线）

## 范围
- 基线：`main 6adb5a9`（Round72）。
- 分支/worktree：`ice/integrate-r73` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r73`。
- 仅主机/离线；**未触设备/adb/su/NPU/重启**；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/其他 worktree。

## 变更
1. cherry-pick `qwen/matmul-rank2-m@c2adf39`（仅该提交，不重复 645e458/4cc50fd）-> `3fbb7ba`：MatMul rank-2 materialized A `[M,K]`（`M>1`）× const B `[K,N]` → `[M,N]` 主机 lowering（复用单图 1x1 conv GEMM，`conv_H=M`，f16/NLC）；`M==1` 原单行路径字节不变。Gemm rank-2 `M>1` 仍 fail-closed；`_NeedConvGen` 且 `M>1` 显式 `E_LOWERING`（`xmnpu_convgen rank-2 M>1 GEMM is not wired`）。`test_xmnpu_onnx_matmul_batch.py` 第13项由 fail-closed 改为正向数值；新增 `tools/test_xmnpu_onnx_matmul_rank2_m.py`（24 tests）；`notes/xmnpu-p1-matmul-batch.md` 扩展节。
2. Round73 文档/SDK 同步（含 R72 计数校准 + AGENTS.md Qwen 滚动使用口径）。

## 语义/支持范围/限制（如实）
- 支持（host lowering，P1，MatMul only）：rank-2 materialized A `[M,K]`（`M>1`）× 常量 B `[K,N]` → `[M,N]`，f16 静态，复用 stock 1x1 conv GEMM（`conv_H=M`）。`M==1` 保持原路径。
- 限制/fail-closed：**仅 MatMul**（`Gemm` rank-2 `M>1` 仍 `E_LOWERING` fail-closed）；convgen `M>1` 未接入（显式 `E_LOWERING`）；B 必须常量 rank-2；rank-3 batched `[B,M,K]` 为 Round72 能力（本轮不改）；A rank>3/既有限制不变；stock conv smem 超限转 `E_LOWERING`。无新 ELF/plan ABI/guard/preflight/阈值/默认行为/kernel-lib 变更。**不得写 device proven**。

## R72 计数校准（按 lead 实测）
- R72 sync note 曾误记：tracked 770/19,572,250 B，find 1,502/297,985,613 B，du 298,047,913 B。
- lead 在 `6adb5a9` 实测应为：**tracked 770/19,572,470 B，find 1,502/297,985,833 B，du-sb 298,048,133 B**（差 220 B）。本轮已在 R72 sync note/镜像、acceptance、README/SDK README/CHANGELOG 口径中校准并注明。

## 回归（主机，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r73`；fixtures 仅临时只读 symlink 主仓后删除；日志未提交）
- py_compile（变更 py）：PASS
- `test_xmnpu_onnx_matmul_rank2_m.py`：**24/24 PASS**
- `test_xmnpu_onnx_matmul_batch.py`：**19/19 PASS**
- `test_xmnpu_lowering.py`：**311/311 PASS**
- `test_xmnpu_ir.py`：**36/36 PASS**
- `test_xmnpu_model_lib.py`：**8/8 PASS**（临时只读 symlink `models/prepared` + `models/golden` 后跑，跑后清理）
- `test_xmnpu_convtranspose.py`：**33/33 PASS**
- `test_xmnpu_onnx_convtranspose_batch.py`：**24/24 PASS**
- `test_xmnpu_onnx_conv1d_batch.py`：**19/19 PASS**
- `test_xmnpu_onnx_conv_batch.py`：**15/15 PASS**
- `test_xmnpu_onnx_conv1d.py`：**13/13 PASS**
- `test_xmnpu_p1_conv_diagnostics.py`：**6/6 PASS**
- `test_xmnpu_convgen.py`：**43/43 PASS**
- `test_xmnpu_convgen_phase2_combos.py`：**1/1 PASS**
- `test_xmnpu_passes.py`：**35/35 PASS**
- gather/scatter/gather_nd/gather_elements/scatter_elements/argmaxmin/topk/erf/gather_k64：**全绿**（gather 12/12、scatter 12/12、gather_nd 15/15、gather_elements 15/15、scatter_elements 16/16、argmaxmin 18/18、topk 26/26、erf 12/12、gather_k64 13/13 + diag OK）
- `test_xmnpu_guard.py`：**209/209 OK**；`test_xmnpu_preflight.py`：**65/65 OK**；`test_xmnpu_runner_preflight.py`：**14/14 PASS**；`test_xmnpu_frame_manifest.py`：**13/13 PASS**
- ULP：`test_xmnpu_ulp_accum_sim.py` PASS；`test_xmnpu_ulp_phase1_mobilenet.py` PASS（2 项）
- `test_xmnpu_io_cache_plan.py`：**17 PASS**；`test_xmnpu_memplan.py`：**40/40 PASS**；`test_xmnpu_tilegen.py`：**190/190 PASS**
- `xmnpu_conv_ops.py --check-tpl`：**17/17 PASS**
- `test_xmnpu_onnx_int8.py`：**3/3 PASS**；`test_xmnpu_int8_graph_compile.py`：**16/16 OK**；`test_xmnpu_int8_quant_dd.py`：**PASS**；`test_xmnpu_int8_qdq.py`：**6/6 OK**；`test_xmnpu_int8_qadd.py`：**6/6 OK**
- `test_xmnpu_compile.py`：**32/32 PASS**；`test_xmnpu_onnx_conv.py --local-only`：**9/9 PASS**
- `tools/test_xmnpu_fsr402_scale.py --selftest --selftest-large`：**PASS**（本地 full-chain）
- `artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS**（34.3s, FAILS []）

## 计数（final main ff 后实测；worktree 对照）
- Round72 基线（`6adb5a9`，lead 实测校准）：root tools 275；notes 349 md / 352 files；sdk tracked 770/19,572,470 B；find 1,502/297,985,833 B；du-sb 298,048,133 B（主仓含未入库 artifacts）。
- Round73 最终（主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目`，`main` ff 后实测，含未入库 artifacts）：root tools 276 py；notes 350 md / 353 files；sdk/xmnpu tools 276 py / notes 350 md / 353 files；`git ls-files sdk/xmnpu` tracked 772/19,604,189 B；`find sdk/xmnpu -type f` 1,504/298,017,552 B；`du -sb sdk/xmnpu`=298,079,984 B。
- Round73 worktree（同提交链，无未入库 artifacts，实测）：tracked 772/19,604,189 B；find 772/19,604,189 B；`du -sb`=19,641,499 B（tracked 文件数与 main 一致；主仓 find/du 更大仅因未入库 artifacts）。

## 限制
- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/其他 worktree。
- MatMul rank-2 M>1 仅 host lowering（MatMul only）；**Gemm rank-2 M>1 仍 fail-closed**；convgen M>1 未接入；B 必须常量 rank-2；rank-3 batched 为 Round72 能力；无新 ELF/plan ABI。
- ScatterND lowering 仍暂停。**不得写 device proven**。
