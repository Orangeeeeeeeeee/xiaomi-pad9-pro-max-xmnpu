# xmnpu P3/集成：Round72 batched MatMul host lowering 集成（主机/离线）

## 范围
- 基线：`main e9b0ab9`（Round71）。
- 分支/worktree：`ice/integrate-r72` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r72`。
- 仅主机/离线；**未触设备/adb/su/NPU/重启**；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/其他 worktree。

## 变更
1. cherry-pick `qwen/matmul-batch@645e458`（无冲突，`4cc50fd`）：batched MatMul 主机 lowering（A rank-3 `[B,M,K]` × B 常量 rank-2 `[K,N]` → `[B,M,N]`，逐 batch 1x1 conv GEMM；`_lower_gemm` rank-3 分发 + `_lower_matmul_batch`）。新增 `tools/test_xmnpu_onnx_matmul_batch.py`（19 tests）与 `notes/xmnpu-p1-matmul-batch.md`。
2. Round72：同步 Round71 后的变更文件/新增文件到 `sdk/xmnpu` 镜像（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_matmul_batch.py`、`notes/xmnpu-p1-matmul-batch.md`），并同步本轮文档/计数。

## batched MatMul 语义/支持范围/限制（如实）
- 支持（host lowering，P1）：`MatMul`，A rank-3 `[B,M,K]`（B>=1），B **常量** rank-2 `[K,N]` initializer，输出 `[B,M,N]`，f16，静态 shape。逐 batch 分解：`copy2d` 抽取 `A[b]`（rows=M, copy=Cp, src_off=b*M*Cp）→ 单图 1x1 conv GEMM（`H=M,W=1`，`Wconv[oc,0,0,c]=W[c,oc]`，f16）→ `copy2d` 拼装输出（dst_off=b*M*OCp）。复用现有 stock conv/f16 NLC 布局与 `_ensure_ready`/`_emit_stock_conv`；无新 plan ABI/ELF/内核/guard/preflight 变更。rank-2 MatMul/Gemm 行为不变（rank-2 `M==1` 仍原路径；`M>1` 仍 `E_LOWERING`）。
- 数值对拍（host-only）：独立 numpy fp64 参考（显式循环，不用 `numpy.matmul`）对拍 lowered legacy IR + `GC.compile_graph/interpret` f16 路径；实测最大误差 0.0064（B=2,M=2,K=16,N=16）<< atol/rtol 2e-2。
- 限制/fail-closed（均清晰诊断，不静默降级）：B 非常量（图输入/动态权重）→ `E_LOWERING`（“B operand must be a constant initializer”）；B rank-3 / broadcast → `E_SHAPE_INFER`（need rank-2 `[K,N]`）；**batched Gemm 不支持**（rank-3 Gemm 由 importer 拒绝 `E_SHAPE_INFER`，本轮不扩展）；A rank>3（如 rank-4）→ `E_LOWERING`（batched/rank-d not supported）；A rank-2 `M>1` 仍 fail-closed（原行为）；非 NLC/物化 rank-3 A（flatten 视图/rank-2/rank-4 操作数）→ `E_LOWERING`；A/B shape 不兼容 → `E_SHAPE_INFER`；**单 batch GEMM 超 stock conv smem** 时转 `E_LOWERING`（`xmnpu_convgen batched GEMM is not wired`）；**不支持 B rank-3 broadcast**；**不支持 batched Gemm**。convgen batched GEMM 未接入。
- 仅 host lowering（`xmnpu_lowering.py`）；**无设备/新 ELF/runtime/plan/kernel ABI 变更**；**不得写 device proven**。

## 回归（主机，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r72`，log=`.tmp_r72/logs/r72_regress.log`；fixtures 仅临时只读 symlink 主仓后删除）
- py_compile（变更/关键 py）：PASS
- `test_xmnpu_onnx_matmul_batch.py`：**19/19 PASS**
- `test_xmnpu_lowering.py`：**311/311 PASS**
- `test_xmnpu_ir.py`：**36/36 PASS**
- `test_xmnpu_model_lib.py`：**8/8 PASS**（临时只读 symlink 主仓 `models/prepared` + `models/golden` 后跑，跑后清理）
- `test_xmnpu_convtranspose.py`：**33/33 PASS**
- `test_xmnpu_onnx_convtranspose_batch.py`：**24/24 PASS**
- `test_xmnpu_onnx_conv1d_batch.py`：**19/19 PASS**
- `test_xmnpu_onnx_conv_batch.py`：**15/15 PASS**
- `test_xmnpu_onnx_conv1d.py`：**13/13 PASS**
- `test_xmnpu_onnx_conv.py --local-only`：**9/9 PASS**
- `test_xmnpu_p1_conv_diagnostics.py`：**6/6 PASS**
- `test_xmnpu_convgen.py`：**43/43 PASS**
- `test_xmnpu_convgen_phase2_combos.py`：**1/1 PASS**
- `test_xmnpu_passes.py`：**35/35 PASS**（临时只读 symlink golden 后跑，跑后清理）
- `test_xmnpu_onnx_gather.py`：**12/12 PASS**；`test_xmnpu_onnx_scatter.py`：**12/12 PASS**；`test_xmnpu_onnx_gather_nd.py`：**15/15 PASS**；`test_xmnpu_onnx_gather_elements.py`：**15/15 PASS**；`test_xmnpu_onnx_scatter_elements.py`：**16/16 PASS**；`test_xmnpu_onnx_argmaxmin.py`：**18/18 PASS**；`test_xmnpu_onnx_topk.py`：**26/26 PASS**；`test_xmnpu_onnx_erf.py`：**12/12 PASS**；`test_xmnpu_onnx_gather_k64.py`：**13/13 PASS**
- `test_xmnpu_guard.py`：**209/209 OK**；`test_xmnpu_preflight.py`：**65/65 OK**；`test_xmnpu_runner_preflight.py`：**14/14 PASS**；`test_xmnpu_frame_manifest.py`：**13/13 PASS**
- `test_xmnpu_ulp_accum_sim.py`：**PASS**；`test_xmnpu_ulp_phase1_mobilenet.py`：**PASS**（2 项）
- `test_xmnpu_io_cache_plan.py`：**17 PASS**；`test_xmnpu_memplan.py`：**40/40 PASS**；`test_xmnpu_tilegen.py`：**190/190 PASS**
- `xmnpu_conv_ops.py --check-tpl`：**17/17 PASS**
- `test_xmnpu_onnx_int8.py`：**3/3 PASS**；`test_xmnpu_int8_graph_compile.py`：**16/16 OK**；`test_xmnpu_int8_quant_dd.py`：**PASS**；`test_xmnpu_int8_qdq.py`：**6/6 OK**；`test_xmnpu_int8_qadd.py`：**6/6 OK**
- `test_xmnpu_compile.py`：**32/32 PASS**
- `tools/test_xmnpu_fsr402_scale.py --local-only --fast`：**PASS**（本地 full-chain）
- `artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS**（34.2s, FAILS []）

## 计数（实测；final main ff 后复核一致）
- 最终 main（ff 后实测，主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目` 含未入库 artifacts）：root tools 275 py；notes 349 md / 352 files；sdk/xmnpu tools 275 py / notes 349 md / 352 files；`git ls-files sdk/xmnpu` tracked 770/19,572,470 B；`find sdk/xmnpu -type f` 1,502/297,985,833 B；`du -sb sdk/xmnpu`=298,048,133 B。（Round73 校准：R72 记录曾误写为 19,572,250/297,985,613/298,047,913 B，差 220 B，为 lead 在 6adb5a9 实测的最终字节；本行已按 6adb5a9 实测校准。）
- 集成 worktree（同代码提交链，无未入库 artifacts）实测：`git ls-files sdk/xmnpu` tracked 770/19,572,470 B；`find sdk/xmnpu -type f` 770/19,572,470 B；`du -sb sdk/xmnpu`=19,609,648 B（与 main tracked 文件数/字节一致；find/du 差异仅因主仓未入库 artifacts；worktree du 为同字节口径校准值）。
- Round71 基线（e9b0ab9，实测，不误写）：root tools 274 py；notes 347 md / 350 files；sdk tracked 767/19,518,936 B；find 1,499/297,932,299 B；du-sb 297,994,423 B（主仓含未入库 artifacts 的 find/du 口径）。

## 限制
- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/其他 worktree。
- batched MatMul 仅 host lowering（A rank-3 × B const rank-2 → rank-3）；不支持 batched Gemm、不支持 B rank-3 broadcast；A rank>3/rank-2 M>1 仍 fail-closed；stock conv smem 超限转 `E_LOWERING`（convgen batched GEMM 未接入）。
- ScatterND lowering 仍暂停。**不得写 device proven**。
