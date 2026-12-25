# xmnpu P3/集成：Round74 Gemm rank-2 M>1 host lowering（主机/离线）

## 范围
- 基线：`main bb9106b`（Round73）。
- 分支/worktree：`ice/integrate-r74` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r74`。
- 仅主机/离线；**未触设备/adb/su/NPU/重启**；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/其他 worktree；保持 AGENTS.md Qwen 段不变。

## 变更
1. cherry-pick `qwen/gemm-rank2-m@25b4450`（Qwen 子代理，lead 复核；仅该提交，不重复已在 main 的 Round72/73 提交 `c2adf39`/`3fbb7ba`）：Gemm rank-2 materialized A `[M,K]`（`M>1`）× const B `[K,N]` → `[M,N]` 主机 lowering（复用单图 1x1 conv GEMM，`conv_H=M`，f16/NLC，per-batch bias）。`M==1` 原路径字节不变。
2. Round74：同步变更文件到 `sdk/xmnpu` 镜像（`xmnpu_lowering.py`、`test_xmnpu_onnx_matmul_rank2_m.py`、`test_xmnpu_onnx_gemm_rank2_m.py`、`notes/xmnpu-p1-matmul-batch.md`）。

## Gemm M>1 语义/限制
- 仅 host lowering（`xmnpu_lowering.py`）；Gemm rank-2：`A=[M,K]` materialized，`B=[K,N]` const，`Y=[M,N]`；f16/NLC；`conv_H=M` 复用单图 1x1 conv GEMM，per-batch bias。
- `M==1` 行为不变；MatMul 不变。
- `C` 仅支持标量 / `[N]` / `[1,N]` 列广播；**完整 `[M,N]` 与 `[M,1]` 行广播 fail-closed `E_SHAPE_INFER`**。
- `transA=1` fail-closed；convgen rank-2 M>1 未接入（显式 `E_LOWERING`）；batched/rank-3 Gemm importer 拒绝（rank-2 only）。
- 无新 ELF/plan ABI/runtime/guard/preflight/阈值/默认行为变更。

## 回归（主机，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r74`，fixtures 仅临时只读 symlink 主仓后删除）
- py_compile（ir/onnx_importer/lowering）：PASS
- gemm_rank2_m 30/30；matmul_rank2_m 24/24；matmul_batch 19/19
- convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1
- IR 36/36；lowering 311/311；model_lib 8/8；passes 35/35
- guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS
- io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17
- onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32
- onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；fsr402_scale PASS（本地 full-chain，`evaluate_local` 路径）
- QA `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（35.3s, FAILS []）

## 计数（实测；final main ff 后复核一致）
- 最终 main（ff 后实测，主仓含未入库 artifacts）：root tools 277 py；notes 351 md / 354 files；sdk/xmnpu tools 277 py / notes 351 md / 354 files；`git ls-files sdk/xmnpu` tracked 775/19,000,000 B；`find sdk/xmnpu -type f` 1,507/298,000,000 B；`du -sb sdk/xmnpu`=298,000,000 B。
- 集成 worktree（同代码提交链，无未入库 artifacts）实测：`git ls-files sdk/xmnpu` tracked 775/19,000,000 B；`find sdk/xmnpu -type f` 775/19,000,000 B；`du -sb sdk/xmnpu`=19,000,000 B（与 main tracked 文件数/字节一致；find/du 差异仅因主仓未入库 artifacts）。
- Round73 基线（bb9106b，实测/lead 给定）：root tools 276 py；notes 350 md / 353 files；sdk tracked 772/19,604,189 B；find 1,504/298,017,552 B；du-sb 298,079,984 B（主仓含未入库 artifacts）。

## 限制
- Gemm rank-2 M>1 仅 host lowering；`C` 仅标量/`[N]`/`[1,N]` 列广播，`[M,N]`/`[M,1]` 行广播 fail-closed；`transA=1` fail-closed；convgen rank-2 M>1 未接入；batched/rank-3 Gemm importer 拒绝；MatMul/M==1 不变。
- 无设备证据/新 ELF/runtime/plan/kernel ABI 变更；未触设备/adb/su/NPU；**不得写 device proven**。
- 未 push；未改 guard/preflight/阈值/默认行为/ELF/内核库；保持 AGENTS.md Qwen 段与 R72/R73 计数校准原样。
