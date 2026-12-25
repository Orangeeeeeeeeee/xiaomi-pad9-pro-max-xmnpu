# xmnpu P3/集成：Round71 ConvTranspose batch N>1 + 陈旧测试断言校准（主机/离线）

## 范围
- 基线：`main 0f8923d`（Round70）。
- 分支/worktree：`ice/integrate-r71` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r71`。
- 仅主机/离线；**未触设备/adb/su/NPU/重启**；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/其他 worktree。

## 变更
1. cherry-pick `qwen/convtranspose-batch@27c78a6`（Qwen 子代理，lead 复核）：rank-4 ConvTranspose f16 `N>1` 主机逐 batch lowering（每个 batch 复用现有单图 ConvTranspose 路径；stride 零插入/上采样按 batch offset 写入；单次 bias）。`N==1` 路径保持逐字节一致（不变）。
2. Round71：同步 Stage/Batch 变更文件到 `sdk/xmnpu` 镜像（`xmnpu_lowering.py`、`test_xmnpu_convtranspose.py`、`test_xmnpu_onnx_conv1d_batch.py`、`test_xmnpu_onnx_conv_batch.py`、`test_xmnpu_onnx_convtranspose_batch.py`、`notes/xmnpu-convtranspose.md`、`notes/xmnpu-p1-convtranspose-batch.md`）。

## 陈旧测试断言校准（非 lowering 修复）
- main `0f8923d` 上 `test_xmnpu_convtranspose.py` 原为 31/32：`diag_weight_rank3` 期待旧 `E_LOWERING`，但实际正确行为是 `E_SHAPE_INFER`（形状检查先于 lowering）。分支将该断言校准为正确的 `E_SHAPE_INFER`，并将旧 `batch2` 负例更新为正向数值用例（`ct_batch2_shape`/`ct_batch2_accuracy`，max_abs=0.000421405），测试变为 33/33。**这是测试断言校准，lowering 行为正确，不是 lowering 修复。**

## ConvTranspose N>1 语义/限制
- 仅 host lowering（`xmnpu_lowering.py`）；rank-4 NCHW ConvTranspose f16，static shape，`auto_pad=NOTSET`，const weights/bias。
- `N==1` 行为不变；rank-4 ConvTranspose `N>1` 走逐 batch 分解路径；rank-3 ConvTranspose1d `N>1` 仍显式 `E_LOWERING` fail-closed。
- 下游 batch-aware 未验证；逐 batch 上采样缓冲随 `N` 线性增长；无新 ELF/runtime/plan/kernel ABI 变更。

## 回归（主机，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r71`，fixtures 仅临时只读 symlink 主仓后删除）
- py_compile（ir/onnx_importer/lowering）：PASS
- convtranspose 33/33；convtranspose_batch 24/24；conv1d_batch 19/19；conv1d 13/13；conv_batch 15/15；onnx_conv --local-only 9/9；convgen 43/43；convgen phase2_combos 1/1；conv diag 6/6
- IR 36/36（registry 84）；lowering 311/311；passes 35/35；erf 12/12
- gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26
- guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS
- io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17
- onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32
- gather_k64 13/13 + diagnostic OK；int8_qadd 6/6 OK；fsr402_scale PASS（本地 full-chain，`evaluate_local` 路径）
- QA `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（34.2s, FAILS []）

## 计数（实测；final main ff 后复核一致）
- 最终 main（ff 后实测，主仓含未入库 artifacts）：root tools 274 py；notes 347 md / 350 files；sdk/xmnpu tools 274 py / notes 347 md / 350 files；`git ls-files sdk/xmnpu` tracked 767/19,518,936 B；`find sdk/xmnpu -type f` 1,499/297,932,299 B；`du -sb sdk/xmnpu`=297,994,423 B。
- 集成 worktree（同代码提交链，无未入库 artifacts）实测：`git ls-files sdk/xmnpu` tracked 767/19,518,936 B；`find sdk/xmnpu -type f` 767/19,518,936 B；`du -sb sdk/xmnpu`=19,555,664 B（与 main tracked 文件数/字节一致；find/du 差异仅因主仓未入库 artifacts）。
- Round70 基线（0f8923d，实测）：root tools 273 py；notes 345 md / 348 files；sdk tracked 764/19,485,214 B；find 1,496/297,898,577 B；du-sb 297,960,497 B。

## 限制
- ConvTranspose batch N>1 仅 rank-4 NCHW f16 host lowering（逐 batch 分解）；`N==1` 不变；ConvTranspose1d rank-3 `N>1` 仍 fail-closed；下游 batch-aware 未验证；逐 batch 上采样缓冲随 `N` 线性增长。
- 无设备证据/新 ELF/runtime/plan/kernel ABI 变更；未触设备/adb/su/NPU；**不得写 device proven**。
- 未 push；未改 guard/preflight/阈值/默认行为/其他 worktree。
