# xmnpu P3/集成：Round70 Conv1d Stage C batch N>1 + SDK 同步（主机/离线）

## 范围
- 基线：`main 3e28509`（Round69）。
- 分支/worktree：`ice/integrate-r70` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r70`。
- 仅主机/离线；**未触设备/adb/su/NPU/重启**；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/其他 worktree。

## 变更
1. cherry-pick `qwen/conv1d-batch@d8729e6`（Qwen 子代理，lead 复核）：Conv1d rank-3 NCL f16 `N>1` Stage C 主机逐 batch lowering（`extract(copy2d) -> 单 batch Conv1d（复用现有单图路径） -> assemble(copy2d)`；单次 bias）。`N==1` 路径不变。
2. Round70：同步 Stage C 变更文件到 `sdk/xmnpu` 镜像（`xmnpu_lowering.py`、`test_xmnpu_onnx_conv1d.py`、`test_xmnpu_onnx_conv_batch.py`、`test_xmnpu_onnx_conv1d_batch.py`、`notes/xmnpu-p1-conv-rank3-batch.md`）。

## Stage C 语义/限制
- 仅 host lowering（`xmnpu_lowering.py`）；rank-3 Conv1d NCL，f16 compute，static shape，`auto_pad=NOTSET`，const weights/bias。
- `N==1` 行为不变；Conv2D rank-4 / Conv1d rank-3 `N>1` 走逐 batch 分解路径；ConvTranspose `N>1` 仍显式 `E_LOWERING` fail-closed。
- 图 IO 已是 N-aware（既有/本轮兼容）；数值（本轮回归）：`test_xmnpu_onnx_conv1d_batch.py` 19/19 PASS，`test_xmnpu_onnx_conv1d.py` 13/13 PASS，`test_xmnpu_onnx_conv_batch.py` 15/15 PASS。
- 限制/风险：下游消费者需 batch-aware；`pack_input/unpack_output` 的 rank-3 NLC/NCL staging 为既有/后续限制；分解增加节点/IR 规模；无设备证据/新 ELF/runtime/plan/kernel ABI 变更。

## 回归（主机，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r70`，fixtures 仅临时只读 symlink 主仓后删除）
- py_compile（ir/onnx_importer/lowering）：PASS
- conv1d_batch 19/19；conv1d 13/13；conv_batch 15/15；onnx_conv --local-only 9/9；convgen 43/43；convgen phase2_combos 1/1；conv diag 6/6
- IR 36/36（registry 84）；lowering 311/311；passes 35/35；erf 12/12
- gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26
- guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS
- io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17
- onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32
- gather_k64 13/13 + diagnostic OK；int8_qadd 6/6 OK；fsr402_scale PASS（本地 full-chain，`evaluate_local` 路径）
- QA `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（34.4s, FAILS []）

## 计数（实测；final main ff 后复核一致）
- 最终 main（ff 后实测，主仓含未入库 artifacts）：root tools 273 py；notes 345 md / 348 files；sdk/xmnpu tools 273 py / notes 345 md / 348 files；`git ls-files sdk/xmnpu` tracked 764/19,485,214 B；`find sdk/xmnpu -type f` 1,496/297,898,577 B；`du -sb sdk/xmnpu`=297,960,497 B。
- 集成 worktree（同代码提交链，无未入库 artifacts）实测：`git ls-files sdk/xmnpu` tracked 764/19,485,214 B；`find sdk/xmnpu -type f` 764/19,485,214 B；`du -sb sdk/xmnpu`=19,521,922 B（与 main tracked 文件数/字节一致；find/du 差异仅因主仓未入库 artifacts）。
- Round69 基线（3e28509，实测）：root tools 272 py；notes 344 md / 347 files；sdk tracked 762/19,453,213 B；find 1,494/297,866,576 B；du-sb 297,928,368 B。

## 限制
- Stage C 仅 rank-3 Conv1d f16 host lowering（N>1 逐 batch 分解）；`N==1` 不变；ConvTranspose N>1 仍 fail-closed；下游消费者需 batch-aware；`pack_input/unpack_output` rank-3 NLC/NCL staging 为既有/后续限制。
- 无设备证据/新 ELF/runtime/plan/kernel ABI 变更；未触设备/adb/su/NPU；**不得写 device proven**。
- 未 push；未改 guard/preflight/阈值/默认行为/其他 worktree。
