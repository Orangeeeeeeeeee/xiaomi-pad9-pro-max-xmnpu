# xmnpu P3/集成：Round69 Stage B Conv batch N>1 + 测试卫生收尾（主机/离线）

## 范围
- 基线：`main 526bd24`（Round68）。
- 分支/worktree：`ice/integrate-r69` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r69`。
- 仅主机/离线；**未触设备/adb/su/NPU/重启**；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/其他 worktree。

## 变更
1. cherry-pick `qwen/conv-batch-n@1ce252c` + `@ef30997`（Qwen 子代理，lead 复核）：rank-4 Conv2D f16 `N>1` 主机逐 batch lowering（`extract(copy2d) -> 单图 conv（复用 stock/convgen） -> assemble(copy2d)`；单次 bias）。`N==1` 路径不变。
2. cherry-pick `ice/test-hygiene2@c1a7bf2`：`test_xmnpu_fsr402_scale.py` IR 审查异常不再空转通过且 perf_report 记录不可读文件；`test_xmnpu_onnx_argmaxmin.py` checker 仅容忍 shape 类 ValidationError；`test_xmnpu_onnx_gather_k64.py` BaseException->Exception；`test_xmnpu_int8_qadd.py` onnxruntime 仅 ImportError 保护。
3. Round69 适配：`test_xmnpu_p1_conv_diagnostics.py`（root+SDK）将 rank-4 `N=2 Conv` 预期从“E_LOWERING 拒绝”更新为“Stage B host lowering 成功”（N=1/Conv1d N>1/ConvTranspose N>1 约束仍保留）。

## Stage B 语义/限制
- 仅 host lowering（`xmnpu_lowering.py`）；rank-4 NCHW Conv2D，f16 compute，static shape，`auto_pad=NOTSET`，const weights/bias。
- `N==1` 行为不变；Conv1d rank-3 `N>1` 与 ConvTranspose `N>1` 仍显式 `E_LOWERING` fail-closed。
- 数值（本轮回归）：`test_xmnpu_onnx_conv_batch.py` 15/15 PASS，记录 max_abs 误差 ≤ ~0.0083（f16 rounding）。
- 限制/风险：下游消费者需 batch-aware；该分解增加节点/IR 规模；无设备证据/新 ELF/runtime/plan/kernel ABI 变更。

## 回归（主机，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r69`，fixtures 仅临时只读 symlink 主仓后删除）
- py_compile（ir/onnx_importer/lowering）：PASS
- conv_batch 15/15；conv1d 13/13；onnx_conv --local-only 9/9；convgen 43/43；convgen phase2_combos 1/1；conv diag 6/6（含 Stage B N=2 适配）
- IR 36/36（registry 84）；lowering 311/311；passes 35/35；erf 12/12
- gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26
- guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS
- io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17
- onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32
- gather_k64 13/13 + diagnostic OK；int8_qadd 6/6 OK（需 golden/prepared 夹具）；fsr402_scale PASS（本地 full-chain，`evaluate_local` 路径；依赖 worktree 已有 fsr4 ref/工具）
- QA `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（34.3s, FAILS []）

## 计数（实测；final main ff 后复核一致）
- 最终 main（ff 后实测，主仓含未入库 artifacts）：root tools 272 py；notes 344 md / 347 files；sdk/xmnpu tools 272 py / notes 344 md / 347 files；`git ls-files sdk/xmnpu` tracked 762/19,453,213 B；`find sdk/xmnpu -type f` 1,494/297,866,576 B；`du -sb sdk/xmnpu`=297,928,368 B。
- 集成 worktree（同代码提交链，无未入库 artifacts）实测：`git ls-files sdk/xmnpu` tracked 762/19,453,213 B；`find sdk/xmnpu -type f` 762/19,453,213 B；`du -sb sdk/xmnpu`=19,489,883 B（与 main tracked 文件数/字节一致；find/du 差异仅因主仓未入库 artifacts）。
- Round68 基线（526bd24，实测）：root tools 271 py；notes 342 md / 345 files；sdk tracked 759/19,422,388 B；find 1,491/297,835,751 B；du-sb 297,897,371 B。

## 限制
- Stage B 仅 rank-4 Conv2D f16 host lowering（N>1 逐 batch）；Conv1d N>1 / ConvTranspose N>1 仍 fail-closed；无设备证据/新 ELF/runtime。
- test-hygiene2 仅测试文件；未改生产语义。
- 未触设备/adb/su/NPU；未 push；未改 guard/preflight/阈值/默认行为。
