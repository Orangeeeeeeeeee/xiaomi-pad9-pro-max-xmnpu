# xmnpu P3/集成：Round68 Conv1d Stage A 集成 + 提示/注释/测试卫生清理（主机/离线）

## 范围
- 基线：`main 3ecef7d`（Round67）。
- 分支/worktree：`ice/integrate-r68` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r68`。
- 仅主机/离线；**未触设备/adb/su/NPU/重启**；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/其他 worktree。

## 变更
1. cherry-pick `ice/conv-batch-rank3@efa41d7`（`5d7a8da`）：Conv1d rank-3 NCL Stage A host lowering（`_lower_conv1d`，仅 N=1；N>1 显式 fail-closed `E_LOWERING`）。不实现 Stage B；无 plan/device/ELF/runtime。
2. 清理 3 条陈旧 `_UNSUPPORTED_HINTS`（`ScatterND`/`QLinearMatMul`/`Resize`，对应 handler 已存在）；不改 handler 行为。
3. 注释/提示文案修正（无生产行为变更）：`xmnpu_lowering.py` ConvTranspose fallback hint 改为通用 `stride>=1,dilation>=1,output_padding,auto_pad=NOTSET`；模块 docstring “five P1 models” 改为通用 P1 子集表述；`xmnpu_onnx_importer.py` 多输出 docstring 补 TopK（Values/Indices）并限定 extra-output 拒绝范围；`xmnpu_ir.py` `Graph.interpret` docstring 收窄为实际 dispatch 子集。
4. cherry-pick `qwen/test-hygiene@15c97d9`（`aad881a`，Qwen 子代理审计/修补，lead 核验）：`test_xmnpu_onnx_scatter.py` ReferenceEvaluator 仅 `ImportError` 导入保护，`.run()`/assert 移出 try；`test_xmnpu_lowering.py` ReferenceEvaluator/onnxruntime 导入仅捕获 `ImportError`。
5. `AGENTS.md` 补充本地 Qwen 子代理口径（2026-12-25）：provider `orange`（Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf）可作子代理、可与免费模型同时使用；本地服务单槽，Qwen4 只能单并发。

## Conv1d Stage A 语义/限制（来自 efa41d7）
- 仅 host lowering（`xmnpu_lowering.py`）；输入/权重/输出 rank-3 NCL，`N==1`，静态 shape，f16/f32 常量 fold 路径沿用既有 conv 基础。
- Stage B（N>1 batch）未实现：显式 `E_LOWERING` fail-closed；不 silent 广播/不错误复用 N=1。
- lowering 仍为 host/graph compile 路径；无设备/新 ELF/plan/runtime/kernel ABI 变更；共享输入 Conv1d+Relu 仍按既有 conv lowering 约束 fail-closed。

## 回归（主机，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r68`，fixtures 仅临时只读 symlink 主仓后删除）
- py_compile（ir/onnx_importer/lowering）：PASS
- conv1d 13/13 PASS；conv diag 6/6 PASS；convgen 43/43 PASS；convgen combo 1/1 PASS（phase2_combos）
- IR 36/36 PASS（registry 84）；lowering 311/311 PASS；passes 35/35 PASS；erf 12/12 PASS
- onnx_conv --local-only 9/9 PASS
- gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26
- runner_preflight 14/14 PASS；frame_manifest 13/13 PASS；guard 209/209 OK；preflight 65/65 OK
- ulp accum PASS；ulp mobilenet PASS；io_cache_plan 17 PASS；memplan 40/40 PASS；tilegen 190/190 PASS
- conv_ops --check-tpl 17/17 PASS；onnx_int8 3/3 PASS；int8_graph_compile 16/16 OK；int8_quant_dd PASS；int8_qdq 6/6 OK；compile 32/32 PASS
- QA `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（35.6s, FAILS []）

## 计数（实测；final main ff 后复核一致）
- 最终 main（ff 后实测，主仓含未入库 artifacts）：root tools 271 py；notes 342 md / 345 files；sdk/xmnpu tools 271 py / notes 342 md / 345 files；`git ls-files sdk/xmnpu` tracked 759/19,422,388 B；`find sdk/xmnpu -type f` 1,491/297,835,751 B；`du -sb sdk/xmnpu`=297,897,371 B。
- 集成 worktree（同代码提交链，无未入库 artifacts）实测：`git ls-files sdk/xmnpu` tracked 759/19,422,388 B；`find sdk/xmnpu -type f` 759/19,422,388 B；`du -sb sdk/xmnpu`=19,458,886 B（与 main tracked 文件数/字节一致；find/du 差异仅因主仓未入库 artifacts）。
- Round67 main（`3ecef7d`）实测基线：root tools 270 py；notes 340 md / 343 files；sdk/xmnpu tracked 756/19,385,835 B；`find sdk/xmnpu -type f` 1,488/297,799,198 B；`du -sb sdk/xmnpu`=297,860,646 B（lead 复核口径；本轮已按该实测校准 Round67 记录 256 B 偏差）。
- R66 合入后 main（`1f068da`）实测基线：root tools 269 py；notes 338 md / 341 files；sdk/xmnpu tracked 753/19,358,209 B；`find sdk/xmnpu -type f` 1,485/297,771,572 B；`du -sb sdk/xmnpu`=297,832,872 B。

## 限制
- Conv1d 仅 Stage A（N=1）host lowering；N>1/不支持形状显式 fail-closed；无设备证据/新 ELF/runtime。
- 提示/注释/测试卫生清理不改变生产语义。
- 未触设备/adb/su/NPU；未 push；未改 guard/preflight/阈值/默认行为。
