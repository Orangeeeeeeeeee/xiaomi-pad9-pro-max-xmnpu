# Round 75 文档 / SDK 同步记录（ConvTranspose1d rank-3 N=1 host lowering）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r75c`（工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r75c`）
> 基线 / 主仓：`ea2496e` · 集成：`ea2496e` 之上 cherry-pick `ice/ct1d-stage-a@e223119`（分支 `flash/integrate-r75c`，见 git log） · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 集成来源：Qwen 子代理提交 `ice/ct1d-stage-a@e223119`（父 `bb9106b`，9 files +618/-48，无冲突）cherry-pick 到 main `ea2496e`，保留 Round74 全部 Gemm/MatMul 改动。
- 能力：ONNX **ConvTranspose** rank-3 NCL `[N,C,L]`、N=1 的 f16 主机 lowering：输入 lift `[N,C,1,L]`（物理 `[N,1,L,Cp]`、逻辑 NCL）、输出 lift `[N,M,1,OL]`，复用既有 2D ConvTranspose 路径（zero-insertion 上采样 + 空间翻转等效 Conv；复用 stride/dilation/非对称 pads/output_padding/group/bias）。
- 不变：rank-4 ConvTranspose N=1/N>1、Conv1d rank-3 N=1/N>1 行为不变；无新 ELF/plan ABI/runtime/内核库/guard/preflight/阈值/默认行为。
- fail-closed：rank-3 ConvTranspose1d N>1（仅 N=1 Stage A，`rank-3 NCL output N=%d > 1 unsupported`，`E_LOWERING`）；rank>3、动态权重、直接 IR `auto_pad != NOTSET`、负等效 Conv pads 均 `E_LOWERING`；importer：`output_padding` 越界 `E_ATTR_VALUE`、负输出空间维 `E_SHAPE_INFER`。
- 新增 `tools/test_xmnpu_onnx_convtranspose1d.py` 30/30（11 正例 + 6 负例，独立 numpy fp64 scatter-add 对拍，f16 容差 2e-2/DW 3e-2，实测 max_abs 4.09e-4）；5 处陈旧负例更新；新增 `notes/xmnpu-p1-convtranspose1d.md` 并更新 `notes/xmnpu-convtranspose.md`。

## 2. 主机回归（全部 RC=0）

- 环境：TMPDIR `.tmp_flash_r75c/`（日志 `logs/*.log`、总表 `run.log`/`results.json`）；fixtures 仅临时只读 symlink `models/prepared`、`models/golden`、`tools/fsr4/tests/*.npz`，跑后删除；`artifacts`/`tools/mlvenv`/`tools/npu/out` 已链接。
- py_compile PASS。
- 核心：convtranspose1d **30/30**；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；IR 36/36（registry 84）；lowering 311/311；passes 35/35；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK。
- 算子/守卫：gather 12/12；gather_elements 15/15；gather_nd 15/15；scatter 12/12；scatter_elements 16/16；topk 26/26；erf 12/12；argmaxmin 18/18；guard 209/209（Ran 209 OK）；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13。
- 内存/Tile/量化/编译：ULP 2（ulp_accum PASS、ulp_mobilenet PASS）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；fsr402_scale PASS（`--selftest --selftest-large`，本地 full-chain，errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（FAILS []，36.2s）。首次 17/26，因 worktree 缺 `tools/fsr4/tests/*.npz`（环境夹具缺口，非回归）；临时只读 symlink 主仓 4 个 npz 后复跑通过并删除。

## 3. 计数（main ff 后实测）

- root：tools **278 py**；notes **353 md / 356 files**（含本轮新 `notes/xmnpu-p1-convtranspose1d.md` 与本同步记录）。
- sdk/xmnpu：tools **278 py**；notes **353 md / 356 files**；`git ls-files sdk/xmnpu` **777 files / 19,676,835 B**；`find sdk/xmnpu -type f` **1,509 files / 298,090,198 B**（含未入库 `artifacts` 等）；`du -sb sdk/xmnpu` **298,152,946 B**。
- 基线（main `ea2496e`，Round74）：tools 277 py；notes 351 md/354 files；sdk tracked 774/19,638,733 B；sdk find 1,506/298,052,096 B；du 298,114,656 B。本轮 SDK 增量：tracked +3 文件 / +38,102 B（新增 1 测试 + 2 notes + 同步 status/acceptance/README/CHANGELOG/文档）；find/du 同步增量（main 未入库 artifacts 不变）。
- 同步范围（root 与 `sdk/xmnpu/` 同相对路径）：`xmnpu_lowering.py`、6 个测试文件（含新 `test_xmnpu_onnx_convtranspose1d.py`）、`notes/xmnpu-convtranspose.md`、`notes/xmnpu-p1-convtranspose1d.md`、`notes/xmnpu-toolchain-status.md`（补 Round74 §128 + 新增 §129）、`notes/xmnpu-v1-acceptance.md`（补 Round74 + 新增 Round75）、本记录；SDK `README.md`/`CHANGELOG.md` 新增 Round75 节。
- 口径说明：main 的 `find`/`du` 含 `sdk/xmnpu/artifacts` 等未入库/被忽略目录；worktree 无该未入库内容但已链接 `artifacts` 在根（不在 sdk 下）。

## 4. 限制与未做

- **仅主机/离线**：未触设备/adb/su/NPU，未真机，未 push；不得写 device proven。
- rank-3 ConvTranspose1d `N>1` 仍 fail-closed `E_LOWERING`（待下游 batch-aware）；rank>3、动态权重、直接 IR `auto_pad != NOTSET`、负等效 Conv pads fail-closed。
- 未改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver；未改 R72/R73/R74 计数校准与 AGENTS §5。
- 夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean（仅本记录与提交）。
