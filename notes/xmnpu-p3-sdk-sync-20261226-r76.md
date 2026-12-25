# Round 76 文档 / SDK 同步记录（ConvTranspose1d rank-3 N>1 host lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r76`（工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r76`）
> 基线 / 主仓：`a43744e` · 集成：`a43744e` 之上 cherry-pick `qwen/ct1d-stage-b@642fe93`（分支 `flash/integrate-r76`，见 git log） · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 集成来源：Qwen 子代理提交 `qwen/ct1d-stage-b@642fe93`（父 `e223119` = `qwen/ct1d-stage-a` 的 Stage A；7 files +573/-64；`tools/xmnpu_lowering.py` 自动合并无冲突）cherry-pick 到 main `a43744e`，保留 Round75 全部内容（Stage A CT1d N=1、R74 Gemm/MatMul、R75 文档/SDK 同步）。
- 能力：ONNX **ConvTranspose** rank-3 NCL `[N,C,L]`、**N≥1**（Stage B 补齐 N>1）f16 主机 lowering：移除 `xmnpu_lowering.py:_lower_conv` 中 rank-3 CT N>1 fail-closed 门（保留 rank>3 拒绝），复用既有逐 batch 分解（stride 零插入上采样与等效 Conv 均逐 batch，`bias` 每 batch 只加一次）于抬升 H=1、W=L 几何；`_CONVTRANSPOSE_HINT` / `LOWERING_OPS` / 注释文本同步。**无新 lowering 代码路径**。
- 语义不变：rank-4 CT N=1/N>1、CT1d N=1（Stage A）、Conv1d rank-3 N=1/N>1 行为不变；stride/dilation/非对称 pads/output_padding/group/bias 语义与 2D CT 路径共享。
- fail-closed：rank>3（`output rank=%d unsupported (requires rank-4 NCHW or rank-3 NCL)`，`E_LOWERING`）；动态权重/偏置；直接 IR `auto_pad != NOTSET`；负等效 Conv pads；importer `output_padding` 越界 `E_ATTR_VALUE`、负输出空间维 `E_SHAPE_INFER`。
- 新增 `tools/test_xmnpu_onnx_convtranspose1d_batch.py` **35/35**（13 正向数值对拍 N=2/3 + 逐 batch 独立性 2 检查（带 bias，与独立 N=1 运行逐位一致 `max_abs=0`）+ 5 负例 fail-closed；f16 容差 2e-2 / DW 3e-2，实测 max_abs `3.84e-4`）。
- 更新既有测试（过时 N=2 fail-closed 守卫 → “现已支持”回归守卫）：`test_xmnpu_onnx_convtranspose1d.py` #12、`test_xmnpu_onnx_convtranspose_batch.py` #11、`test_xmnpu_onnx_conv1d_batch.py` / `test_xmnpu_onnx_conv_batch.py` docstring。
- 文档：`notes/xmnpu-p1-convtranspose1d.md` 增补 §8（Stage B 语义/实现/精度/测试/复现/改动文件），并在 §1/§3 把支持口径校准为 N=1/N>1。

## 2. 主机回归（全部 RC=0，46 套件）

- 环境：TMPDIR `.tmp_flash_r76/`（日志 `logs/*.log`、总表 `run.log`/`results.json`）；fixtures 仅临时只读 symlink `models/prepared`、`models/golden`（27 npz）、`tools/fsr4/tests/*.npz`（4 个），跑后全部删除；`artifacts` / `tools/mlvenv` / `tools/npu/out` 已链接。
- py_compile PASS。
- 核心：convtranspose1d_batch **35/35**；convtranspose1d **30/30**；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；IR 36/36（registry 84）；lowering 311/311；passes 35/35；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK。
- 算子/守卫：gather 12/12；gather_elements 15/15；gather_nd 15/15；scatter 12/12；scatter_elements 16/16；topk 26/26；erf 12/12；argmaxmin 18/18；guard 209/209（Ran 209 OK）；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13。
- 回归保护（R72–R74）：matmul_batch 19/19；matmul_rank2_m 24/24；gemm_rank2_m 30/30。
- 内存/Tile/量化/编译：ULP 2（ulp_accum PASS、ulp_mobilenet PASS）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；fsr402_scale PASS（`--selftest --selftest-large`，本地 full-chain，errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（FAILS []，43.5s）。
- 说明：CumSum 不在 v1 op 子集内（importer 明确 `CumSum is outside the current v1 op subset` 拒绝），仓库无独立 CumSum 测试；`cumsum` 仅出现在 importer/passes/lowering 实现与测试参考辅助中，由 lowering 311/311、IR 36/36 与 QA 26/26 覆盖。
  - **Round77 更正（2026-12-26，已过时）**：上述 CumSum 说明已过时。Round77 cherry-pick `qwen/cumsum-mvp@0c98c67` 后，current v1 op 子集**已包含 CumSum 主机 MVP**（importer + IR interpret，registry 84→85），新增独立 `tools/test_xmnpu_onnx_cumsum.py` 24/24；lowering 仍显式 fail-closed `E_LOWERING`（无设备执行）。详见 `notes/xmnpu-p3-sdk-sync-20261226-r77.md`。

## 3. 计数（main ff 后实测）

- root：tools **279 py**（+1 新 CT1d batch 测试）；notes **354 md / 357 files**（+1 本同步记录）。
- sdk/xmnpu：tools **279 py**；notes **354 md / 357 files**；`git ls-files sdk/xmnpu` **779 files / 19,727,554 B**；`find sdk/xmnpu -type f` **1,511 files / 298,140,917 B**（含未入库 `artifacts` 等）；`du -sb sdk/xmnpu` **298,203,811 B**。
- 基线（main `a43744e`，Round75）：tools 278 py；notes 353 md/356 files；sdk tracked 777/19,684,905 B；find 1,509/298,098,268 B；du 298,161,016 B。本轮 SDK 增量：tracked +2 新文件（新 CT1d batch 测试 + 本同步记录）、10 个既有 SDK 文件同步（8 个 root 镜像 + SDK README/CHANGELOG，共 12 个 SDK 文件变更）；find/du 同步增量（main 未入库 artifacts 不变）。
- 同步范围（root 与 `sdk/xmnpu/` 同相对路径）：`xmnpu_lowering.py`、4 个既有测试与 1 个新增测试（`test_xmnpu_onnx_convtranspose1d.py`、`test_xmnpu_onnx_convtranspose1d_batch.py`、`test_xmnpu_onnx_convtranspose_batch.py`、`test_xmnpu_onnx_conv1d_batch.py`、`test_xmnpu_onnx_conv_batch.py`）、`notes/xmnpu-p1-convtranspose1d.md`、`notes/xmnpu-toolchain-status.md`（新增 §130）、`notes/xmnpu-v1-acceptance.md`（新增 Round76 条目）、本记录；SDK `README.md`/`CHANGELOG.md` 新增 Round76 节。
- 口径说明：main 的 `find`/`du` 含 `sdk/xmnpu/artifacts` 等未入库/被忽略目录；worktree 无该未入库内容但已链接 `artifacts` 在根（不在 sdk 下）。预存漂移（main `a43744e` 已存在、非本轮引入）：`sdk/xmnpu/tools/{test_xmnpu_fsr402_scale.py,test_xmnpu_int8_qadd.py,test_xmnpu_onnx_argmaxmin.py,test_xmnpu_onnx_gather_k64.py}` 与 `sdk/xmnpu/notes/{xmnpu-p1-sdk-sync-20261225-layernorm.md,xmnpu-p1-sdk-sync-20261225-negabs-layouts.md}` 与 root 不一致，本轮未改（保持范围外不动）。

## 4. 限制与未做

- **仅主机/离线**：未触设备/adb/su/NPU，未真机，未 push；不得写 device proven。
- rank-3 CT1d N>1 走逐 batch 上采样，缓冲随 `N` 线性增长；下游 batch-aware 消费者未验证；rank>3、动态权重、直接 IR `auto_pad != NOTSET`、负等效 Conv pads、`output_padding` 越界仍 fail-closed。
- 无新 ELF/ABI/plan/runtime/内核库/guard/preflight/阈值/默认行为改动；未改 QA/waiver；未改其他 worktree/分支；未改 R72/R73/R74 计数校准与 AGENTS §5。
- 夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean（仅本记录与提交）。
