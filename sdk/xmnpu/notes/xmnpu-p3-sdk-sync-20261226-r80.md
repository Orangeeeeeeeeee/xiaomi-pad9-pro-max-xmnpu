# Round 80 文档 / SDK 同步记录（P1 rank-3 MatMul batch 维广播（batch=1）主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r80`（工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r80`）
> 基线 / 主仓：`b5fc081`（Round79）· 集成：`b5fc081` 之上 cherry-pick `qwen/matmul-b-broadcast` 三提交 `9d2f868` + `0f6a21a` + `c6a0874`（base `a0f0c8e`；4 files +890/-40；见 git log） · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 集成来源：Qwen 分支 `qwen/matmul-b-broadcast`（base `a0f0c8e`，已含 Round79 常量 rank-3 B），三个提交 `9d2f868`（lowering；1 file +67/-27）、`0f6a21a`（测试；2 files +697/-12）、`c6a0874`（笔记；1 file +126/-1）；合计 **4 files +890/-40**：`tools/xmnpu_lowering.py` +67/-27、`tools/test_xmnpu_onnx_matmul_bcast.py` +668（新建）、`tools/test_xmnpu_onnx_matmul_b3.py` +29/-12、`notes/xmnpu-p1-matmul-batch.md` +126/-1。
- cherry-pick 到 main `b5fc081` 后 diff vs main 为 **4 files +890/-40**（`xmnpu_lowering.py` 自动合并无冲突；`notes/xmnpu-p1-matmul-batch.md` 尾部 EOF 冲突按保留 Round79 全部内容 + 追加「扩展：batch 维广播（batch=1）」节解决，并新增「Round80 集成记录」校准行号）；保留 Round74–Round79（Gemm 完整 C、CT1d、CumSum、常量 rank-3 B 等）全部内容。
- 行为变更（非为变绿而改）：`tools/test_xmnpu_onnx_matmul_b3.py` 第 14 项原「B batch dim 1 != A batch dim 2」负例改为正例 numeric（B_b=1 广播现已支持），docstring 同步；仍 **30/30**。

## 2. rank-3 MatMul batch=1 广播语义与限制（准确口径）

- 语义严格按 ONNX MatMul（f16 lowering，B 常量 initializer，静态 shape），`_lower_matmul_batch`（`tools/xmnpu_lowering.py:5509-5710`）：
  - **方向 1：A `[1,M,K]` × B `[B,K,N]` → `[B,M,N]`**：A batch=1 广播到 B 的每个 batch（**A batch0 复用**）。A 物化为物理 `[1,M,Cp]`（`Cp=_align(K)`），单一 `[M,Cp]` 切片位于偏移 0，直接喂给每个 batch 的 1x1 conv（**无抽取 copy2d**，与 rank-2 A 广播路径同构）；`Ab==1` → `a_shared=True`、`a_off=0`（:5588-5597），要求 `ar["N"]==1`（否则 `E_LOWERING` "physical batch dim %d != 1 for batch=1 broadcast"）。
  - **方向 2：A `[B,M,K]` × B `[1,K,N]` → `[B,M,N]`**：B 权重 batch=1 广播（**共享权重**）。`b_shared_w=(B_b==1)`（:5647），复用 rank-2 共享权重路径：仅**一个**权重常量缓冲（`src = B_raw[0]`，:5667；`Wconv[:N,0,0,:K]=src.T`，f32→f16），逐 batch 不重复权重缓冲。
  - **双 batch=1：A `[1,M,K]` × B `[1,K,N]` → `[1,M,N]`**：输出 batch=1，保持既有行为。
  - A rank-3 校验：`Ab==1` 或 `Ab==B`（否则 `E_SHAPE_INFER` "A shape %r incompatible with batched output %r"），且 `ar["N"]` 须为 1（广播）或 B（逐 batch）；非 NLC/未物化 A 带 hint 拒绝（`E_LOWERING`）。
  - B rank-3 校验：`B_b<=0` → `E_SHAPE_INFER` "B batch dim %d must be >= 1"；`B_b!=1 且 B_b!=B` → `E_SHAPE_INFER` "B batch dim %d incompatible with output batch %d (rank-3 B needs batch dim 1 for broadcast or %d to match)"（:5638-5642，替换旧 "B batch dim %d != A batch dim %d"）；`K_b/N_b` 须匹配（`E_SHAPE_INFER`）。
  - 已支持既有路径不变：A rank-2 × B rank-3（含 B=1）、A rank-3 × B rank-2（共享权重）、A rank-3 × B rank-3 逐 batch 权重（`B_b==B`）、N=1 与既有路径、rank-2 MatMul/Gemm 路径（字节不变）。
  - importer 无需改动：`_op_MatMul`（`tools/xmnpu_onnx_importer.py:3103`）经 `_broadcast_shapes`（:231，跳过维 1）推导两方向输出 shape。
- **实现路径**：逐 batch 独立 stock 1x1 conv GEMM（`_emit_stock_conv`，H=M,W=1,C=Cp,OC=OCp,KH=KW=1,pad=0）；A batch>1 时 `copy2d` 按 `src_off=b*M*Cp` 抽取（`a_off=M*Cp`）；A batch=1 或 rank-2 广播时 `xin_buf = ar["buf"]` 直接喂每个 batch（:5676）；每 batch 输出经 `copy2d` 拼到 `[B,M,OCp]`（`dst_off=b*M*OCp`）；输出 ready `{"rank":3,"N":B,"L":M,"C":N,"Cp":OCp,"logical_shape":out_shape}`（:5709-5710）；notes 四分支（逐 batch rank-3 B / 广播 rank-3 B `[1,K,N]` 共享权重 / 广播 A（rank-2 或 rank-3 `[1,M,K]`）+ 共享 rank-2 B / 共享 rank-2 B）。
- **数值/误差**：独立 numpy fp64 显式循环参考（batch/row/col/k，**不用 `numpy.matmul`**；ref 自检 == `numpy.matmul`）经 GC `interpret` 对拍，atol=rtol=2e-2；**实测最坏 max_abs = 0.00553**（方向 2，B=2,M=2,K=16,N=16），混合量级用例误差 0。
- **结构验证**：方向 2 三 batch 共享**一个**权重常量缓冲（distinct=1）；逐 batch rank-3 B 用**三个不同**缓冲（distinct=3）。
- **fail-closed（全部结构化诊断，无静默降级）**：
  - A batch>1 且 B batch>1 且不等 → importer `E_SHAPE_INFER` "MatMul batch dims are not broadcastable"；
  - B 非常量 → `E_LOWERING` "B operand must be a constant initializer (dynamic weights unsupported)"；
  - B rank>3 / rank<2 → `E_SHAPE_INFER` "batched MatMul B weight shape %r unsupported (need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights)"；
  - B batch 维 ≤0 → `E_SHAPE_INFER` "B batch dim %d must be >= 1"；B batch 与输出不匹配 → `E_SHAPE_INFER` "B batch dim %d incompatible with output batch %d (rank-3 B needs batch dim 1 for broadcast or %d to match)"；
  - B K/N 不匹配 → `E_SHAPE_INFER`；K 不匹配 importer `E_SHAPE_INFER` "inner dimensions do not match"；
  - A rank>3（rank-4 等）→ `E_LOWERING` "batched/rank-4 MatMul is not supported"；A 形状与输出不匹配 → `E_SHAPE_INFER` "A shape %r incompatible with batched output %r"；A rank-3 物理 batch 非 1/B → `E_LOWERING`；A rank-2 且 B rank-2（rank-3 输出）→ `E_LOWERING`；A 非 NLC/未物化 → `E_LOWERING` 带 hint；
  - batched Gemm（Gemm 输出 rank-3 / A 或 B rank-3）→ importer `E_SHAPE_INFER` "Gemm requires 2-D A and B"（不变）；
  - 单 batch 1x1 conv smem 超限（`_NeedConvGen`）→ `E_LOWERING` "batched MatMul per-batch GEMM [M=%d,K=%d,N=%d] (Cp=%d,OCp=%d) exceeds stock conv smem and xmnpu_convgen batched GEMM is not wired for batched lowering"（convgen batched GEMM 未接入，保持 fail-closed）；
  - 动态/运行时 B 权重（非 initializer）一律拒绝；N=1 与既有路径行为不变。
- 无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动；未改其他 worktree/分支；无设备侧操作。

## 3. 主机回归（全部 RC=0，50 条目 + QA 26/26）

- 环境：TMPDIR `.tmp_flash_r80/`（日志 `logs/*.log`、总表 `results.txt`、脚本 `run_all.sh`）；fixtures 仅临时只读 symlink `models/prepared`（23 文件）、`models/onnx`（10 文件）、`models/golden/*.npz`（27 个）、`tools/fsr4/tests/*.npz`（4 个），跑后全部删除；`artifacts` / `tools/mlvenv` 已链接。
- py_compile PASS（`xmnpu_lowering.py`、`test_xmnpu_onnx_matmul_bcast.py`、`test_xmnpu_onnx_matmul_b3.py`、`test_xmnpu_onnx_matmul_batch.py`、`test_xmnpu_onnx_matmul_rank2_m.py`、`test_xmnpu_onnx_gemm_rank2_m.py`）。
- 新增/目标：**matmul_bcast 37/37**（max_abs 0.00553）；matmul_b3 **30/30**（第 14 项负例→正例）；matmul_batch **19/19**；gemm_rank2_m **46/46**；matmul_rank2_m **24/24**；cumsum **24/24**。
- 回归保护（R71–R79）：convtranspose1d_batch **35/35**；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8。
- 守卫/基础：IR 36/36；lowering 311/311；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13 + diagnostic OK；guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2（ulp_accum PASS、ulp_mobilenet PASS）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，本地 full-chain，errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（FAILS []，35.7s；经 `tools/mlvenv/bin/python` 运行，脚本本身无执行位）。

## 4. 计数（main ff 后实测）

- root：tools **282 py**（+1：新增 `tools/test_xmnpu_onnx_matmul_bcast.py`）；notes **359 md / 362 files**（+1：本同步记录）。
- sdk/xmnpu：tools **282 py**；notes **359 md / 362 files**；`git ls-files sdk/xmnpu` **787 files / 19,942,524 B**；`find sdk/xmnpu -type f` **1,519 files / 298,355,887 B**（含未入库 `artifacts` 等）；`du -sb sdk/xmnpu` **298,419,249 B**。
- 基线（main `b5fc081`，Round79）：tools 281 py；notes 358 md/361 files；sdk tracked 785 files/19,872,621 B；find 1,517 files/298,285,984 B；du 298,349,218 B。本轮 SDK 增量：tracked +2 新文件（`tools/test_xmnpu_onnx_matmul_bcast.py`、`notes/xmnpu-p3-sdk-sync-20261226-r80.md`），既有镜像同步 7 个文件（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_matmul_b3.py`、`notes/xmnpu-p1-matmul-batch.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、SDK `README.md`、SDK `CHANGELOG.md`）。
- 同步范围（root 与 `sdk/xmnpu/` 同相对路径）：`tools/{xmnpu_lowering.py,test_xmnpu_onnx_matmul_bcast.py（新建）,test_xmnpu_onnx_matmul_b3.py}`、`notes/{xmnpu-p1-matmul-batch.md,xmnpu-toolchain-status.md（新增 §134）,xmnpu-v1-acceptance.md（新增 Round80 条目）,xmnpu-p3-sdk-sync-20261226-r80.md（新建）}`、SDK `README.md`/`CHANGELOG.md` 新增 Round80 节、root `README.md` 新增 Round80 节。
- 口径说明：main 的 `find`/`du` 含 `sdk/xmnpu/artifacts` 等未入库/被忽略目录；worktree 无该未入库内容但已链接 `artifacts` 在根（不在 sdk 下）。预存漂移（main `b5fc081` 已存在、非本轮引入）：`sdk/xmnpu/tools/{test_xmnpu_fsr402_scale.py,test_xmnpu_int8_qadd.py,test_xmnpu_onnx_argmaxmin.py,test_xmnpu_onnx_gather_k64.py}` 与 `sdk/xmnpu/notes/{xmnpu-p1-sdk-sync-20261225-layernorm.md,xmnpu-p1-sdk-sync-20261225-negabs-layouts.md}` 与 root 不一致，本轮未改（保持范围外不动）。

## 5. 限制与未做

- **仅主机/离线**：未触设备/adb/su/NPU，未真机，未 push；不得写 device proven。
- 仅主机 lowering + GC `interpret` 数值验证（f16）；A/B batch 均>1 且不等、B 非常量、B rank>3/rank<2、B batch ≤0 或不匹配、A rank>3、A 非 NLC/未物化、batched Gemm、单 batch conv smem 超限（convgen batched GEMM 未接入）仍 fail-closed；输出依赖下游 batch-aware 消费者（既有约束）；逐 batch 权重常量缓冲/抽取 scratch 随 B 线性增长（共享权重或 A 广播时权重缓冲仅 1 份）。
- 无新 ELF/ABI/plan/runtime/内核库/guard/preflight/阈值/默认行为/QA/waiver 改动；未改其他 worktree/分支；未改计数校准历史与 AGENTS §5。
- 夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean（仅本记录与提交）。
