# Round 89 文档 / SDK 同步记录（P1 rank-3 NCL 逐点激活/Add-Sub-Mul 主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r89`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r89`）· 基线/主仓：`27dee4b`（Round88）· 集成：仅 cherry-pick `qwen/relu-ncl1d@3a80c6c` 单提交（父 `1422979`；3 files +630/-31）到 `27dee4b`，**自动合并无冲突**，提交 `ac2968b`；未 pick `1422979`（已在 main 以 `7d8db32` 存在）；diff vs `27dee4b` 为 **3 files +630/-31** · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 来源 `git show --stat 3a80c6c`：`tools/xmnpu_lowering.py` +156/-31、`tools/test_xmnpu_onnx_ncl1d_act.py` +361 新建（23 用例）、`notes/xmnpu-p1-ncl1d-act.md` +113 新建；**仅 cherry-pick `3a80c6c` 单提交**，未 pick `1422979`（R88 已在 main `7d8db32`）及该分支其它提交。
- 冲突：无。`git cherry-pick 3a80c6c` 相对 `27dee4b` 自动合并（`tools/xmnpu_lowering.py` 的 R87 `GlobalMaxPool`、R88 `BatchNormalization` 改动与 Qwen 的 elementwise/激活改动位于不同 hunk），提交 `ac2968b`。合并后逐项复核保留：
  - `_init_state` rank-3 `ncl_lift` 消费者**七者**：`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`（R87/R88 行为不变）；
  - Qwen 的 `_f32_activation_layout` **14 元组**（加 `ncl1d` 字段）、`_ready_after_f32_activation(..., ncl1d=...)`、`_lower_elementwise` 的 `ncl1d_ctx` 语义（rank-3 NCL lifted 与 rank-2/rank-3 NLC/rank-4 分支隔离）；
  - R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A、R87 GMP rank-3 Stage B、R88 BN1d Stage A 全部既有路径。
- 未改 `tools/xmnpu_ir.py`（registry 87）、`tools/xmnpu_onnx_importer.py`、registry/guard/preflight/阈值/默认行为/融合框架/ELF/内核库/runtime/plan ABI/QA/waiver。`LOWERING_OPS` 49 不变；IR registry 87 不变。
- **无新 ELF/kernel/runtime/plan ABI**：复用既有 f16 tile 原语（`tile_relu_f16`/`tile_add_f16`/`tile_sub_f16`/`tile_mul_f16` 等）与既有 rank-3 NCL io 边界契约。

## 2. rank-3 NCL 逐点/激活语义与限制

- 范围：ONNX **rank-3 NCL `[N,C,L]` f16 逐点链路主机 lowering**；静态 shape、`N>=1`、`C>=1`、`L>=1`；逻辑 `[N,C,L]`、物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`，H=1 物理 MFM 行布局）。
- 升维复用：`_init_state` rank-3 NCL 消费者（七者）把 Conv/MaxPool/AveragePool/GAP/BN 的 NCL 图输入 lift 到 rank-4 `[N,C,1,L]`、物理 `[N,1,L,Cp]`；逐点/激活与既有 f32/f16 elementwise 原语在 lifted buffer 上以 `H=1, W=L` 运行，rank-3 与 rank-4 物理 buffer 逐字节相同，未新增 rank-3 专用 kernel/plan。
- Stage A（`Relu` 与同路径一元激活）：
  - `_f32_activation_layout` 由 13 元组扩为 **14 元组**，新增 `ncl1d` 字段；`_ready_after_f32_activation(..., ncl1d=...)` 传播 ncl1d ready 契约；`_lower_elementwise` 以 `ncl1d_ctx` 区分 rank-3 NCL lifted 与 NLC/rank-4 路径。
  - `Relu` 支持 ncl1d lifted ready，覆盖 `Conv1d/MaxPool1d/AveragePool1d/GAP1d/BN1d → Relu` 链；其中 **`GAP1d→Relu` 仅 `L==1`**（GAP 输出 `[N,C,1]` 才满足 lifted ready 几何）。
  - 同一布局路径的一元激活 **`Neg`/`Abs`/`Clip`/`LeakyRelu`/`HardSigmoid`/`HardSwish`** 支持 ncl1d lifted（经共享 `_f32_activation_layout`/`_ready_after_f32_activation` 与 `_lower_elementwise` ncl1d_ctx）；不单独扩布局路径。
- Stage B（`Add`/`Sub`/`Mul`）：
  - 支持**两个 ncl1d 同形张量**（如 `Conv1d + Conv1d`）或**一个 ncl1d + 常量标量**广播；
  - **非标量常量广播（NCL 通道/位置广播等）fail-closed**（`E_LOWERING`/`E_SHAPE_INFER`，不静默重解释/不截断）；
  - 两个 ncl1d 须同 `(N,C,L)` 与同 `Cp`，否则 fail-closed。
- 布局/精度边界不变：rank-2、rank-3 NLC `[N,L,C]`、rank-4 行为保持不变；rank-5、f64、f32 compile、动态 shape、NLC-NCL 混用、非法 lifted buffer 几何/Cp 均 fail-closed（结构化 `E_*`）。
- 限制（不夸大）：逐点/激活仅在**已有 rank-3 NCL 消费者输出或图输入 lift 的 ncl1d buffer**上支持；**仅支持 f16 图输入/编译**；`Relu` 链只覆盖上述 5 类上游（`Conv1d/MaxPool1d/AveragePool1d/GAP1d(L==1)/BN1d`）；Add/Sub/Mul 只接受双 ncl1d 同形或常量标量广播，**其余非标量广播仍不支持**；不新增融合框架/计划 ABI/ELF/内核；rank-3 NLC、rank-5、f64/f32 compile、动态 shape、NLC-NCL 混用均不在本轮范围。
- R88 限制更新：R88 “rank-3 BN→逐点链未支持”已同步改为“**Relu 与 Add/Sub/Mul（标量/双 ncl1d）现支持，其余非标量广播仍不支持**”；raw 物理布局要求仍如 R88（`_broadcast_nonconst` 的 exact 匹配等）未改。
- 仅主机/离线：**无设备证据**；未触设备/adb/su/NPU；**不得写 device proven**。

## 3. 主机回归（全部 RC=0，58 条目 + QA 26/26）

- 环境：TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r89`（`logs/`、`results.txt`、`run_all.sh`）；fixtures 临时只读 symlink `models/prepared`、`models/onnx`、`models/golden/*.npz`、`tools/fsr4/tests`（指主仓；`models/golden/` 逐文件 symlink，跑后删除）。
- py_compile PASS（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_act.py`、`tools/test_xmnpu_onnx_bn1d.py`）。
- 目标/新增：`test_xmnpu_onnx_ncl1d_act.py` **23/23 PASS**（20 正例：Conv1d→Relu 4、MaxPool1d→Relu 3、AveragePool1d→Relu 3、GAP1d→Relu 3、BN1d→Relu 3、Conv1d→Relu→Add(scalar)、Conv1d+Conv1d(ncl1d+ncl1d)、Conv1d→Sub(scalar)、Conv1d→Mul(scalar)；3 负例：Relu rank-5、Relu f64、Add ncl1d+channel-broadcast；独立 numpy fp32 参考；f16 max_abs 0.000199–0.009853，atol 2e-2）；主机 ad-hoc 探针（未改仓库测试）另验 `Conv1d→Neg/Abs/Clip/LeakyRelu/HardSigmoid/HardSwish`（max_abs 0.000669–0.003374）、双 ncl1d `Sub`/`Mul`（0.004896/0.018017）、`Sub`/`Mul` 通道广播 fail-closed（`E_LOWERING`）。
- R84–R88 回归保持：bn1d 41/41；gmp1d 76/76；globalmaxpool 86/86；pool1d 144/144；gap1d 111/111（max_abs=0.000464）；io_ncl1d 52/52；IR 36/36（registry 87）；lowering 311/311；lowering_extra 65/65。
- conv/ct：conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35。
- 算子/图：range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13。
- 守卫/计划：guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17/17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17（ok=17 bad=0）。
- int8/编译：onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS，FAILS []，35.6s**。

## 4. 计数（main ff 后实测）

- root：tools **291** py（+1：`test_xmnpu_onnx_ncl1d_act.py`）；notes **375** md / **378** files（+2 md：`xmnpu-p1-ncl1d-act.md`、本同步记录）。
- sdk：tools 291 py；notes 375 md / 378 files；`git ls-files sdk/xmnpu` **812 files / 20,480,482 B**；`find sdk/xmnpu -type f` **1,544 files / 298,893,845 B**；`du -sb sdk/xmnpu` **298,958,537 B**。
- 基线（main `27dee4b`，Round88）：root tools 290 py；notes 373 md/376 files；sdk tracked 809 files/20,423,710 B；find 1,541 files/298,837,073 B；du 298,901,601 B。
- SDK 增量：tracked +3 新文件（`tools/test_xmnpu_onnx_ncl1d_act.py`、`notes/xmnpu-p1-ncl1d-act.md`、`notes/xmnpu-p3-sdk-sync-20261226-r89.md`）；镜像更新/新增覆盖 root 本轮改动（`tools/xmnpu_lowering.py`、`notes/xmnpu-p1-ncl1d-act.md`、`notes/xmnpu-p1-bn1d.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p3-sdk-sync-20261226-r88.md`、`notes/xmnpu-p3-sdk-sync-20261226-r89.md`）；SDK `README.md`/`CHANGELOG.md`、root `README.md` 新增 Round89 节；root/sdk 数字均已实测。
- 同步范围：root `README.md`、`notes/xmnpu-toolchain-status.md` §143、`notes/xmnpu-v1-acceptance.md` Round89 条目、`notes/xmnpu-p1-ncl1d-act.md`、`notes/xmnpu-p1-bn1d.md`、`notes/xmnpu-p3-sdk-sync-20261226-r88.md`、本记录；SDK `README.md`/`CHANGELOG.md`；镜像 `sdk/xmnpu/tools/xmnpu_lowering.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_ncl1d_act.py`、`sdk/xmnpu/notes/xmnpu-p1-ncl1d-act.md`、`sdk/xmnpu/notes/xmnpu-p1-bn1d.md`、`sdk/xmnpu/notes/xmnpu-toolchain-status.md`、`sdk/xmnpu/notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261226-r88.md`、`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261226-r89.md`。

## 5. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。
- 仅 rank-3 NCL `[N,C,L]` f16 逐点/激活 host lowering：Relu 与 6 个同路径一元激活（Neg/Abs/Clip/LeakyRelu/HardSigmoid/HardSwish）；Add/Sub/Mul 双 ncl1d 同形或常量标量；**非标量常量广播仍不支持**（fail-closed）；rank-2/rank-3 NLC/rank-4 不变；rank-5、f64/f32 compile、动态 shape、NLC-NCL 混用 fail-closed；GAP1d→Relu 仅 `L==1`。
- 无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改（LOWERING_OPS 49、IR registry 87）。
- 未改其他 worktree/分支；未改 R72–R88 计数校准历史与 AGENTS §5；夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean。
