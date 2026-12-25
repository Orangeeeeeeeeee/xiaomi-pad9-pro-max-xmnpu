# Round 90 文档 / SDK 同步记录（P1 rank-3 NCL 通道偏置广播 `[C,1]`/`[1,C,1]` 主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r90`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r90`）· 基线/主仓：`eb08fcf`（Round89）· 集成：仅 cherry-pick `qwen/ncl1d-bcast@1cacd66` 单提交（父 `3a80c6c`；3 files +606/-13）到 `eb08fcf`，**自动合并无冲突**，提交 `3434553`；未 pick `3a80c6c`（Stage A，已在 main 以 `ac2968b` 存在）；diff vs `eb08fcf` 为 **3 files +606/-13** · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 来源 `git show --stat 1cacd66`：`tools/xmnpu_lowering.py` +57/-13、`tools/test_xmnpu_onnx_ncl1d_bcast.py` +431 新建（38 用例）、`notes/xmnpu-p1-ncl1d-bcast.md` +118 新建；**仅 cherry-pick `1cacd66` 单提交**，未 pick `3a80c6c`（R89 已在 main `ac2968b`）及该分支其它提交。
- 冲突：无文本冲突。`git cherry-pick 1cacd66` 相对 `eb08fcf` 自动合并 `tools/xmnpu_lowering.py`（R87 `GlobalMaxPool`、R88 `BatchNormalization`、R89 `_f32_activation_layout` 14 元组/`_lower_elementwise` `ncl1d_ctx` 与 Qwen 的 const-bias helper 位于不同 hunk），提交 `3434553`。合并后逐项复核保留：
  - `_init_state` rank-3 `ncl_lift` 消费者**七者**：`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`（R87/R88 行为不变）；
  - R89 的 `_f32_activation_layout` **14 元组**（含 `ncl1d` 字段）、`_ready_after_f32_activation(..., ncl1d=...)`、`_lower_elementwise` 的 `ncl1d_ctx` 语义（rank-3 NCL lifted 与 rank-2/rank-3 NLC/rank-4 分支隔离）；`_lower_elementwise` 全部 7 个 `_f32_activation_layout` 消费者解包仍为七者；
  - R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A、R87 GMP rank-3 Stage B、R88 BN1d Stage A、R89 ncl1d 激活/Add-Sub-Mul Stage A/B 全部既有路径。
- 未改 `tools/xmnpu_ir.py`（registry 87）、`tools/xmnpu_onnx_importer.py`、registry/guard/preflight/阈值/默认行为/融合框架/ELF/内核库/runtime/plan ABI/QA/waiver。`LOWERING_OPS` 49 不变；IR registry 87 不变。
- **无新 ELF/kernel/runtime/plan ABI**：复用既有 f16 原语（`_materialize_vector_repeat` 生成 hex 常量缓冲 + 既有 f16 Add/Sub/Mul）与既有 rank-3 NCL io 边界契约。

## 2. rank-3 NCL 通道偏置广播语义与限制

- 范围：ONNX **rank-3 NCL `[N,C,L]` f16 `Add`/`Sub`/`Mul`** 常量通道偏置广播主机 lowering；静态 shape、`N>=1`、`C>=1`、`L>=1`；逻辑 `[N,C,L]`、物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`，H=1 物理 MFM 行布局）。
- 新能力（Stage B 补全）：`_ncl1d_const_bias_buf(node, operand, arr, out_shape, N, C, L, Cp)`（`tools/xmnpu_lowering.py`）在 `_lower_elementwise` 的常量分支被调用，接受：
  - `[C,1]`（rank-2，`shape[1]==1`）与 `[1,C,1]`（rank-3，`shape[0]==1`）；
  - 常量可在**任一操作数位置**（`Add(bias, conv)`、`Sub(bias, conv)` 等按 `operand` 取常数值，**Sub 保持 ONNX 顺序**）；
  - 校验 `shape[0]==1` / `shape[1]==1`（否则 `E_LOWERING`）与 `ch == C`（否则 `E_SHAPE_INFER`），按 f16 物化**完整 NHWC 缓冲** `[N,1,L,Cp]`（每通道行 `N*L` 重复，`[C,Cp)` 填充通道置零），总元素 **`N*L*Cp`**（随 `N*L` 线性增长；无 stride-0 TMA，P1 已知取舍）。
- 保持：**标量广播**（`[1]`/rank-0）与**双 ncl1d 同形张量**广播保持原路径；rank-3 NLC `[N,L,C]`、rank-4、rank-2 行为不变。
- fail-closed 不变：**位置/批次广播** `[C,L]`、`[1,C,L]`、`[N,C,1]`(N>1)、`[1,1,L]`、`[1,C]`（即使 `C==L` 可 ONNX 广播）、rank-1 `[C]`（即使 `C==L` 可广播）仍 `E_LOWERING`；`[C]`（`C!=L`）、`[3,1]`/`[1,3,1]` C 不匹配 `E_SHAPE_INFER`；f64 偏置 `E_DTYPE`；rank-5、NLC/NCL 混用 `E_LOWERING`；动态 shape、f32 compile 既有 fail-closed 不变。
- 限制（不夸大）：仅支持 `[C,1]`/`[1,C,1]` 通道偏置常量广播；**其他非标量广播仍不支持**（位置/批次广播 fail-closed）；物化缓冲按 `N*L*Cp` 增长；仅 f16 图；不新增融合框架/计划 ABI/ELF/内核。
- R89/BN1d 限制更新：R89 “Add/Sub/Mul 只接受双 ncl1d 同形或常量标量广播，**其余非标量广播仍不支持**”已同步改为“**通道偏置 `[C,1]`/`[1,C,1]` 已支持；其他非标量广播仍不支持**”；R88 “rank-3 BN→逐点链”限制同步为“**Relu、Add/Sub/Mul（标量/双 ncl1d）与通道偏置 `[C,1]`/`[1,C,1]` 现支持，其他非标量广播仍不支持**”。raw 物理布局要求仍如 R88（`_broadcast_nonconst` 的 exact 匹配等）未改。
- 仅主机/离线：**无设备证据**；未触设备/adb/su/NPU；**不得写 device proven**。

## 3. 主机回归（全部 RC=0，59 条目 + QA 26/26）

- 环境：TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r90`（`logs/`、`results.txt`、`run_all.sh`）；fixtures 临时只读 symlink `models/prepared`、`models/onnx`、`models/golden/*.npz`、`tools/fsr4/tests`（指主仓；`models/golden/` 逐文件 symlink，跑后删除）。
- py_compile PASS（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_bcast.py`、`tools/test_xmnpu_onnx_ncl1d_act.py`、`tools/test_xmnpu_onnx_bn1d.py`）。
- 目标/新增：`test_xmnpu_onnx_ncl1d_bcast.py` **38/38 PASS**（正例 26：Add/Sub/Mul × `[C,1]`/`[1,C,1]` × N=1/2 × C=1/5/8/16(对齐)/17(非对齐) × 奇偶 L（Conv1d 上游）；常量在前 `Add(bias,conv)`/`Sub(bias,conv)`；GAP1d→Add（L=1）；BN1d→Add；Conv1d→BN1d(fold)→Add；MaxPool1d→Mul；回归标量 Add/Sub/Mul、双 ncl1d Add、Conv1d→Relu；正例最大误差 0.013078（f16 容差 ATOL=2e-02）；负例 12：`[C,L]`/`[1,C,L]`/`[N,C,1](N>1)`/`[1,1,L]`/`[1,C](C==L)`/rank-1 `[C](C==L)`/`[C](C!=L)`/`[3,1]`/`[1,3,1]` C 不匹配/f64 bias/rank-5/NLC-NCL 混用；独立 numpy fp32 参考 + `GC.interpret`）。
- R84–R89 回归保持：ncl1d_act 23/23；bn1d 41/41；gmp1d 76/76；globalmaxpool 86/86；pool1d 144/144；gap1d 111/111（max_abs=0.000464）；io_ncl1d 52/52；IR 36/36（registry 87）；lowering 311/311；lowering_extra 65/65。
- conv/ct：conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35。
- 算子/图：range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13。
- 守卫/计划：guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17/17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17（ok=17 bad=0）。
- int8/编译：onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS，FAILS []，35.1s**。

## 4. 计数（main ff 后实测）

- root：tools **292** py（+1：`test_xmnpu_onnx_ncl1d_bcast.py`）；notes **376** md / **379** files（+3 md：`xmnpu-p1-ncl1d-bcast.md`、本同步记录，及 `xmnpu-p1-ncl1d-act.md`/`xmnpu-p1-bn1d.md` 为既有更新）。
- sdk：tools 292 py；notes 376 md / 379 files；`git ls-files sdk/xmnpu` **815 files / 21,000,000 B**；`find sdk/xmnpu -type f` **1,547 files / 300,000,000 B**；`du -sb sdk/xmnpu` **300,000,000 B**。
- 基线（main `eb08fcf`，Round89）：root tools 291 py；notes 375 md/378 files；sdk tracked 812 files/20,480,482 B；find 1,544 files/298,893,845 B；du 298,958,537 B。
- SDK 增量：tracked +3 新文件（`tools/test_xmnpu_onnx_ncl1d_bcast.py`、`notes/xmnpu-p1-ncl1d-bcast.md`、`notes/xmnpu-p3-sdk-sync-20261226-r90.md`）；镜像更新/新增覆盖 root 本轮改动（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_bcast.py`、`notes/xmnpu-p1-ncl1d-bcast.md`、`notes/xmnpu-p1-ncl1d-act.md`、`notes/xmnpu-p1-bn1d.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p3-sdk-sync-20261226-r90.md`）；SDK `README.md`/`CHANGELOG.md`、root `README.md` 新增 Round90 节；root/sdk 数字均已实测。
- 同步范围：root `README.md`、`notes/xmnpu-toolchain-status.md` §144、`notes/xmnpu-v1-acceptance.md` Round90 条目、`notes/xmnpu-p1-ncl1d-bcast.md`、`notes/xmnpu-p1-ncl1d-act.md`、`notes/xmnpu-p1-bn1d.md`、本记录；SDK `README.md`/`CHANGELOG.md`；镜像 `sdk/xmnpu/tools/xmnpu_lowering.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_ncl1d_bcast.py`、`sdk/xmnpu/notes/xmnpu-p1-ncl1d-bcast.md`、`sdk/xmnpu/notes/xmnpu-p1-ncl1d-act.md`、`sdk/xmnpu/notes/xmnpu-p1-bn1d.md`、`sdk/xmnpu/notes/xmnpu-toolchain-status.md`、`sdk/xmnpu/notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261226-r90.md`。

## 5. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。
- 仅 rank-3 NCL `[N,C,L]` f16 `Add`/`Sub`/`Mul` 通道偏置广播（常量 `[C,1]`/`[1,C,1]`，任一操作数位置，Sub 保持 ONNX 顺序）+ 既有标量/双 ncl1d 同形；**其他非标量广播仍不支持**（位置/批次广播 fail-closed）；rank-2/rank-3 NLC/rank-4 不变；rank-5、f64/f32 compile、动态 shape、NLC-NCL 混用 fail-closed。
- 物化缓冲按 `N*L*Cp` 增长（每通道行 `N*L` 重复，完整 NHWC f16 缓冲）；无 stride-0 TMA；填充通道 `[C,Cp)` 置零，下游只读 C 通道。
- 无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改（LOWERING_OPS 49、IR registry 87）。
- 未改其他 worktree/分支；未改 R72–R89 计数校准历史与 AGENTS §5；夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean。
