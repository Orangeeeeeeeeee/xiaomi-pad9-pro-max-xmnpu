# Round 91 文档 / SDK 同步记录（P1 rank-3 NCL `[N,C,L]` f16 Pad 主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r91`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r91`）· 基线/主仓：`67acc35`（Round90）· 集成：仅 cherry-pick `qwen/pad1d@8102568` 单提交（父 `eb08fcf`；3 files +690/-5）到 `67acc35`，**自动合并无冲突**，提交 `887a788`；未 pick 基线 `eb08fcf`；diff vs `67acc35` 为 **3 files +690/-5** · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 来源 `git show --stat 8102568`：`tools/xmnpu_lowering.py` +105/-5、`tools/test_xmnpu_onnx_pad1d.py` +492 新建（65 用例）、`notes/xmnpu-p1-pad1d.md` +93 新建；**仅 cherry-pick `8102568` 单提交**，未 pick 其基线 `eb08fcf`（= Round89，已在 main，且 `qwen/pad1d` 分支未含 R90 bcast、main 有）。
- 冲突：无文本冲突。`git cherry-pick 8102568` 相对 `67acc35` 自动合并（R90 的 `_ncl1d_const_bias_buf` / `_lower_elementwise` `ncl1d_ctx` 与 Qwen 的 `_lower_pad` rank-3 NCL 分支、`_finish` buffer sizing 位于不同 hunk），提交 `887a788`。合并后逐项复核保留：
  - `_f32_activation_layout` **14 元组**（含 `ncl1d` 字段）、`_ready_after_f32_activation(..., ncl1d=...)`、`_lower_elementwise` 的 `ncl1d_ctx` 语义（R89 激活/Add-Sub-Mul）；
  - `_ncl1d_const_bias_buf`（R90 通道偏置 `[C,1]`/`[1,C,1]`）与 `_init_state` rank-3 `ncl_lift` 消费者**七者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`，R87 GMP1d、R88 BN1d 行为不变）；
  - R84 GAP1d、R85 Pool1d Stage B、R83 io_ncl1d Stage C、R87 GMP rank-3 Stage B、R88 BN1d Stage A、R89 ncl1d 激活/Add-Sub-Mul Stage A/B、R90 通道偏置全部既有路径；`_lower_pad` 的 rank-4 NCHW / rank-3 NLC / rank-2 NC 分支未改动。
- 未改 `tools/xmnpu_ir.py`（registry 87）、`tools/xmnpu_onnx_importer.py`、registry/guard/preflight/waiver/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA。`LOWERING_OPS` 49 不变；IR registry 87 不变。
- **无新 ELF/kernel/runtime/plan ABI**：复用既有 `copy2d` 与 `xmnpu_ops.pad_reflect` f16 原语，沿用既有 rank-3 NCL io 边界契约（pack_input/unpack_output）。

## 2. rank-3 NCL Pad 语义与限制

- 范围：ONNX **rank-3 NCL `[N,C,L]` f16 `Pad`** 主机 lowering；静态 shape、`N>=1`、`C>=1`、`L>=1`；输入逻辑 `[N,C,L]`、物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`）；输出逻辑 `[ON,OC,OL]` = `[N+n0+n1, C+c0+c1, L+l0+l1]`、物理 NHWC `[ON,1,OL,Cp_out]`（`Cp_out=align16(OC)`）。
- **pads 顺序**：`ncl1d_in`（peek 输入 ready entry：`ncl1d and rank==4 and H==1`）为真时按 **NCL 顺序** 解析 6 元 `pads=[n0,c0,l0,n1,c1,l1]`；否则沿用既有 **NLC 顺序** `[n0,l0,c0,n1,l1,c1]`（rank-2 NC / rank-3 NLC / rank-4 NCHW 行为字节不变）。
- **常量 0**：输出 buffer 零初始化后 copy2d——无 C pad 时逐 batch 拷 `rows=L, copy=Cp`（整行含输入 padding 通道）到 `Cp_out`；有 C pad 时逐 batch 拷 `rows=L, copy=C`（仅有效通道）到 `dst_off = ((n+n0)*OL + l0)*Cp_out + c0`，`Cp_out` 按输出通道数重对齐（如 C=16 无 C pad `Cp=16`；C=18→`Cp=32`，C pad 后 OC=18 仍 `Cp_out=32`）；padding 区与 C pad 通道保持 0。**N>4096 且 C pad 时** copy2d 节点数超上限 → `E_LOWERING`。
- **reflect（仅 L 轴）**：`pn0=pc0=pn1=pc1=0` 且 `pl0<L`、`pl1<L`，调 `XOPS.pad_reflect(N,1,L,Cp, pt=0, pl=pl0, pb=0, pr=pl1, dtype="f16")`；N/C 轴 pad 或 `pl0/pl1>=L` 一律 `E_LOWERING` fail-closed。
- **元数据保持**：输出 ready entry `{rank:4, N:ON, H:1, W:OL, C:OC, Cp:Cp_out, logical_shape:out_shape, ncl1d:True, ncl_logical_shape:(ON,OC,OL)}`，下游 Conv1d/Pool1d/GlobalAveragePool/GlobalMaxPool/Activation/BN1d 与图输出（Stage C `pack_input`/`unpack_output` rank-3 NCL）兼容。
- **修复**：`_lower_pad` rank-3 NCL 输入校验 tuple 顺序 bug——`(r["N"], r["W"], r["C"]) != (N, L, C)`（`r["W"]` 是物理 L、`r["C"]` 是 C）；`_finish` rank-3 输出物理 buffer sizing：`r.get("ncl1d")` 时 `nb *= N*W*Cp`（而非 `shape[0]*shape[1]*Cp`），避免 C 重对齐时 buffer 欠配。
- 校验/错误码：`mode=edge` → `E_LOWERING`；`constant_value!=0` → `E_LOWERING`；负 pads → `E_ATTR_VALUE`（importer 拦截；lowering 侧 `min(all_pads)<0` 亦 `E_LOWERING`）；rank-5 → `E_LOWERING`；f64 → `E_DTYPE`（`E_`）；动态 shape fail-closed；reflect 且 N/C 轴 pad≠0 或 `pl>=L` → `E_LOWERING`；输出 shape 与 pads 期望不符 → `E_SHAPE_INFER`。NLC↔NCL 混用（NLC 输入被 NCL Pad/下游使用等）保持 fail-closed。
- 限制（不夸大）：仅 rank-3 NCL f16 Pad；`edge`、`constant_value≠0`、N/C 轴 reflect、动态 shape、rank-5、f64 均不支持（fail-closed）；N>4096 且 C pad 受 copy2d 节点上限约束；C pad 物化完整 NHWC 缓冲（每 batch 一个 copy2d）；其余既有 Pad 行为（rank-2/3 NLC/4）不变。
- 仅主机/离线：**无设备证据**；未触设备/adb/su/NPU；**不得写 device proven**。

## 3. 主机回归（全部 RC=0，61 条目 + QA 26/26）

- 环境：TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r91`（`logs/`、`results.txt`、`run_all.sh`）；fixtures 临时只读 symlink `models/prepared`、`models/onnx`、`models/golden/*.npz`、`tools/fsr4/tests`（指主仓；跑后删除）。
- py_compile PASS（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_pad1d.py`、`tools/test_xmnpu_onnx_ncl1d_bcast.py`、`tools/test_xmnpu_onnx_ncl1d_act.py`、`tools/test_xmnpu_onnx_bn1d.py`）。
- 目标/新增：`tools/test_xmnpu_onnx_pad1d.py` **65/65 PASS**（独立 numpy fp32 参考 + `GC.interpret` 对拍、`pack_input` staging 逐位；实测最大绝对误差 **0.011920**，atol 2e-2、Cp 重对齐 3e-2；正例覆盖 N=1/2、C 对齐(16)/非对齐(3)、奇偶 L、L 双侧非对称 pad、N pad、C pad（含 16→32 重对齐）、constant 0、reflect-L 正例、链 Conv1d→Pad→Conv1d/Relu/MaxPool1d/AveragePool1d/BN1d；负例 edge/nonzero const/负 pads/rank5/f64 断言错误码）。
- R84–R90 回归保持：ncl1d_bcast 38/38；ncl1d_act 23/23；bn1d 41/41；gmp1d 76/76；globalmaxpool 86/86；pool1d 144/144；gap1d 111/111（max_abs=0.000464）；io_ncl1d 52/52；IR 36/36（registry 87）；lowering 311/311；lowering_extra 65/65。
- conv/ct：conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35。
- 算子/图：range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13。
- 守卫/计划：guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17/17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17（ok=17 bad=0）。
- int8/编译：onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS，FAILS []，37.1s**。

## 4. 计数（main ff 后实测）

- root：tools **293** py（+1：`test_xmnpu_onnx_pad1d.py`）；notes **379** md / **382** files（+2 md：`xmnpu-p1-pad1d.md`、本同步记录）。
- sdk：tools 293 py；notes 379 md / 382 files；`git ls-files sdk/xmnpu` **818 files / 20,594,020 B**；`find sdk/xmnpu -type f` **1,550 files / 299,007,383 B**；`du -sb sdk/xmnpu` **299,072,395 B**。
- 基线（main `67acc35`，Round90）：root tools 292 py；notes 377 md/380 files；sdk tracked 815 files/20,535,555 B；find 1,547 files/298,948,918 B；du 299,013,782 B。
- SDK 增量：tracked +3 新文件（`tools/test_xmnpu_onnx_pad1d.py`、`notes/xmnpu-p1-pad1d.md`、`notes/xmnpu-p3-sdk-sync-20261226-r91.md`）；镜像更新/新增覆盖 root 本轮改动（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_pad1d.py`、`notes/xmnpu-p1-pad1d.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p3-sdk-sync-20261226-r91.md`）；SDK `README.md`/`CHANGELOG.md`、root `README.md` 新增 Round91 节；root/sdk 数字均已实测。
- 同步范围：root `README.md`、`notes/xmnpu-toolchain-status.md` §145、`notes/xmnpu-v1-acceptance.md` Round91 条目、`notes/xmnpu-p1-pad1d.md`（沿用上游笔记）、本记录；SDK `README.md`/`CHANGELOG.md`；镜像 `sdk/xmnpu/tools/xmnpu_lowering.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_pad1d.py`、`sdk/xmnpu/notes/xmnpu-p1-pad1d.md`、`sdk/xmnpu/notes/xmnpu-toolchain-status.md`、`sdk/xmnpu/notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261226-r91.md`。

## 5. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。
- 仅 rank-3 NCL `[N,C,L]` f16 `Pad`；pads 顺序 NCL `[n0,c0,l0,n1,c1,l1]`；constant 0 与 reflect（仅 L 轴）；rank-2 NC/rank-3 NLC/rank-4 NCHW Pad 行为字节不变；`edge`/`constant_value≠0`/N-C 轴 reflect/负 pads/rank-5/f64/动态 shape/NLC↔NCL 混用 fail-closed；N>4096 且 C pad 受 copy2d 节点上限约束。
- 无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改（LOWERING_OPS 49、IR registry 87）。
- 未改其他 worktree/分支；未改 R72–R90 计数校准历史与 AGENTS §5；夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean。
