# Round 79 文档 / SDK 同步记录（P1 batched MatMul 常量 rank-3 B / 可选 A rank-2 广播主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r79`（工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r79`）
> 基线 / 主仓：`1a47bbd` · 集成：`1a47bbd` 之上 cherry-pick `qwen/matmul-b-rank3` 两提交 `43c5a8c` + `a0f0c8e`（base `ea2496e`；4 files +815/-58；见 git log） · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 集成来源：Qwen 提交 `qwen/matmul-b-rank3`（base `ea2496e`），两个提交 `43c5a8c`（lowering + 旧测试；2 files +150/-57）与 `a0f0c8e`（新测试 + 笔记；2 files +665/-1），合计 4 files **+815/-58**（`tools/xmnpu_lowering.py` +119/-43、`tools/test_xmnpu_onnx_matmul_batch.py` +31/-14、`tools/test_xmnpu_onnx_matmul_b3.py` +531 新建、`notes/xmnpu-p1-matmul-batch.md` +134/-1 原始）。cherry-pick 到 main `1a47bbd` 后 diff vs main 为 **4 files +813/-74**：`tools/xmnpu_lowering.py` +119/-43、`tools/test_xmnpu_onnx_matmul_b3.py` +531、`tools/test_xmnpu_onnx_matmul_batch.py` +31/-14、`notes/xmnpu-p1-matmul-batch.md` +132/-17；保留 Round74–Round78（Gemm 完整 C/行广播 C、CT1d、CumSum 等）全部内容。
- 冲突解决：`tools/xmnpu_lowering.py` 自动合并无冲突（仅 `_lower_matmul_batch` 区域 3 处 hunk：`B` 常量/rank 校验分流、逐 batch 权重与循环、输出 ready/notes）；Round78 的 rank-2 Gemm 改动未被触碰。`notes/xmnpu-p1-matmul-batch.md` 头尾 4 处冲突按「保留 Round78『Gemm 完整 C / 行广播 C』节 + 新增『扩展：batched MatMul 常量 rank-3 B』节」解决，合并复现命令与改动文件清单，新增「Round79 集成记录」并把 Qwen 节行号校准到集成后 main（`_lower_matmul_batch` :5509-5671），Qwen 节回归行的 `gemm_rank2_m` 由 30/30 更新为 46/46；文件现 545 行。
- 能力：ONNX **MatMul 常量 rank-3 B `[B,K,N]`（逐 batch 权重）+ 可选 A rank-2 广播** 主机 lowering（f16，复用既有 1x1 conv GEMM + `copy2d` 路径，逐 batch 独立 GEMM）。
  - `tools/xmnpu_lowering.py` `_lower_matmul_batch`（:5509-5671）：
    - B 形状：`b_rank3 = len(b_shape) == 3`（:5543）；`len(b_shape) not in (2,3)` → `E_SHAPE_INFER`（:5544-5548，消息 "need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights"）；B 非常量 → `E_LOWERING` "B operand must be a constant initializer (dynamic weights unsupported)"（:5539-5541）。
    - A 分流（:5551-5602）：A rank 须为 2 或 3；A rank-3 `[B,M,K]`（NLC 物理 `[B,M,Cp]`，`Cp=_align(K)`，`a_off = M*Cp`）；A rank-2 `[M,K]` 仅在 `b_rank3` 时允许（`a_shared=True`，:5601），直接复用物化好的 `[M,Cp]` 缓冲（广播到每个 batch，无抽取 copy2d），否则结构化 `E_LOWERING`；非 NLC/未物化 A 带 hint 拒绝。
    - B rank-3 校验（:5603-5623）：`B_b <= 0` → `E_SHAPE_INFER` "B batch dim %d must be >= 1"；rank-3 A 时 `B_b != B` → `E_SHAPE_INFER` "B batch dim %d != A batch dim %d"；`K_b != K or N_b != N` → `E_SHAPE_INFER` "B shape %r incompatible with A K=%d / output N=%d"；`B_raw = self._const_array(b_name).astype(np.float32)`（:5616）。
    - 逐 batch 权重（:5626-5635）：`_wconv_b(b)` 构造 `[OCp,1,1,Cp]` f32 缓冲，`w[:N,0,0,:K] = B_raw[b].T`（转置为 conv 权重布局），padding 置零，`.astype(F16)`；rank-2 B 仍走共享 `w16_shared`（字节不变）。
    - 逐 batch 循环（:5637-5656）：A rank-3 时 `_copy2d` 从 `src_off=b*M*Cp` 抽取该 batch 的 `[M,Cp]` 到 `xinb_%s` scratch；A rank-2 广播时 `xin_buf = ar["buf"]`；`_emit_stock_conv(xin_buf, w16, M, 1, Cp, OCp, 1, 1, 0, bout_buf)` 做一次 1x1 conv GEMM（H=M,W=1,C=Cp,OC=OCp,KH=KW=1,pad=0）；`_copy2d` 把 `bout_buf` 拼到 `out_buf` 的 `dst_off=b*M*OCp`。
    - stock conv smem 不足（`_NeedConvGen`，:5649-5654）→ `E_LOWERING` "batched MatMul per-batch GEMM [M=%d,K=%d,N=%d] (Cp=%d,OCp=%d) exceeds stock conv smem and xmnpu_convgen batched GEMM is not wired for batched lowering"（convgen batched GEMM 未接入，保持 fail-closed）。
    - 输出（:5669-5671）：`ready[out] = {"buf": out_buf, "rank": 3, "N": B, "L": M, "C": N, "Cp": OCp, "logical_shape": out_shape}`；`stats["matmul_batch_nodes"]`（:5657）。
  - **行为不变**：rank-2 B 共享权重路径（`w16_shared`）、rank-2 MatMul（无 batch）、rank-2 Gemm 列广播/完整 C/行广播 C、flatten 全窗口融合路径逐字节不变；无新 lowering 路径/新 ELF/内核/runtime/plan ABI。
  - `tools/test_xmnpu_onnx_matmul_b3.py`（新建，531 行）：**30/30**——参考自检 2 项（独立 numpy fp64 显式 batch/row/col/k 循环累加，不调用 `numpy.matmul`；`_ref_b3`/`_ref_bcast` 与 `numpy.matmul` 交叉核对参考自身），正例 A rank-3 × B const rank-3 共 9 组（B=1/2/3、M=1/2/4/5、K=3/4/8/16、N=3/4/6/16，含混合量级/符号与不同种子 20261226/777），A rank-2 广播 × B rank-3 共 3 组（A=[3,4]/[2,3]/[1,3] × B=[2,4,5]/[3,3,4]/[2,3,4]），负例 7 项（B 非常量、B batch 不匹配 B_b=1 / B_b=3、B rank-4、A rank-4、batched Gemm、B rank-1），回归 3 项（A rank-3 × B rank-2 共享权重、A rank-2 × B rank-2 rank-2 路径、Gemm rank-2 M==1 lowers）。
  - `tools/test_xmnpu_onnx_matmul_batch.py`：第 10 项由「B rank-3 rejected」（`E_SHAPE_INFER` "need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights"）改为「B rank-3 supported numeric」正例（B=2,M=2,K=3,N=4，对拍显式循环 fp64 参考，max_abs=0.001987），**行为变更**（能力现已支持，非为变绿而改），docstring 同步更新；仍 **19/19**。
  - `notes/xmnpu-p1-matmul-batch.md`：头部列 `qwen/matmul-b-rank3` 分支；文末新增「扩展：batched MatMul 常量 rank-3 B（逐 batch 权重）与 A rank-2 广播」节（范围/实现/语义/布局/测试/数值与误差/限制 fail-closed/回归/复现/改动文件），并在「Round79 集成记录」中记录冲突解决与行号校准。

## 2. MatMul 常量 rank-3 B 语义与限制（准确口径）

- 语义严格按 ONNX MatMul（f16 lowering，输入/权重经 `_materialized`/常量规则）：
  - **A rank-3 `[B,M,K]` × B 常量 rank-3 `[B,K,N]`**：逐 batch 独立矩阵乘，输出 `[B,M,N]`；batch 维须相等（`B_K` 匹配），`K`/`N` 须匹配 A 的 K 与输出 N。
  - **A rank-2 `[M,K]` × B 常量 rank-3 `[B,K,N]`**：A 广播到每个 batch，输出 `[B,M,N]`（与 numpy `matmul` 语义一致：A broadcast + B stack）。
  - **rank-2 B `[K,N]`**：既有共享权重路径（`w16_shared`）逐字节不变；A 须为 rank-3（或 rank-2 输出 rank-2 的既有路径）。
- **物理布局（NLC）**：A rank-3 物化为 NLC `[B,M,Cp]`（`Cp = _align(K)`，16 对齐填充 0），A rank-2 广播物化 `[M,Cp]`；输出 NLC `[B,M,OCp]`（`OCp = _align(N)`）；逻辑输出 `[B,M,N]`。本 lowering 在 NLC 物理布局上工作，依赖既有 `rank`/`L`(M)/`C`(K 或 N)/`Cp` 与下游 batch-aware 消费者（既有约束）。
- **实现路径**：逐 batch 独立 **1x1 conv GEMM**（stock conv kernel，`_emit_stock_conv`，H=M,W=1,C=Cp,OC=OCp,KH=KW=1,pad=0）；B 每 batch 转置为 conv 权重 `Wconv_b[oc,0,0,k] = B[b][k,oc]`（f32→f16 常量缓冲 `[OCp,1,1,Cp]`，padding 置 0）；A rank-3 用 `copy2d` 按 `src_off=b*M*Cp` 逐 batch 抽取，A rank-2 广播复用同一 `[M,Cp]` 缓冲；每 batch 输出经 `copy2d` 拼到 `[B,M,OCp]` 的 `dst_off=b*M*OCp`。
- **数值/误差**：独立 numpy fp64 显式循环参考（不调用 `numpy.matmul`）对拍，atol=rtol=2e-2；**实测 12 组正例最坏 max_abs = 0.00341**（广播 A=[3,4] × B=[2,4,5]）；rank-3 A 组最坏 0.003273（B=2,M=2,K=16,N=16），B=2,M=4,K=8,N=6 为 0.003193，seed=777 为 0.002388；共享 B 回归 ≤0.001395；旧 batch 测试第 10 项 0.001987、既有最坏 0.006381（B=2,K=16,N=16，f16 累加顺序差异，非本轮引入）。
- **常量缓冲**：每 batch 权重常量缓冲 `OCp*Cp*2` 字节 + 输出区间；A rank-3 每 batch 抽取需要 scratch `[M,Cp]`（随批次数复用/分配，见既有 scratch 机制）；不增加 smem 负担。
- **fail-closed（全部结构化诊断，无静默降级）**：
  - B 非常量 → `E_LOWERING` "B operand must be a constant initializer (dynamic weights unsupported)"；
  - B rank 不在 {2,3}（rank<2 或 **rank>3**）→ `E_SHAPE_INFER` "batched MatMul B weight shape %r unsupported (need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights)"；
  - B rank-3 batch 维 ≤0 → `E_SHAPE_INFER` "B batch dim %d must be >= 1"；
  - B rank-3 与 rank-3 A 的 batch 不匹配 → `E_SHAPE_INFER` "B batch dim %d != A batch dim %d (rank-3 B per-batch weights require matching batch dims)"（B=3 vs A batch=2 在 importer 即 `E_SHAPE_INFER` "batch dims are not broadcastable"）；
  - B K/N 与 A K / 输出 N 不匹配 → `E_SHAPE_INFER`；
  - A rank>3（rank-4 等）→ `E_LOWERING` "A operand %r rank %d unsupported for batched MatMul (need rank-3 [B,M,K], or rank-2 [M,K] with rank-3 B)"；
  - A rank-2 且 B rank-2（试图输出 rank-3）→ `E_LOWERING`（"A operand %r rank-2 cannot produce rank-3 output %r"）；
  - A 非 NLC/未物化 → `E_LOWERING` 带 hint（"MatMul broadcast A must be a rank-2 [M,K] tensor materialized as [M,Cp]" 等）；
  - 单 batch 1x1 conv smem 超限（`_NeedConvGen`）→ `E_LOWERING` "… exceeds stock conv smem and xmnpu_convgen batched GEMM is not wired for batched lowering"（**convgen batched GEMM 未接入**，保持 fail-closed）；真实大几何受此限制；`xmnpu_convgen batched GEMM` 仅有 Phase2 模板检查/既有路径，不改动；
  - batched Gemm（`Gemm` 输出 rank-3 / A 或 B rank-3）→ importer `E_SHAPE_INFER` "Gemm requires 2-D A and B"（不变）；
  - 动态/运行时 B 权重（非 initializer）一律拒绝；A 动态输入仅在 NLC 物化后走既有 conv GEMM。
- 无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动；未改其他 worktree/分支；无设备侧操作。

## 3. 主机回归（全部 RC=0，49 套件 + QA 26/26）

- 环境：TMPDIR `.tmp_flash_r79/`（日志 `logs/*.log`、总表 `results.txt`、脚本 `run_all.sh`）；fixtures 仅临时只读 symlink `models/prepared`、`models/onnx`、`models/golden`（27 npz）、`tools/fsr4/tests/*.npz`（4 个），跑后全部删除；`artifacts` / `tools/mlvenv` 已链接。
- py_compile PASS（`xmnpu_ir.py`、`xmnpu_onnx_importer.py`、`xmnpu_lowering.py`、`xmnpu_graph_compiler.py`、`test_xmnpu_onnx_matmul_b3.py`、`test_xmnpu_onnx_matmul_batch.py`、`test_xmnpu_onnx_gemm_rank2_m.py`、`test_xmnpu_onnx_matmul_rank2_m.py`）。
- 新增/目标：**matmul_b3 30/30**（max_abs 0.00341）；matmul_batch **19/19**；gemm_rank2_m **46/46**；matmul_rank2_m **24/24**；cumsum **24/24**。
- 回归保护（R71–R78）：convtranspose1d_batch **35/35**；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8。
- 守卫/基础：IR 36/36；lowering 311/311；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13 + diagnostic OK；guard 209/209（Ran 209 OK）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2（ulp_accum PASS、ulp_mobilenet PASS）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，本地 full-chain，errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（FAILS []，35.6s）。

## 4. 计数（main ff 后实测）

- root：tools **281 py**（+1：新增 `tools/test_xmnpu_onnx_matmul_b3.py`）；notes **358 md / 361 files**（+1：本同步记录）。
- sdk/xmnpu：tools **281 py**；notes **358 md / 361 files**；`git ls-files sdk/xmnpu` **785 files / 19,872,621 B**；`find sdk/xmnpu -type f` **1,517 files / 298,285,984 B**（含未入库 `artifacts` 等）；`du -sb sdk/xmnpu` **298,349,162 B**。
- 基线（main `1a47bbd`，Round78）：tools 280 py；notes 357 md/360 files；sdk tracked 783 files/19,805,962 B；find 1,515 files/298,219,325 B；du 298,282,437 B。本轮 SDK 增量：tracked +2 新文件（`tools/test_xmnpu_onnx_matmul_b3.py`、`notes/xmnpu-p3-sdk-sync-20261226-r79.md`），既有镜像同步 7 个文件（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_matmul_batch.py`、`notes/xmnpu-p1-matmul-batch.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、SDK `README.md`、SDK `CHANGELOG.md`）。
- 同步范围（root 与 `sdk/xmnpu/` 同相对路径）：`tools/{xmnpu_lowering.py,test_xmnpu_onnx_matmul_b3.py（新建）,test_xmnpu_onnx_matmul_batch.py}`、`notes/{xmnpu-p1-matmul-batch.md,xmnpu-toolchain-status.md（新增 §133）,xmnpu-v1-acceptance.md（新增 Round79 条目）,xmnpu-p3-sdk-sync-20261226-r79.md（新建）}`、SDK `README.md`/`CHANGELOG.md` 新增 Round79 节、root `README.md` 新增 Round79 节。
- 口径说明：main 的 `find`/`du` 含 `sdk/xmnpu/artifacts` 等未入库/被忽略目录；worktree 无该未入库内容但已链接 `artifacts` 在根（不在 sdk 下）。预存漂移（main `1a47bbd` 已存在、非本轮引入）：`sdk/xmnpu/tools/{test_xmnpu_fsr402_scale.py,test_xmnpu_int8_qadd.py,test_xmnpu_onnx_argmaxmin.py,test_xmnpu_onnx_gather_k64.py}` 与 `sdk/xmnpu/notes/{xmnpu-p1-sdk-sync-20261225-layernorm.md,xmnpu-p1-sdk-sync-20261225-negabs-layouts.md}` 与 root 不一致，本轮未改（保持范围外不动）。

## 5. 限制与未做

- **仅主机/离线**：未触设备/adb/su/NPU，未真机，未 push；不得写 device proven。
- MatMul 常量 rank-3 B / A rank-2 广播仅主机 lowering + GC `interpret` 数值验证（f16）；B 非常量、B rank>3/rank<2、B 形状/batch 不匹配、A rank>3、A rank-2 非 NLC、rank-3 A 与 B batch 不匹配、batched Gemm、单 batch conv smem 超限（convgen batched GEMM 未接入）仍 fail-closed；rank-2 A 广播需 A 为 NLC 物化；输出依赖下游 batch-aware 消费者（既有约束）；逐 batch 权重常量缓冲/抽取 scratch 随 B 线性增长。
- 无新 ELF/ABI/plan/runtime/内核库/guard/preflight/阈值/默认行为/QA/waiver 改动；未改其他 worktree/分支；未改计数校准历史与 AGENTS §5。
- 夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean（仅本记录与提交）。
