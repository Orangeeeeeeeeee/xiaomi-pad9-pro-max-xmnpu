# Round 78 文档 / SDK 同步记录（P1 Gemm rank-2 M>1 完整 C / 行广播 C 主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r78`（工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r78`）
> 基线 / 主仓：`ec5bc87` · 集成：`ec5bc87` 之上 cherry-pick `qwen/gemm-full-c` 两提交 `10fe6d3` + `56e702a`（base `ea2496e`；3 files +181/-24；见 git log） · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 集成来源：Qwen 提交 `qwen/gemm-full-c`（base `ea2496e`），两个提交 `10fe6d3`（lowering + 测试）与 `56e702a`（笔记），3 files +181/-24（`tools/xmnpu_lowering.py` +25/-7、`tools/test_xmnpu_onnx_gemm_rank2_m.py` +41/-17、`notes/xmnpu-p1-matmul-batch.md` +115/-0），cherry-pick 到 main `ec5bc87` 无冲突（`tools/xmnpu_lowering.py` 自动合并），保留 Round74–Round77（Gemm/MatMul/CT1d/CumSum 等）全部内容。
- 能力：ONNX **Gemm rank-2 `M>1` 完整 `[M,N]` 矩阵 C 与 `[M,1]` 行广播 C** 主机 lowering（f16；复用 rank-2 MatMul/Gemm 的 1x1 conv GEMM 路径，一次 conv 产出 M 行）。
  - `tools/xmnpu_lowering.py`（rank-2 GEMM 分支 3 处 hunk）：
    - C 分流（M>1）：`OCp = _align(N)` 前移至 bias 块之前；新增 `elif csh == (M, N) or csh == (M, 1)` 分支：`row_bias = np.zeros((M, OCp), dtype=np.float32)`，`row_bias[:, :N] = beta * carr.reshape(M, -1)`（`[M,1]` 经 numpy 赋值广播到 N 列）；其余形状仍结构化 fail-closed（消息更新为 "supported: omitted, scalar, [N], [1,N] column broadcast, full [M,N] matrix, [M,1] row broadcast"）。
    - scratch 判定：`elif row_bias is not None and np.any(row_bias.astype(F16))` → conv 写 scratch（与列广播 bias 判定一致；全零 bias 仍直写 out_buf）。
    - 逐行 bias 相加：`bfull = self._const_f16_buf(row_bias.astype(F16))` 物化 `[M,OCp]` f16 常量缓冲（按 hex 缓存）；`self._emit("tile_add_f16", [conv_out, bfull], out_buf, len=M * OCp)` 逐元素相加；`stats["gemm_row_bias"]` 计数。
    - **行为不变**：列广播 C（标量/`[N]`/`[1,N]`，`_bias_broadcast(rows=M)`）、`M==1` C 处理、MatMul（无 C）、flatten 全窗口融合路径逐字节不变；无新 lowering 路径/新 ELF/内核/plan ABI。
  - `tools/test_xmnpu_onnx_gemm_rank2_m.py`：扩展 30→**46** 项——参考自检新增完整 `[M,N]` 与 `[M,1]` C 组合；正例 18 组（原 10 + 新 8：完整 C M=2/3/4/5、K=3/4/7、N=3/4/5、transB=0/1、alpha/beta 1/1、0.5/2、2/1；`[M,1]` 行广播 M=2/3/5、K=5/16、N=4/6/8、transB=0/1）；原「C 完整 [M,N] 被拒」负例改为 **importer 不可广播 C 负例**（`[2,4]` vs 输出 `[3,5]` → `E_SHAPE_INFER` "not broadcastable"）；其余负例（transA=1、B 非常量、B rank-3、A rank-3/4、K 不匹配）与 M==1 回归不变。
  - `notes/xmnpu-p1-matmul-batch.md`：头部列 `qwen/gemm-full-c` 分支；文末新增「扩展：Gemm rank-2 M>1 完整 [M,N] 矩阵 C 与 [M,1] 行广播 C」节（范围/实现/C 支持表/测试/数值与误差/限制 fail-closed/回归/复现/改动文件）。**集成时格式修正**：补齐上一节与本节之间缺失的换行及文件末尾换行（仅空白，不改内容）。

## 2. Gemm M>1 C 语义与限制（准确口径）

- 语义严格按 ONNX Gemm：`Y = alpha * A' @ B' + beta * C`；`A` rank-2 `[M,K]`（materialized，M>1）× `B` 常量 rank-2，`transA` 仅 0、`transB=0/1`；`C` 为常量 initializer。
- C 支持范围（M>1）：省略（`alpha*A@B`）、标量（列 bias `full(N, beta*scalar)`）、`[N]`/`[1,N]`（列广播 `_bias_broadcast(rows=M)`，不变）、**完整 `[M,N]`**、**`[M,1]` 行广播**（后两者：逐行 bias 矩阵 `[M,OCp]` f32→f16 常量缓冲 + `tile_add_f16`）；其他不可广播形状 importer `E_SHAPE_INFER` "not broadcastable" 拒绝。
- **数值/误差**：alpha 施加在权重（`W_mat * alpha`，padding 保持 0）；`beta*C` 先 f32 乘 beta，再 `astype(F16)` 物化常量缓冲，与 conv 输出经 `tile_add_f16` 相加 —— 相对参考存在**额外 f16 二次舍入**（与列广播 `_bias_broadcast` 的第二次舍入语义一致）。独立 numpy fp64 显式循环参考（不调用 `numpy.matmul`）对拍，atol=rtol=2e-2；**实测 18 组正例最坏 max_abs = 0.007977**（新增 full/rowm 组最大 0.005055；M==1 回归 ≤0.00041）。
- 常量缓冲：新增逐行 bias 常量缓冲 `M*OCp*2` 字节（f16，`OCp = _align(N)`）；不增加 smem 负担。
- **fail-closed（全部结构化诊断，无静默降级）**：
  - 不可广播 C → importer `E_SHAPE_INFER` "not broadcastable"；
  - `transA=1` → `E_LOWERING` "transA=1 unsupported"（不变）；
  - B 非常量（`E_LOWERING`）、B rank-3（`E_SHAPE_INFER`）、A rank>2（非 flatten）、batched Gemm（rank-3 输出）→ importer/lowering 结构化拒绝（不变）；
  - stock conv smem 不足且 M>1 → `E_LOWERING` "convgen rank-2 M>1 lowering is not wired"（不变；大 M/K/N 完整 C 仍受此限制）；
  - C 非常量 → `E_LOWERING` "C operand must be constant or omitted"（不变）。
- 无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动；未改其他 worktree/分支。

## 3. 主机回归（全部 RC=0，48 套件 + QA 26/26）

- 环境：TMPDIR `.tmp_flash_r78/`（日志 `logs/*.log`、总表 `results.txt`）；fixtures 仅临时只读 symlink `models/prepared`、`models/onnx`、`models/golden`（27 npz）、`tools/fsr4/tests/*.npz`（4 个），跑后全部删除；`artifacts` / `tools/mlvenv` 已链接。
- py_compile PASS（`xmnpu_ir.py`、`xmnpu_onnx_importer.py`、`xmnpu_lowering.py`、`xmnpu_graph_compiler.py`、`test_xmnpu_onnx_gemm_rank2_m.py`、`test_xmnpu_onnx_matmul_rank2_m.py`、`test_xmnpu_onnx_matmul_batch.py`、`test_xmnpu_convtranspose.py`、`test_xmnpu_onnx_convtranspose1d.py`、`test_xmnpu_onnx_convtranspose1d_batch.py`）。
- 新增/目标：gemm_rank2_m **46/46**（worst max_abs 0.007977）；matmul_rank2_m **24/24**；matmul_batch **19/19**；cumsum **24/24**。
- 回归保护（R71–R77）：convtranspose1d_batch **35/35**；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8。
- 守卫/基础：IR 36/36；lowering 311/311；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13 + diagnostic OK；guard 209/209（Ran 209 OK）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2（ulp_accum PASS、ulp_mobilenet PASS）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，本地 full-chain，errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（FAILS []，36.1s）。

## 4. 计数（main ff 后实测）

- root：tools **280 py**（本轮无新增 tools 脚本，仅扩展/修改既有测试）；notes **357 md / 360 files**（+1：本同步记录）。
- sdk/xmnpu：tools **280 py**；notes **357 md / 360 files**；`git ls-files sdk/xmnpu` **783 files / 19,805,962 B**；`find sdk/xmnpu -type f` **1,515 files / 298,219,325 B**（含未入库 `artifacts` 等）；`du -sb sdk/xmnpu` **298,282,437 B**。
- 基线（main `ec5bc87`，Round77）：tools 280 py；notes 356 md/359 files；sdk tracked 782/19,775,878 B；find 1,514/298,189,241 B；du 298,252,287 B。本轮 SDK 增量：tracked +1 新文件（本同步记录），既有镜像同步 7 个文件（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_gemm_rank2_m.py`、`notes/xmnpu-p1-matmul-batch.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、SDK `README.md`、SDK `CHANGELOG.md`）。
- 同步范围（root 与 `sdk/xmnpu/` 同相对路径）：`tools/{xmnpu_lowering.py,test_xmnpu_onnx_gemm_rank2_m.py}`、`notes/{xmnpu-p1-matmul-batch.md,xmnpu-toolchain-status.md（新增 §132）,xmnpu-v1-acceptance.md（新增 Round78 条目）,xmnpu-p3-sdk-sync-20261226-r78.md}`、SDK `README.md`/`CHANGELOG.md` 新增 Round78 节、root `README.md` 新增 Round78 节。
- 口径说明：main 的 `find`/`du` 含 `sdk/xmnpu/artifacts` 等未入库/被忽略目录；worktree 无该未入库内容但已链接 `artifacts` 在根（不在 sdk 下）。预存漂移（main `ec5bc87` 已存在、非本轮引入）：`sdk/xmnpu/tools/{test_xmnpu_fsr402_scale.py,test_xmnpu_int8_qadd.py,test_xmnpu_onnx_argmaxmin.py,test_xmnpu_onnx_gather_k64.py}` 与 `sdk/xmnpu/notes/{xmnpu-p1-sdk-sync-20261225-layernorm.md,xmnpu-p1-sdk-sync-20261225-negabs-layouts.md}` 与 root 不一致，本轮未改（保持范围外不动）。

## 5. 限制与未做

- **仅主机/离线**：未触设备/adb/su/NPU，未真机，未 push；不得写 device proven。
- Gemm rank-2 `M>1` 完整 `[M,N]`/`[M,1]` C 仅主机 lowering + GC `interpret` 数值验证；`transA=1`、B 非常量、B rank-3、A rank>2（非 flatten）、batched/rank-3 Gemm、C 非常量、stock conv smem 不足且 M>1（convgen rank-2 M>1）仍 fail-closed；新增常量缓冲 `M*OCp*2` 字节；存在额外 f16 二次舍入（实测 max_abs 0.007977）。
- 无新 ELF/ABI/plan/runtime/内核库/guard/preflight/阈值/默认行为/QA/waiver 改动；未改其他 worktree/分支；未改计数校准历史与 AGENTS §5。
- 夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean（仅本记录与提交）。
