# Round 88 文档 / SDK 同步记录（P1 rank-3 NCL f16 BatchNormalization Stage A 主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r88`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r88`）· 基线/主仓：`d18f9fe`（Round87）· 集成：`qwen/bn1d@1422979`（父 `7bd7670`；3 files +821/-12）cherry-pick 到 `d18f9fe`，唯一冲突（`_init_state` rank-3 NCL 消费者元组），合并为**七者**，提交 `7d8db32`；diff vs `d18f9fe` 为 **3 files +821/-11** · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 来源 `git show --stat 1422979`：`tools/xmnpu_lowering.py` +88/-12、`tools/test_xmnpu_onnx_bn1d.py` +627 新建（41 用例）、`notes/xmnpu-p1-bn1d.md` +106 新建；**仅 cherry-pick `1422979` 单提交**，未 pick 该分支其它提交。
- 冲突：唯一文件 `tools/xmnpu_lowering.py`，三处 hunk 均在 `_init_state` rank-3 `ncl_lift` 消费者元组与注释（:471-486）。分支基线（父 `7bd7670`）为五者（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`），Qwen 补丁加入 `BatchNormalization`（其提交说明写 5→6）；main `d18f9fe` 远端已合入 R87 的 **六者**（含 `GlobalMaxPool`）。按语义取**并集七者**：`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`（:483-485），保留 R87 `GlobalMaxPool` 为 rank-3 NCL lift 消费者；注释合并为 1-D pool / 1-D GAP / 1-D GMP / 1-D BN 说明（:474-480、:488）。提交 `7d8db32`；diff vs `d18f9fe` 为 **3 files +821/-11**（比上游少 1 行删除，因保留 R87 GMP 注释行）。
- 保留 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A、R87 GMP rank-3 Stage B 全部行为；rank-4 BN 路径逐字节不变；`_lower_gap`/`_lower_gmp`/rank-4 BN 未改。
- 未改 `tools/xmnpu_ir.py`（registry 87、`EXTRA_OPS` 已含 `BatchNormalization`）、`tools/xmnpu_onnx_importer.py`（既有 `_op_BatchNormalization` 未改）、registry/guard/preflight/阈值/默认行为/融合框架/ELF/内核库/runtime/plan ABI/QA/waiver。`LOWERING_OPS` 49 不变（`BatchNormalization` 已在表内）；IR registry 87 不变。
- **无新 ELF/kernel/runtime/plan ABI**：复用既有 `dense_f16_f32`/`tile_mul_f32`/`tile_add_f32`/`dense_f32_f16` lowering 原语与既有 rank-3 NCL io 边界契约。

## 2. BatchNormalization rank-3 NCL 语义与限制

- 范围：ONNX `BatchNormalization` **rank-3 NCL `[N,C,L]` standalone（无相邻 Conv 可折叠）f16 主机 lowering（Stage A）**；推理 `training_mode=0`、静态 shape、`N>=1`、`C>=1`、`L>=1`、`spatial=1`、单输出 `Y`；`scale`/`B`/`mean`/`var` 为常量 `[C]`、dtype 与输入一致（既有 importer/IR 约束）。输出逻辑 `[N,C,L]`、物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`，`PAD_ALIGN=16`，H=1 物理 MFM 行布局）。
- 升维复用：`_init_state` rank-3 NCL 消费者（七者）将 BN 的 NCL 图输入 lift 到 rank-4 `[N,C,1,L]`、物理 `[N,1,L,Cp]`，standalone BN 在 lifted NHWC buffer 上以 `H=1, W=L` 跑与 rank-4 **完全相同的 f32 affine**；rank-3 与 rank-4 的物理 buffer 逐字节相同，未新增 rank-3 专用 kernel/plan。
- 公式：预计算 f32 `sc = scale / sqrt(var + eps)`、`sh = bias - mean * sc`（`tools/xmnpu_lowering.py:570-572`，rank-agnostic）；对 `x` 做 `y = x*sc + sh` 的 f32 affine：`dense_f16_f32 -> tile_mul_f32 -> tile_add_f32 -> dense_f32_f16`，full32 广播向量按 `N*H*W=N*L` 重复（`full32`，:2836-2840），**仅最终一次舍入回 f16**（:2835-2854）。
- `_lower_standalone_bn` 扩展（:2798-2862）：rank-4 走原 `_operand_ready_same`（路径不变）；rank-3 走 `_ncl_operand_ready_for_bn`（:2743-2796），`H=1,W=L`，`ncl1d=True`，共享同一 f32 affine emit；末尾 ready 注册按 `ncl1d` 分支（rank-3 记 `logical_shape=(N,C,1,W)` + `ncl_logical_shape=(N,C,L)`，:2856-2859），io_entry/pack_input/unpack_output 走既有 NCL 边界约定。
- `_ncl_operand_ready_for_bn` 只接受两种 ncl1d ready 约定：rank-4 lifted `[N,C,1,L]`（`H==1`，图输入 lift / Conv1d 输出 / standalone BN 输出）与 rank-3 GAP 输出 `[N,C,1]`（`H==W==L==1`，物理 `[N,1,1,Cp]`）；NLC rank-3、非 lifted buffer、几何 `(N,C,L)` 或 `Cp` 不匹配均 fail-closed（`E_LOWERING`/`E_SHAPE_INFER`），不静默重解释。
- **逐位一致**：测试确认 rank-3 `[N,C,L]` 与 rank-4 `[N,C,1,L]` 同仿射的物理输出**逐位一致**（`np.array_equal == True`，误差 0.0；`tools/test_xmnpu_onnx_bn1d.py`）。
- **rank-4 / 其他布局不变**：rank-4 NCHW standalone BN 与全部既有 rank-4/rank-3 NCL 算子行为保持不变；无融合框架改动。
- BN 折叠（相邻 Conv）：post-conv（`Conv -> BN` 折入 conv 权重/bias）与 pre-conv（`BN -> Conv`）折叠逻辑基线即 rank-agnostic（只改 conv 权重/bias），本提交未改；测试确认 rank-3 post-conv BN 折叠（`folded_bn=1`）与 `BN -> Conv1d` 数值正常；**不夸大**：折叠支持基线已有，新增的是无相邻 Conv 时的 standalone rank-3 路径。
- 限制（fail-closed，结构化 `E_*`，不崩溃/不静默截断/不忽略属性）：
  - rank-2 / rank-5 输入（`E_LOWERING`；rank-5 亦先被图输入 rank 门禁拒绝）；
  - NLC rank-3 `[N,L,C]` 输入（`_ncl_operand_ready_for_bn`，`E_LOWERING`，hint 指明改写 NCL）；
  - f64 / f32 compile（图输入须 f16；`unsupported dtype` 门禁）、动态 shape（`E_DYNAMIC_SHAPE`）；
  - `training_mode=1`（importer `E_ATTR_VALUE`，opset-13 schema 需 `validate=False` 构造才触达）、`spatial != 1`（`E_LOWERING`）、`epsilon < 0`（importer `E_ATTR_VALUE`）、extra outputs（importer/IR 处理，保持原状）；
  - `scale`/`B`/`mean`/`var` 长度 != C（`E_SHAPE_INFER`）、dtype != 输入 dtype（`E_DTYPE`）、非常量操作数（`E_LOWERING`）、声明与推理输出 shape 不符（`E_SHAPE_INFER`）、lifted buffer 几何/Cp 不匹配（`E_SHAPE_INFER`）。
- **BN→逐点（Relu/Add 等）链在 rank-3 当时不支持**（后续任务；Round 89 已补齐 Relu 与 Add/Sub/Mul 标量/双 ncl1d，其余非标量广播仍不支持）：`_lower_elementwise`/`_f32_activation_layout` 的 exact 匹配要求 rank-3 操作数，不接受 BN 输出的 rank-4 ncl1d lifted buffer（`_broadcast_nonconst` 要求 src/dst rank 相等）；本轮未改融合框架，测试以 `BN -> BN` 链（两 standalone）验证链式幂等。后续如需 BN→逐点，须扩展 elementwise 对 ncl1d rank-4 操作数的接受。
- 仅主机/离线：**无设备证据**；未触设备/adb/su/NPU；**不得写 device proven**。

## 3. 主机回归（全部 RC=0，57 条目 + QA 26/26）

- 环境：TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r88`（`logs/`、`results.txt`、`run_all.sh`）；fixtures 临时只读 symlink `models/prepared`、`models/onnx`、`models/golden/*.npz`、`tools/fsr4/tests`（指主仓；`models/golden/` 逐文件 symlink，跑后删除）；`artifacts`、`tools/mlvenv`、`tools/npu/out` 为环境已链接。首跑因 `models/golden` 仅有 `.gitkeep`（未 symlink 具体 `.npz`）导致 lowering/lowering_extra/model_lib/passes/memplan/onnx_int8/int8_* 缺 golden 失败，补只读 golden symlink 后全部重跑 PASS（无代码/测试改动）。
- py_compile PASS（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_bn1d.py`、`tools/test_xmnpu_onnx_globalmaxpool.py`）。
- 目标/新增：bn1d **41/41**（rank-3 vs rank-4 逐位一致；max_abs 0.000488–0.001953 for f16 参考；11 负例）；gmp1d 76/76；globalmaxpool 86/86；pool1d 144/144；gap1d 111/111（max_abs=0.000464）；io_ncl1d 52/52；IR 36/36（registry 87）；lowering 311/311；lowering_extra 65/65。
- conv/ct：conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35。
- 算子/图：range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13。
- 守卫/计划：guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17/17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17（ok=17 bad=0）。
- int8/编译：onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS，FAILS []，35.2s**。

## 4. 计数（main ff 后实测）

- root：tools **290** py（+1：`test_xmnpu_onnx_bn1d.py`）；notes **373** md / **376** files（+2 md：`xmnpu-p1-bn1d.md`、本同步记录）。
- sdk：tools 290 py；notes 373 md / 376 files；`git ls-files sdk/xmnpu` **809 files / 20,423,710 B**；`find sdk/xmnpu -type f` **1,541 files / 298,837,073 B**；`du -sb sdk/xmnpu` **298,901,601 B**（= find + 64,528）。
- 基线（main `d18f9fe`，Round87）：root tools 289 py；notes 371 md/374 files；sdk tracked 806 files/20,344,790 B；find 1,538 files/298,758,153 B；du 298,822,537 B。
- SDK 增量：tracked +3 新文件（`tools/test_xmnpu_onnx_bn1d.py`、`notes/xmnpu-p1-bn1d.md`、`notes/xmnpu-p3-sdk-sync-20261226-r88.md`）；镜像更新 3 个文件（`tools/xmnpu_lowering.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`）；镜像新增3 个 + 更新 3 共 6 个文件；SDK `README.md`/`CHANGELOG.md`、root `README.md` 新增 Round88 节；root/sdk 数字均已实测。
- 同步范围：root `README.md`、`notes/xmnpu-toolchain-status.md` §142、`notes/xmnpu-v1-acceptance.md` Round88 条目、`notes/xmnpu-p1-bn1d.md`（集成后行号/七者更新）、本记录；SDK `README.md`/`CHANGELOG.md`；镜像 `sdk/xmnpu/tools/xmnpu_lowering.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_bn1d.py`、`sdk/xmnpu/notes/xmnpu-p1-bn1d.md`、`sdk/xmnpu/notes/xmnpu-toolchain-status.md`、`sdk/xmnpu/notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261226-r88.md`。

## 5. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。
- 仅 rank-3 NCL standalone BN f16 host lowering（rank-4 保留）；rank-2/rank-5、NLC rank-3、f64/f32 compile、动态 shape、`training_mode=1`、`spatial != 1`、extra outputs 等 fail-closed；**BN→逐点（Relu/Add 等）链在 rank-3 当时不支持**（后续任务；Round 89 已补齐 Relu 与 Add/Sub/Mul 标量/双 ncl1d，其余非标量广播仍不支持）；BN 折叠仅基线能力（post-conv / BN→Conv1d 验证正常）。
- 无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改（LOWERING_OPS 49、IR registry 87）。
- 上游 `notes/xmnpu-p1-bn1d.md` 保留 Qwen 分支基线历史表述（worktree `qwen_bn1d`、分支基线 `7bd7670`、`5→6`、分支回归表），并在集成后行号/七者/集成提交处补注；main 集成态见 §1/§2/§3。
- 未改其他 worktree/分支；未改 R72–R87 计数校准历史与 AGENTS §5；夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean。
