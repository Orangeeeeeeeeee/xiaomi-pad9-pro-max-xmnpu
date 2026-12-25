# Round 87 文档 / SDK 同步记录（P1 rank-3 NCL f16 GlobalMaxPool Stage B 主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r87`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r87`）· 基线/主仓：`7bd7670`（Round86）· 集成：`qwen/gmp-rank3@f92887b`（父 `c5e6d21`；4 files +626/-33）cherry-pick 到 `7bd7670`，唯一冲突（`_init_state` rank-3 NCL 消费者元组），提交 `06d7c0d`；diff vs `7bd7670` 为 **4 files +629/-38** · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 来源 `git show --stat f92887b`：`tools/xmnpu_lowering.py` +83/-22（`_lower_gmp` 对 rank-3 路由 `_lower_gmp_rank3`、`_init_state` rank-3 NCL 消费者加入 `GlobalMaxPool`、`LOWERING_OPS` 说明与 hint 更新、模块 docstring）；`tools/test_xmnpu_onnx_gmp1d.py` +426 新建（76 用例）；`tools/test_xmnpu_onnx_globalmaxpool.py` +10/-6（rank-3 负例改成错误输出 shape 负例）；`notes/xmnpu-p1-globalmaxpool.md` +107/-5。
- **仅 cherry-pick `f92887b`，未 cherry-pick `c5e6d21`**：`c5e6d21` 是 rank-4 Stage A，main 已在 R86 `2ccb7e2` 合入；本增量只含 rank-3 Stage B 及其对 Stage A 代码的配合修改。
- 冲突：唯一文件 `tools/xmnpu_lowering.py` 两处 hunk 在 `_init_state` 的 rank-3 `ncl_lift` 消费者与注释。分支基线（父 `c5e6d21`）此处为 `("Conv", "ConvTranspose", "MaxPool", "AveragePool", "GlobalMaxPool")`，main（R84/R85 后）为五者（含 `GlobalAveragePool`）→ 按语义取**并集六者**：`("Conv", "ConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool")`（:479-480）；注释合并为 1-D pool / 1-D GAP / 1-D GMP NCL 说明（:471-475、:485-486）。提交 `06d7c0d`。
- 保留 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A 全部行为；`_lower_gmp` 的 rank-4 分支（:4665-4706）未改。
- 未改 `tools/xmnpu_ir.py`（registry 87、`EXTRA_OPS` 已有 `GlobalMaxPool`）、`tools/xmnpu_onnx_importer.py`（既有 `_pool_ctx`/`_op_GlobalMaxPool` 未改）、registry/guard/preflight/阈值/默认行为/ELF/kernel/runtime/plan ABI/QA/waiver。
- `LOWERING_OPS` 49 不变（`GlobalMaxPool` 已在 R86 注册，category `pool`）；IR registry 87 不变。

## 2. GlobalMaxPool Stage B 语义与限制

- 范围：ONNX `GlobalMaxPool` **rank-3 NCL `[N,C,L]` → `[N,C,1]` f16 主机 lowering（Stage B）**；静态 shape、N≥1、C≥1、L≥1；输出物理 NHWC `[N,1,1,Cp]`，`Cp=align16(C)`。
- 分发：`_lower_gmp`（:4639）对 `len(in_shape)==3` 在入口路由 `_lower_gmp_rank3`（:4662-4664）；rank-4 NCHW 路径保持不变（:4665-4706）。
- 实现：`_lower_gmp_rank3`（:4708-4759）校验输出 shape `[N,C,1]`、非正维度、要求输入为 ncl1d lifted buffer（`xr["ncl1d"]` 且 `rank==4, H==1`，物理 `[N,1,L,Cp]`，:4734-4739）、布局 `(N,W,C,Cp)==(N,L,C,Cp)`（:4741）、`Cp<=MAX_DIM`（:4747），然后发射 `xops.reduce(self, xr["buf"], out_buf, "max", N, L, Cp, dtype="f16")`（:4752）；`stats["reduce_ops"]+=1`；注册 ready 条目 `rank=4, N=N, H=1, W=1, C=C, Cp, logical_shape=(N,C,1,1), ncl1d=True, ncl_logical_shape=(N,C,1)`（:4757-4759），使 `io_entry`/`pack_input`/`unpack_output` 走 NCL 边界约定（逻辑 `[N,C,1]` / 物理 `[N,1,1,Cp]`）。
- 为何复用 reduce_f16：`xmnpu_kernels_pool.POOL_OPS=("maxpool_f16","avgpool_f16","gap_f16")`，无 gap-max 内核（`gap_f16` 仅 mean）；rank-3 NCL 复用 `xmnpu_ops.reduce_f16 mode="max"`（outer=N, D=L, inner=Cp），与 rank-4 GMP / ReduceMax axes={2,3} keepdims=1 同一原语，无需新 ELF/kernel/runtime/plan ABI。
- NaN/平局：与 ReduceMax 一致（`tile_max_f16 -> np.maximum`，NaN 传播；平局取首个）；测试覆盖 NaN 传播。
- 精度：max 在 f16 下逐位精确（不累加），与独立 numpy fp32 显式 max 参考 **max_abs=0.0**；f32 图输入经 staging 转 f16 后对拍。
- 输入路径：NCL 图输入经 `_init_state` 的 `ncl_lift`（六者，含 `GlobalMaxPool`）抬升为物理 NHWC `[N,1,L,Cp]`；链式 1-D pool / GMP 输出 ready 条目带 `ncl1d` 可继续消费；plain NLC rank-3 buffer、const NLC buffer 拒绝。
- const NLC 说明：测试中 const NLC 负例显式传 `fold_constants=False`；若 `fold_constants=True`，importer 会先做常量折叠，不进入 lowering 门禁（既有行为，不是本 op 新增）。集成后据此测试。
- 限制（fail-closed）：rank-5、f64、动态 shape、错误输出 shape、非正维度、plain NLC buffer、const NLC buffer（`fold_constants=False` 下）、rank-3 通道交换视图（Transpose `[0,2,1]` 等）、`Cp>MAX_DIM=65535`、输入缓冲区布局不匹配均结构化 `E_*` 拒绝（`E_LOWERING`/`E_SHAPE_INFER`/`E_DYNAMIC_SHAPE`）；`GlobalMaxPool` 无属性；不静默截断/忽略。
- 测试：新增 `tools/test_xmnpu_onnx_gmp1d.py` **76/76 PASS**（独立 numpy fp32 显式 max 参考；N/C/L 组合、C 对齐/padding、L=1、f32 staging、NaN 传播、链式幂等、io 契约；负例 rank5/f64/动态 shape/错误输出 shape/plain NLC/const NLC/通道交换视图；lowering 表断言）；旧 `tools/test_xmnpu_onnx_globalmaxpool.py` 保持 **86/86 PASS**（rank-3 负例改成错误输出 shape 负例）；全链路 `import_onnx -> lower_graph(f16) -> compile_graph -> interpret`。
- 仅主机/离线：**Stage B 真机未做**（`reduce_f16 max` 原语已在 ReduceMax 路径真机验证；本 op 复用该原语，仍需 lead 另排真机最小用例）；**不得写 device proven**。

## 3. 主机回归（全部 RC=0，56 条目 + QA 26/26）

- 环境：TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r87`（`logs/`、`results.txt`、`run_all.sh`）；fixtures 临时只读 symlink `models/onnx`、`models/prepared`、`models/golden/*.npz`、`tools/fsr4/tests`（指主仓，跑后删除）；`artifacts`、`tools/mlvenv`、`tools/npu/out` 为环境已链接。
- py_compile PASS（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_gmp1d.py`、`tools/test_xmnpu_onnx_globalmaxpool.py`、`tools/test_xmnpu_onnx_pool1d.py`、`tools/test_xmnpu_onnx_gap1d.py`、`tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`）。
- 目标/新增：globalmaxpool 86/86（max_abs=0.0）；gmp1d 76/76（max_abs=0.0）；pool1d 144/144（R85 仍在）；gap1d 111/111（R84 仍在）；io_ncl1d 52/52（R83 Stage C 仍在）；IR 36/36（registry 87）；lowering 311/311；lowering_extra 65/65。
- conv/ct：conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35。
- 算子/图：range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13。
- 守卫/计划：guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17/17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17（ok=17 bad=0）。
- int8/编译：onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS，FAILS []，35.7s**（一次通过）。

## 4. 计数（main ff 后实测）

- root：tools **289** py（+1：`test_xmnpu_onnx_gmp1d.py`）；notes **371** md / **374** files（+1 md：本同步记录）。
- sdk：tools 289 py；notes 371 md / 374 files；`git ls-files sdk/xmnpu` **806 files / 20,344,790 B**；`find sdk/xmnpu -type f` **1,538 files / 298,758,153 B**；`du -sb sdk/xmnpu` **298,822,537 B**（= find + 64,384）。
- 基线（main `7bd7670`，Round86）：root tools 288 py；notes 370 md/373 files；sdk tracked 804 files/20,284,319 B；find 1,536 files/298,697,682 B；du 298,761,952 B。
- SDK 增量：tracked +2 新文件（`tools/test_xmnpu_onnx_gmp1d.py`、`notes/xmnpu-p3-sdk-sync-20261226-r87.md`）；既有镜像同步 5 个文件（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_globalmaxpool.py`、`notes/xmnpu-p1-globalmaxpool.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`）；SDK `README.md`/`CHANGELOG.md`、root `README.md` 新增 Round87 节。
- 同步范围：root `README.md`、`notes/xmnpu-toolchain-status.md` §141、`notes/xmnpu-v1-acceptance.md` Round87 条目、本记录；SDK `README.md`/`CHANGELOG.md`；镜像 `sdk/xmnpu/tools/xmnpu_lowering.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_globalmaxpool.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_gmp1d.py`、`sdk/xmnpu/notes/xmnpu-p1-globalmaxpool.md`、`sdk/xmnpu/notes/xmnpu-toolchain-status.md`、`sdk/xmnpu/notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261226-r87.md`。

## 5. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。
- 仅 rank-3 NCL GlobalMaxPool f16 host lowering（rank-4 保留）；Stage B 真机未做（`reduce_f16 max` 原语已在 ReduceMax 路径真机验证；本 op 复用该原语，仍需 lead 另排真机最小用例）；rank-5/f64/动态 shape/错误输出 shape/plain NLC/const NLC（`fold_constants=False`）/rank-3 通道交换视图 fail-closed。
- 无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。
- 上游 `notes/xmnpu-p1-globalmaxpool.md` 保留分支基线历史表述（如回归表 pool1d 92/92、io_ncl1d 52/52）；main 集成态见 §2/§3。
- 未改其他 worktree/分支；未改 R72–R86 计数校准历史与 AGENTS §5；夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean。
