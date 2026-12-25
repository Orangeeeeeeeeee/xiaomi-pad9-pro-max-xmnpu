# Round 86 文档 / SDK 同步记录（P1 rank-4 NCHW f16 GlobalMaxPool Stage A 主机 lowering 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r86`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r86`）· 基线/主仓：`753627a`（Round85）· 集成：`qwen/globalmaxpool@c5e6d21`（父 `00f008a`；3 files +547/-1）cherry-pick 到 `753627a`，唯一冲突，提交 `2ccb7e2`；diff vs `753627a` 为 **3 files +547/-1** · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 来源 `git show --stat c5e6d21`：`tools/xmnpu_lowering.py` +74/-1（新增 `_lower_gmp`、`LOWERING_OPS` 注册 GlobalMaxPool、dispatch 与 hint）；`tools/test_xmnpu_onnx_globalmaxpool.py` +361（新建，86 用例）；`notes/xmnpu-p1-globalmaxpool.md` +113（新建）。
- cherry-pick：唯一冲突位于 `tools/xmnpu_lowering.py` 的 `_lower_gap_rank3` 尾部与分支新增 `_lower_gmp` 之间（上游基线 `00f008a` 尚无 R84/R85 内容）；按语义并集解决：保留 HEAD 的 `_lower_gap`（:4562）/`_lower_gap_rank3`（:4588）与全部 R80–R85 行为，追加 `_lower_gmp`（:4638）与 dispatch（:6330）；hint（:6418）自动合并。
- 保留 R84 GAP1d 的 `_init_state` `ncl_lift` 消费者五者（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`；`GlobalMaxPool` 未加入）；`_lower_gap`/`_lower_gap_rank3`/`_materialize_gap`（:1578）未改。
- 未改 `tools/xmnpu_ir.py`（registry 87、`EXTRA_OPS` 已有 GlobalMaxPool，未动）、`tools/xmnpu_onnx_importer.py`（既有 `_pool_ctx`（:3945）/`_op_GlobalMaxPool`（:4092）未改）、registry/guard/preflight/阈值/默认行为/ELF/kernel/runtime/plan ABI/QA/waiver。
- `LOWERING_OPS` 48→**49**（新增 `GlobalMaxPool`，category `pool`）；IR registry 87 不变。

## 2. GlobalMaxPool Stage A 语义与限制

- 范围：ONNX `GlobalMaxPool` rank-4 NCHW `[N,C,H,W]` → `[N,C,1,1]` f16 主机 lowering；静态 shape、N≥1、C/H/W≥1；输出物理 NHWC `[N,1,1,Cp]`，`Cp=align16(C)`。
- 实现：`LOWERING_OPS` 注册（:198，category `pool`）；docstring（:49）；`_lower_gmp`（:4638-4698）逐项校验后调用 `xops.reduce(self, xr["buf"], out_buf, "max", N, H * W, Cp, dtype="f16")`（:4694），与 ReduceMax axes={2,3} keepdims=1 同一 `reduce_f16` 原语；`stats["reduce_ops"]+=1`；注册 ready buffer rank4 N,C,H=1,W=1 与逻辑 shape；dispatch（:6330）；hint（:6418）。
- 为何不用 GAP：`xmnpu_kernels_pool.POOL_OPS=("maxpool_f16","avgpool_f16","gap_f16")`，无 gap-max 内核，`gap_f16` 仅 mean；因此直接发射归约原语，无需新 ELF/kernel/runtime/plan ABI。
- NaN/平局：与 ReduceMax 一致（`tile_max_f16 -> np.maximum`，NaN 传播；NaN 位置与参考逐位一致，非 NaN 通道逐位一致；平局取首个）。
- 精度：max 在 f16 下逐位精确（不累加），与独立 numpy fp32 显式 max 参考 **max_abs=0.0**；f32 图输入经 staging 转 f16 后对拍。
- 布局：NCHW 图输入（物理 NHWC）；NHWC 图输入经 Transpose `[0,3,1,2]` 视图路由（同 GAP）；直接 NHWC 逻辑视图拒绝。
- 限制（fail-closed）：rank-3 NCL→`E_LOWERING`；rank-5→图输入 rank 门禁 `E_LOWERING`；f64→`E_LOWERING`；动态 shape→`E_DYNAMIC_SHAPE`；直接 NHWC 逻辑视图→`E_LOWERING`；错误输出 shape→`E_SHAPE_INFER`；非正维度→`E_SHAPE_INFER`；带属性→`E_ATTR_VALUE`；`Cp>MAX_DIM=65535`→`E_LOWERING`；输入缓冲区布局不匹配→`E_LOWERING`。
- 与 main 既有能力衔接：上游 note 基线 `00f008a` 的回归表（pool1d 92/92 等）为分支基线历史；合入后 main（R85 后）pool1d 144/144、gap1d 111/111、io_ncl1d 52/52 均回归通过；上游 note 原样引入（其“Stage A”仅指 GlobalMaxPool 本 op，不改变其他 op 状态）。
- 测试：新增 `tools/test_xmnpu_onnx_globalmaxpool.py` **86/86 PASS**（正例 shape N=1/2/3、C 对齐/padding、非方 H/W、H=1、W=1、D=1/D=49；负值/零/极值；NaN；f32 staging；NHWC-Transpose；链式幂等；io 契约；负例 rank5/rank3/f64/动态/错误输出 shape/属性/NHWC 视图；lowering 表断言）；全链路 `import_onnx -> lower_graph(f16) -> compile_graph -> interpret`。

## 3. 主机回归（全部 RC=0，55 条目 + QA 26/26）

- 环境：TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r86`（`logs/`、`results.txt`、`run_all.sh`）；fixtures 临时只读 symlink `models/onnx`、`models/prepared`、`models/golden/*.npz`、`tools/fsr4/tests`（指主仓，跑后删除）；`artifacts`、`tools/mlvenv`、`tools/npu/out` 为环境已链接。
- py_compile PASS（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_globalmaxpool.py`、`tools/test_xmnpu_onnx_pool1d.py`、`tools/test_xmnpu_onnx_gap1d.py`、`tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`）。
- 目标/新增：globalmaxpool 86/86（max_abs=0.0）；pool1d 144/144（R85 仍在）；gap1d 111/111（R84 仍在）；io_ncl1d 52/52（R83 Stage C 仍在）；IR 36/36（registry 87）；lowering 311/311；lowering_extra 65/65。
- conv/ct：conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35。
- 算子/图：range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13。
- 守卫/计划：guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17（ok=17 bad=0）。
- int8/编译：onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS，FAILS []，35.8s**（一次通过）。

## 4. 计数（main ff 后实测）

- root：tools **288** py（+1：`test_xmnpu_onnx_globalmaxpool.py`）；notes **370** md / **373** files（+2 md：`xmnpu-p1-globalmaxpool.md`、本同步记录）。
- sdk：tools 288 py；notes 370 md / 373 files；`git ls-files sdk/xmnpu` **804 files / 20,300,000 B**；`find sdk/xmnpu -type f` **1,536 files / 298,700,000 B**；`du -sb sdk/xmnpu` **298,764,090 B**（= find + 64,090）。
- 基线（main `753627a`，Round85）：root tools 287 py；notes 368 md/371 files；sdk tracked 801 files/20,228,510 B；find 1,533 files/298,641,873 B；du 298,705,963 B。
- SDK 增量：tracked +3 新文件（`tools/test_xmnpu_onnx_globalmaxpool.py`、`notes/xmnpu-p1-globalmaxpool.md`、`notes/xmnpu-p3-sdk-sync-20261226-r86.md`）；既有镜像同步 3 个文件（`tools/xmnpu_lowering.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`）；SDK `README.md`/`CHANGELOG.md`、root `README.md` 新增 Round86 节。
- 同步范围：root `README.md`、`notes/xmnpu-toolchain-status.md` §140、`notes/xmnpu-v1-acceptance.md` Round86 条目、本记录；SDK `README.md`/`CHANGELOG.md`；镜像 `sdk/xmnpu/tools/xmnpu_lowering.py`、`sdk/xmnpu/tools/test_xmnpu_onnx_globalmaxpool.py`、`sdk/xmnpu/notes/xmnpu-p1-globalmaxpool.md`、`sdk/xmnpu/notes/xmnpu-toolchain-status.md`、`sdk/xmnpu/notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261226-r86.md`。

## 5. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。
- 仅 rank-4 NCHW GlobalMaxPool f16 host lowering；Stage B 真机未做（`reduce_f16 max` 原语已在 ReduceMax 路径真机验证过；本 op 复用该原语，仍需 lead 另排真机最小用例）；rank-3 NCL/rank-5/f64/动态/NHWC 直接逻辑视图/错误 shape/属性 fail-closed。
- 无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。
- 上游 `notes/xmnpu-p1-globalmaxpool.md` 保留分支基线（`00f008a`）历史表述（如回归表 pool1d 92/92、io_ncl1d 52/52）；main 集成态见 §2/§3。
- 未改其他 worktree/分支；未改 R72–R85 计数校准历史与 AGENTS §5；夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean。
