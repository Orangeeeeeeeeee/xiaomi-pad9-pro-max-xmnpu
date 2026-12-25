# Round 77 文档 / SDK 同步记录（P1 CumSum 常量轴主机 MVP 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r77`（工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r77`）
> 基线 / 主仓：`4b0553e` · 集成：`4b0553e` 之上 cherry-pick `qwen/cumsum-mvp@0c98c67`（单提交，无冲突；见 git log） · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 集成来源：Qwen 提交 `qwen/cumsum-mvp@0c98c67`（base `ea2496e`；6 files +608/-4；`tools/xmnpu_lowering.py` 自动合并无冲突）cherry-pick 到 main `4b0553e`，保留 Round74–Round76（Gemm/MatMul/CT1d 等）全部内容。
- 能力：ONNX **CumSum** 常量轴主机 MVP（importer + IR/interpret）：
  - `tools/xmnpu_ir.py`：`CUMSUM_DTYPES = {f32, f16, f64, i32, i64, u32, u64}`（ONNX T ∩ IR；bfloat16 缺席，如实 `E_DTYPE` 拒绝）；`EXTRA_OPS` 增 `CumSum`（IR registry **84→85**）；`OP_CATEGORY["CumSum"]="reduce"`；共享 `cumsum_host(x, axis, exclusive, reverse)`（镜像 `onnx.reference.ops.op_cum_sum`：reverse 先翻转、exclusive 零首元素、dtype=x.dtype 累加）；`Graph.interpret` 增 CumSum 分支。
  - `tools/xmnpu_onnx_importer.py`：`_op_CumSum` handler（`axis` 必须常量标量 int32/int64、负轴按 rank 归一化、`rank>=1`、`exclusive`/`reverse` 仅 0/1、`X` dtype 属 `CUMSUM_DTYPES`、输出 shape 与 X 相同；动态/非标量/越界/未知属性/非法输入数均结构化诊断；常量全输入折叠）；移除 `_UNSUPPORTED_HINTS` 过时 CumSum 条目。
  - `tools/xmnpu_lowering.py`：CumSum 显式 fail-closed `E_LOWERING`（无设备/kernel/runtime cumsum ABI；不进入 plan lowering）。
- 新增 `tools/test_xmnpu_onnx_cumsum.py` **24/24**（正例：rank1/2/3 正负 axis、exclusive/reverse 四组合、axis 维长 1、f32/f16/f64/i32/i64/u32、axis i32/i64、常量 fold；独立 numpy 参考 + `onnx.reference.ReferenceEvaluator` 对拍；负例：动态 axis、越界 axis、rank0、bool/i8、float axis、非标量 axis、exclusive=2、reverse=-1、未知属性、1/3 输入；lowering fail-closed）。
- 更新 `tools/test_xmnpu_ir.py`：注册表计数 84→85（两处）+ CumSum 断言（在 IR_OPS/IMPLEMENTED_OPS、`op_is_lowerable=False`）。
- 文档：`notes/xmnpu-p1-cumsum.md`（范围/语义/诊断/实现/测试/限制）；本记录。
- 当前 v1 op 子集已包含 CumSum 主机 MVP（importer + IR interpret）；**不是**设备执行能力；Round76 记录中“CumSum 不在 v1 op 子集内（`CumSum is outside the current v1 op subset` 拒绝）”的说明已过时，已在本轮加注更正。

## 2. 主机回归（全部 RC=0，46 套件 + QA 26/26）

- 环境：TMPDIR `.tmp_flash_r77/`（日志 `logs/*.log`、总表 `results.txt`）；fixtures 仅临时只读 symlink `models/prepared`、`models/onnx`、`models/golden`（27 npz）、`tools/fsr4/tests/*.npz`（4 个），跑后全部删除；`artifacts` / `tools/mlvenv` / `tools/npu/out` 已链接。
- py_compile PASS（`xmnpu_ir.py`、`xmnpu_onnx_importer.py`、`xmnpu_lowering.py`、`test_xmnpu_ir.py`、`test_xmnpu_onnx_cumsum.py`）。
- 新增/算子：cumsum **24/24**；IR **36/36（registry 85）**；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13 + diagnostic OK。
- 回归保护（R71–R76）：convtranspose1d_batch **35/35**；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；matmul_batch 19/19；matmul_rank2_m 24/24；gemm_rank2_m 30/30。
- 守卫/基础：lowering 311/311；passes 35/35；guard 209/209（Ran 209 OK）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2（ulp_accum PASS、ulp_mobilenet PASS）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，本地 full-chain，errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（FAILS []，35.5s）。
- 说明：计划清单中的 `matmul_b3 30` 与 `matmul_bcast 37` 在 main `4b0553e` 上不存在（仅存在于未集成分支 `qwen/matmul-b-rank3` / `qwen/matmul-b-broadcast`，非 Round76 基线），本轮未运行、不纳入 46 套件。

## 3. 计数（main ff 后实测）

- root：tools **280 py**（+1 新 CumSum 测试）；notes **356 md / 359 files**（+2：`notes/xmnpu-p1-cumsum.md`、本同步记录）。
- sdk/xmnpu：tools **280 py**；notes **356 md / 359 files**；`git ls-files sdk/xmnpu` **782 files / 19,778,000 B**；`find sdk/xmnpu -type f` **1,514 files / 298,340,000 B**（含未入库 `artifacts` 等）；`du -sb sdk/xmnpu` **298,403,000 B**。
- 基线（main `4b0553e`，Round76）：tools 279 py；notes 354 md/357 files；sdk tracked 779/19,727,554 B；find 1,511/298,140,917 B；du 298,203,811 B。本轮 SDK 增量：tracked +3 新文件（`test_xmnpu_onnx_cumsum.py`、`notes/xmnpu-p1-cumsum.md`、本同步记录），既有镜像同步 9 个文件（`xmnpu_ir.py`、`xmnpu_onnx_importer.py`、`xmnpu_lowering.py`、`test_xmnpu_ir.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p3-sdk-sync-20261226-r76.md`、SDK `README.md`、SDK `CHANGELOG.md`）。
- 同步范围（root 与 `sdk/xmnpu/` 同相对路径）：`tools/{xmnpu_ir.py,xmnpu_onnx_importer.py,xmnpu_lowering.py,test_xmnpu_ir.py,test_xmnpu_onnx_cumsum.py}`、`notes/{xmnpu-p1-cumsum.md,xmnpu-toolchain-status.md（新增 §131）,xmnpu-v1-acceptance.md（新增 Round77 条目）,xmnpu-p3-sdk-sync-20261226-r76.md（过时 CumSum 说明加注更正）,xmnpu-p3-sdk-sync-20261226-r77.md}`、SDK `README.md`/`CHANGELOG.md` 新增 Round77 节、root `README.md` 新增 Round77 节。
- 口径说明：main 的 `find`/`du` 含 `sdk/xmnpu/artifacts` 等未入库/被忽略目录；worktree 无该未入库内容但已链接 `artifacts` 在根（不在 sdk 下）。预存漂移（main `4b0553e` 已存在、非本轮引入）：`sdk/xmnpu/tools/{test_xmnpu_fsr402_scale.py,test_xmnpu_int8_qadd.py,test_xmnpu_onnx_argmaxmin.py,test_xmnpu_onnx_gather_k64.py}` 与 `sdk/xmnpu/notes/{xmnpu-p1-sdk-sync-20261225-layernorm.md,xmnpu-p1-sdk-sync-20261225-negabs-layouts.md}` 与 root 不一致，本轮未改（保持范围外不动）。

## 4. 限制与未做

- **仅主机/离线**：未触设备/adb/su/NPU，未真机，未 push；不得写 device proven。
- CumSum 仅 importer + IR/interpret 主机 MVP：常量标量 int32/int64 `axis`、静态 shape、`rank>=1`、`exclusive`/`reverse` 仅 0/1；动态/运行时 axis、非标量 axis、rank0、bfloat16 等 fail-closed；**无 plan lowering/设备/kernel/runtime**（显式 `E_LOWERING`）。
- 无新 ELF/ABI/plan/runtime/内核库/guard/preflight/阈值/默认行为/QA/waiver 改动；未改其他 worktree/分支；未改计数校准历史与 AGENTS §5。
- 夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean（仅本记录与提交）。
