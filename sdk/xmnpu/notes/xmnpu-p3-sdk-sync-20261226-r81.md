# Round 81 文档 / SDK 同步记录（P1 Range + OneHot 主机 MVP 集成）

> 日期：2026-12-26（Asia/Shanghai）· 分支：`flash/integrate-r81`（工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r81`）
> 基线 / 主仓：`7e0e513`（Round80）· 集成：`7e0e513` 之上 cherry-pick `qwen/range-onehot` 单提交 `5e3b62c`（父 `ea2496e`；7 files +1071/-7；见 git log） · 范围：**仅主机/离线**；未触设备/adb/su/NPU；不 push。

## 1. 本轮集成

- 集成来源：Qwen 分支 `qwen/range-onehot`（父 `ea2496e`，单提交 `5e3b62c`），**7 files +1071/-7**：`notes/xmnpu-p1-range-onehot.md` +76（新建）、`tools/test_xmnpu_ir.py` +10/-5、`tools/test_xmnpu_onnx_onehot.py` +349（新建）、`tools/test_xmnpu_onnx_range.py` +347（新建）、`tools/xmnpu_ir.py` +140/-2、`tools/xmnpu_lowering.py` +17、`tools/xmnpu_onnx_importer.py` +139/-1。
- cherry-pick 到 main `7e0e513` 后 diff vs main 仍为 **7 files +1071/-7**（语义解冲突未增净行）。**实际冲突 3 文件（多于预期）**，均按语义解决并保留 Round77 CumSum 与 Round79/R80 MatMul 能力：
  - `tools/test_xmnpu_ir.py`：registry 计数冲突。main 已有 Round77 CumSum（85），分支从 `ea2496e` 的 84 + Range/OneHot = 86；解为 **87**（`len(IR.IR_OPS) == 87`、`len(IM.IMPLEMENTED_OPS) == 87`，:383/:387；`set(IM.IMPLEMENTED_OPS) == set(IR.IR_OPS)` 保留）；CumSum 断言与 Range/OneHot host-only 断言均保留（Range/OneHot :422-428）。
  - `tools/xmnpu_ir.py`：4 处冲突。`EXTRA_OPS` 保留 `CumSum`（Round77）+ `Range`、`OneHot`（:545-546）；`OP_CATEGORY` 保留 `CumSum: reduce` + `Range: shape`、`OneHot: index`（:579-580）；`Graph.interpret` docstring 合并为 `ArgMin, TopK, CumSum, Range, and OneHot`；`Graph.interpret` 分支保留 CumSum（:1737）+ Range（:1764）+ OneHot（:1781）。
  - `tools/xmnpu_lowering.py`：`E_LOWERING` 链保留 CumSum（:6142）+ Range（:6149）+ OneHot（:6158），三者均显式 fail-closed。
  - `tools/xmnpu_onnx_importer.py`：自动合并无冲突（`_op_Range` :1429-1488、`_op_OneHot` :1490-1557；`RANGE_DTYPES`/`range_host`/`range_length`/`onehot_host` 导入；`_UNSUPPORTED_HINTS` 移除 Range/OneHot）。
- 集成后回归验证 CumSum（24/24）、MatMul batch=1 广播（37/37）、rank-3 B（30/30）、MatMul batch（19/19）、Gemm rank-2 M（46/46）、MatMul rank-2 M（24/24）等 Round77–R80 能力全部保留并通过。

## 2. Range / OneHot 语义与限制（准确口径）

- **Range（ONNX opset 13–17）**：`_op_Range`（`tools/xmnpu_onnx_importer.py:1429-1488`）；三个标量常量输入 `start`/`limit`/`delta`（共享类型 T，initializer 或折叠常量）→ 一维静态长度输出 `ceil((limit-start)/delta)`。
  - T 限 `RANGE_DTYPES`（`tools/xmnpu_ir.py:111`）`{f32, f64, f16, i16, i32, i64}`；f16 因 ONNX checker 接受且 reference 可计算（float64 中间量→cast）而支持；bf16/complex 以 `E_DTYPE` 拒绝。
  - 语义镜像 `onnx.reference`/`np.arange`：`range_length`（:258）计算静态长度，`range_host`（:237）以 `np.arange(...).astype(dtype)` 生成（负 step、整数截断、浮点 epsilon 对齐）。三输入非常量→`E_DYNAMIC_SHAPE`；任一非标量→`E_SHAPE_INFER`；`delta==0`→`E_ATTR_VALUE`；`length > max_numel`→`E_LIMIT`（分配前检查）；无属性（`stash_type` 为 opset 19+，按未知属性拒绝）。
  - 常量折叠为 IR const；折叠关闭或保留节点时 `Graph.interpret` 以 reference 语义重算。
- **OneHot（ONNX opset 16–17）**：`_op_OneHot`（`tools/xmnpu_onnx_importer.py:1490-1557`）；`indices`（i32/i64、静态 shape，值可动态）、`depth`（常量标量整数 >0）、`values`（常量一维长度 2 `[off,on]`，dtype 限 `ARITH_DTYPES`）。
  - 输出 `dtype = values.dtype`；`shape = indices.shape[:axis] + [depth] + indices.shape[axis:]`；`axis` 按 reference 归一化（默认 -1；负 axis `+rank+1`；合法范围 `[-(rank+1), rank+1]`）。
  - 负的 in-range indices 加 `depth` 回绕；仍越界者不命中任何 depth 位置（全 `off_value`）。`onehot_host`（`tools/xmnpu_ir.py:284`）镜像 reference `op_one_hot`。
  - 非常量 `depth`/`values`→`E_DYNAMIC_SHAPE`；`depth<=0`→`E_ATTR_VALUE`；`values` 非一维长度 2→`E_SHAPE_INFER`；`indices`/`depth` dtype 非 i32/i64→`E_DTYPE`；`axis` 越界→`E_ATTR_VALUE`；`indices` 动态 shape→`E_DYNAMIC_SHAPE`；输出 rank/numel 超限→`E_LIMIT`。动态 `indices` 保留节点 + `Graph.interpret`；全常量折叠。
- **IR / lowering**：registry **85→87**（Round77 CumSum 85 + Range/OneHot 2），`Range` 分类 `shape`、`OneHot` 分类 `index`，均非 lowerable；`Graph.interpret` 新增 Range（:1764）与 OneHot（:1781）分支；`xmnpu_lowering.py` 对 Range（:6149）与 OneHot（:6158）显式 fail-closed：
  - Range：`E_LOWERING` "lowering: Range is not supported by P1 plan lowering ... host IR/importer MVP exists (const-folded to a constant) but no device/kernel/runtime Range ABI is wired"（hint 指 host-only）；
  - OneHot：`E_LOWERING` "lowering: OneHot is not supported by P1 plan lowering ... host IR/importer MVP exists but no device/kernel/runtime OneHot ABI is wired"（hint 指 host-only）。
  - `_UNSUPPORTED_HINTS` 移除 Range/OneHot（不再报 unsupported-op hint）。
- **测试**：`tools/test_xmnpu_onnx_range.py` **19/19**、`tools/test_xmnpu_onnx_onehot.py` **21/21**（固定种子 20261226，对拍 `np.arange`/独立 numpy 参考/ONNX `ReferenceEvaluator`，最大误差 0 逐位一致；ReferenceEvaluator 仅在 ImportError 时跳过）；`tools/test_xmnpu_ir.py` **36/36**（registry 87 + Range/OneHot host-only 断言）；`tools/test_xmnpu_lowering.py` **311/311**。
- 无 plan lowering/设备/kernel/runtime/ELF/ABI/guard/preflight/waiver/阈值/默认行为改动；未触设备/adb/su/NPU；未改其他 worktree/分支。

## 3. 主机回归（全部 RC=0，52 条目 + QA 26/26）

- 环境：TMPDIR `.tmp_flash_r81/`（日志 `logs/*.log`、总表 `results.txt`、脚本 `run_all.sh`）；fixtures 仅临时只读 symlink（`artifacts`、`models/prepared`、`models/onnx`、`models/golden/*.npz` 27 个、`tools/fsr4/tests/*.npz` 4 个、`tools/npu/out` 既有构建产物），跑后全部删除；`tools/mlvenv` 已链接。
- py_compile PASS（`xmnpu_ir.py`、`xmnpu_lowering.py`、`xmnpu_onnx_importer.py`、`test_xmnpu_onnx_range.py`、`test_xmnpu_onnx_onehot.py`、`test_xmnpu_ir.py`）。
- 目标/新增：**range 19/19**；**onehot 21/21**；IR **36/36**；lowering **311/311**；cumsum **24/24**。
- MatMul/Gemm：matmul_bcast **37/37**；matmul_b3 **30/30**；matmul_batch **19/19**；gemm_rank2_m **46/46**；matmul_rank2_m **24/24**。
- Conv/CT：convtranspose1d_batch **35/35**；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8。
- 守卫/基础：passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13 + diagnostic OK；guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS（ulp_accum、ulp_mobilenet）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，errs=0）。
- QA：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（FAILS []，35.6s）。首次运行 25/26，仅 `fsr402_p0` 因工作树缺既有构建产物 `tools/npu/out/xmnpu_kgraph_run`（环境缺口，非代码回归）；临时只读 symlink main 的 `tools/npu/out` 后复跑 26/26 PASS，symlink 随后删除。

## 4. 计数（main ff 后实测）

- root：tools **284 py**（`find tools -maxdepth 1 -name '*.py'`，+2：`test_xmnpu_onnx_range.py`、`test_xmnpu_onnx_onehot.py`）；notes **361 md / 364 files**（+2：`xmnpu-p1-range-onehot.md`、本同步记录）。
- sdk/xmnpu：tools **284 py**；notes **361 md / 364 files**；`git ls-files sdk/xmnpu` **20,021,519 B / 791 files**；`find sdk/xmnpu -type f` **1,523 files / 298,434,882 B**（含未入库 `artifacts` 等）；`du -sb sdk/xmnpu` **298,498,456 B**。
- 基线（main `7e0e513`，Round80）：tools 282 py；notes 359 md/362 files；sdk tracked 787 files/19,942,524 B；find 1,519 files/298,355,887 B；du 298,419,249 B。本轮 SDK 增量：tracked +4 新文件（`tools/test_xmnpu_onnx_range.py`、`tools/test_xmnpu_onnx_onehot.py`、`notes/xmnpu-p1-range-onehot.md`、`notes/xmnpu-p3-sdk-sync-20261226-r81.md`），既有镜像同步 8 个文件（`tools/{xmnpu_ir.py,xmnpu_onnx_importer.py,xmnpu_lowering.py,test_xmnpu_ir.py}`、`notes/{xmnpu-toolchain-status.md,xmnpu-v1-acceptance.md}`、SDK `README.md`、SDK `CHANGELOG.md`）。
- 同步范围（root 与 `sdk/xmnpu/` 同相对路径）：`tools/{xmnpu_ir.py,xmnpu_onnx_importer.py,xmnpu_lowering.py,test_xmnpu_ir.py,test_xmnpu_onnx_range.py（新建）,test_xmnpu_onnx_onehot.py（新建）}`、`notes/{xmnpu-p1-range-onehot.md（新建）,xmnpu-toolchain-status.md（新增 §135）,xmnpu-v1-acceptance.md（新增 Round81 条目）,xmnpu-p3-sdk-sync-20261226-r81.md（新建）}`、SDK `README.md`/`CHANGELOG.md` 新增 Round81 节、root `README.md` 新增 Round81 节。
- 口径说明：main 的 `find`/`du` 含 `sdk/xmnpu/artifacts` 等未入库/被忽略目录；worktree 无该未入库内容。预存漂移（main `7e0e513` 已存在、非本轮引入）：`sdk/xmnpu/tools/{test_xmnpu_fsr402_scale.py,test_xmnpu_int8_qadd.py,test_xmnpu_onnx_argmaxmin.py,test_xmnpu_onnx_gather_k64.py}` 与 `sdk/xmnpu/notes/{xmnpu-p1-sdk-sync-20261225-layernorm.md,xmnpu-p1-sdk-sync-20261225-negabs-layouts.md}` 与 root 不一致，本轮未改（保持范围外不动）。

## 5. 限制与未做

- **仅主机/离线**：未触设备/adb/su/NPU，未真机，未 push；不得写 device proven。
- Range/OneHot 仅 host MVP（importer + IR/interpret + 常量折叠）；lowering 显式 `E_LOWERING`，无 plan/设备/ELF/ABI/kernel/runtime/guard/preflight/阈值/默认行为改动。
- 语义限制：Range 要求三标量常量与支持 dtype 集合（bf16/complex 拒绝、`delta==0` 拒绝、非标量拒绝、非静态/非常量拒绝）；OneHot 要求静态 indices shape、常量 scalar depth>0、常量 values `[off,on]`、i32/i64 indices/depth、`axis` 合法；其余 fail-closed（见 §2）。
- 冲突解决说明见 §1；registry 最终计数 **87**（Round77 CumSum 85 + Range/OneHot 2）。
- 无其他 worktree/分支改动；未改计数校准历史与 AGENTS §5；夹具 symlink 已删除；未提交 tmp/symlink/缓存；工作树 clean。
