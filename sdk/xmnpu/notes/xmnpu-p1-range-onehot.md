# xmnpu P1 Range + OneHot host MVP（importer + IR interpret）

- 日期：2026-12-26
- 分支：`qwen/range-onehot`（基线 `ea2496e`）
- 约束：仅主机/离线（importer + IR interpret + 常量折叠 + 诊断/lowering fail-closed）；不触设备/adb/su/NPU；不改主仓/其他 worktree/README/toolchain/acceptance/SDK 同步文件（集成轮处理）；不改 guard/preflight/阈值/默认行为/ELF/alias/内核库；不 push；不提交 symlink/tmp/缓存。

## 1. 范围/语义

### Range（ONNX opset 13–17）

- 三标量输入 `start`/`limit`/`delta`（共享类型 T）→ 一维静态长度输出。
- **静态长度要求**：v1 需编译期确定输出长度，故三输入必须为常量（initializer/折叠常量）；非常量输入 fail-closed（`E_DYNAMIC_SHAPE`），不静默保留节点。
- **类型 T** 限制为 IR 子集 `{f32, f64, f16, i16, i32, i64}`（`RANGE_DTYPES`）。schema 的 T 枚举为 `{f32, f64, i16, i32, i64}`，但 ONNX checker 接受 float16 Range 输入且 `onnx.reference` 可计算（float64 中间量 → cast 回），故 **f16 支持**（reference 对齐语义）；bf16/complex 以清晰 `E_DTYPE` 拒绝。
- **delta != 0**：`delta == 0` → `E_ATTR_VALUE`（对齐 `onnx.reference`/`np.arange` 抛错）。
- **整数长度** `ceil((limit-start)/delta)`，与 `onnx.reference`/`ReferenceEvaluator`/`np.arange` 对齐（负 step、整数截断、浮点 epsilon 规则）。`range_length` 对整型 dtype 用精确整数算术，对浮点 dtype 用 float64 `ceil((limit-start)/delta)`；`delta == 0` 返回 `None`（调用方已先拒绝）。
- **常量折叠**：三输入全常量时折叠为常量输出（节点消失，受 fold 预算约束）；折叠禁用或长度超预算时保留节点，`Graph.interpret` 以 reference 语义重算。
- **无属性**：opset 13–17 Range 无属性（`stash_type` 为 opset 19+，经 `check_attrs(())` 作为未知属性拒绝）。
- 数值实现 `range_host`：`np.arange(start, limit, delta)`（Python 标量 → float64/int64 中间量）→ `astype(dtype)`，与 reference 的 `np.arange(...).astype(dtype)` 逐位一致。

### OneHot（ONNX opset 16–17）

- 输入 `indices`（i32/i64，静态 shape，值可动态）、`depth`（常量标量整数 > 0）、`values`（常量一维长度 2 `[off_value, on_value]`）。
- **输出 dtype = values dtype**；**输出 shape** = `indices.shape[:axis] + [depth] + indices.shape[axis:]`，axis 按 reference 归一化（`axis < 0 → axis + rank + 1`；默认 -1；原始 axis 合法范围 `[-(rank+1), rank+1]`）。
- **负 indices**：按 ONNX 语义 `+depth` 归一（in-range 负索引回绕）；归一后仍越界的 indices 不匹配任何 depth 位置 → 全 `off_value`。
- **depth/values 必须常量**：非常量 fail-closed（`E_DYNAMIC_SHAPE`）。
- **节点保留/折叠**：indices 动态时节点保留在 IR（静态 shape），lowering fail-closed（`E_LOWERING`）；三输入全常量时折叠为常量（受 fold 预算约束），`Graph.interpret` 返回折叠值。
- **保守 dtype 限制**：indices 限 i32/i64、depth 限 i32/i64（ONNX T1/T2 亦允许其他数值）；values dtype 限数值算术子集 `ARITH_DTYPES`（ONNX T3 亦允许 bool/string/complex）。
- 数值实现 `onehot_host`：镜像 `onnx.reference` 的 `op_one_hot`（负索引 `+depth` 回绕、越界 → off、axis 归一化、输出 dtype = values dtype），与 reference 逐位一致。

## 2. IR / lowering

- IR：注册 `Range`（`EXTRA_OPS`/`OP_CATEGORY=shape`）与 `OneHot`（`OP_CATEGORY=index`），IR_OPS **84→86**，均非 lowerable；`Graph.interpret` 增加 Range/OneHot 分支。
- lowering：Range/OneHot 显式 fail-closed `E_LOWERING`（host IR/importer MVP 存在，但无 device/kernel/runtime ABI），message 含算子名与 host-only 提示，不崩溃/不静默。
- `_UNSUPPORTED_HINTS`：移除 Range/OneHot 提示（host 层已支持）。

## 3. 诊断/边界

- Range：非常量输入 → `E_DYNAMIC_SHAPE`；start/limit/delta dtype 不一致 → `E_DTYPE`；T 不在 `RANGE_DTYPES`（如 i8/bf16/complex）→ `E_DTYPE`；非标量输入 → `E_SHAPE_INFER`；`delta == 0` → `E_ATTR_VALUE`；长度 > `max_numel` → `E_LIMIT`（分配前检查）。
- OneHot：indices/depth dtype 非 i32/i64 → `E_DTYPE`；indices 动态/未解析 shape → `E_DYNAMIC_SHAPE`；axis 越界 → `E_ATTR_VALUE`；depth 非常量 → `E_DYNAMIC_SHAPE`；depth 非正 → `E_ATTR_VALUE`；depth 非标量 → `E_SHAPE_INFER`；values 非常量 → `E_DYNAMIC_SHAPE`；values 非一维长度 2 → `E_SHAPE_INFER`；输出 rank > `max_rank` 或 numel > `max_numel` → `E_LIMIT`。
- lowering 遇 Range/OneHot → `E_LOWERING`，message 含算子名与 host-only 提示。

## 4. 未做/限制

- 仅 host MVP：无 plan/device/kernel/runtime/ELF/lowering 实现（lowering 显式 fail-closed）。
- Range：需静态输出长度（三输入常量）；动态 start/limit/delta 不支持（fail-closed）。
- OneHot：indices/depth 保守限 i32/i64、values 限 `ARITH_DTYPES`；动态 indices 支持（节点保留 + interpret）但 lowering fail-closed。
- 未做 docs/SDK 同步；未改 guard/preflight/阈值/alias/内核库/README/toolchain/acceptance（集成轮处理）。
- 未跑设备/全量重型套件；本分支基线 registry 为 84（含 Erf、不含 CumSum），加 Range+OneHot 后为 86；集成到 main 时 main 已有 CumSum=85，合计 87（本分支不加 CumSum）。

## 5. 测试/复现

环境：worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_range_onehot`，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_range_onehot`，Python=`tools/mlvenv/bin/python`（相对路径）。

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_range_onehot"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_range_onehot"
PY="tools/mlvenv/bin/python"
$PY -m py_compile tools/xmnpu_ir.py tools/xmnpu_onnx_importer.py tools/xmnpu_lowering.py tools/test_xmnpu_ir.py tools/test_xmnpu_onnx_range.py tools/test_xmnpu_onnx_onehot.py
$PY tools/test_xmnpu_onnx_range.py
$PY tools/test_xmnpu_onnx_onehot.py
$PY tools/test_xmnpu_ir.py
$PY tools/test_xmnpu_lowering.py   # 需 models/prepared/mnist.onnx + models/golden/mnist.npz（gitignored fixtures，临时只读链接后删除）
$PY tools/test_xmnpu_onnx_erf.py
```

实测（2026-12-26，本 worktree）：
- `py_compile`：PASS
- `test_xmnpu_onnx_range.py`：**19/19 PASS**（f32 基本/分数 delta、f64、f16、i32、i64、i16、负 step、空输出、interpret 折叠禁用路径、`range_length` vs `np.arange` 2000 随机、`range_host` vs `np.arange` 1000 随机；负例：非常量输入 `E_DYNAMIC_SHAPE`、`delta==0` `E_ATTR_VALUE`、dtype 不一致 `E_DTYPE`、i8 `E_DTYPE`、长度>max_numel `E_LIMIT`、非标量 `E_SHAPE_INFER`、lowering `E_LOWERING`）。对拍 `np.arange` 独立参考 + `ReferenceEvaluator`（仅 `ImportError` 时跳过，不吞断言）。
- `test_xmnpu_onnx_onehot.py`：**21/21 PASS**（f32 基本、负索引回绕、越界全 off、动态 indices interpret、axis=0/默认-1/中间 rank2、i32 indices、f16 values、depth i32、values f64、`onehot_host` vs 独立 numpy 参考 500 随机；负例：depth 非常量 `E_DYNAMIC_SHAPE`、depth 非正 `E_ATTR_VALUE`、depth dtype `E_DTYPE`、values 形状 `E_SHAPE_INFER`、indices dtype `E_DTYPE`、axis 越界 `E_ATTR_VALUE`、indices 动态 shape `E_DYNAMIC_SHAPE`、values 非常量 `E_DYNAMIC_SHAPE`、lowering `E_LOWERING`）。对拍独立 numpy 参考（已对 `ReferenceEvaluator` 验证 300 随机 0 误差）+ `ReferenceEvaluator`。
- `test_xmnpu_ir.py`：**36/36 PASS**（registry 84→86，Range/OneHot 非 lowerable/已注册）。
- `test_xmnpu_lowering.py`：**311/311 PASS**（临时链接 MNIST fixtures 后运行，跑完删除）。
- `test_xmnpu_onnx_erf.py`：**12/12 PASS**（基线保持）。

**最大误差：0（逐位一致）**。Range 输出为 `np.arange`（整数/精确浮点），OneHot 为 0/1 掩码，均与 reference `array_equal` 逐位一致（无浮点累加误差）。

**固定随机种子**：Range/OneHot 统计对拍 `SEED=20261226`（numpy `default_rng`）。