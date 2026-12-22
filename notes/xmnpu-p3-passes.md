# P3 图优化 passes（`tools/xmnpu_passes.py`）

> task-81 / Timeline `p3-passes`（tree `tree-2cd485ec1476b647`）· P3 阶段 · 本地/离线完成，未触设备
> 关联：`notes/xmnpu-general-compiler-roadmap.md` §P3、`notes/xmnpu-v1-spec.md`、`notes/xmnpu-lowering.md`
> 交付文件：`tools/xmnpu_passes.py`、`tools/test_xmnpu_passes.py`、`tools/xmnpu_p3_compare.py`、
> `tools/test_xmnpu_p3_compare.py`、本笔记 + `notes/xmnpu-p3-fusion.md` / `notes/xmnpu-p3-autosplit.md`
> 共享文件小 hunk：`tools/xmnpu_compile.py`（`optimize=False/passes=None` 与 `--opt/--passes/--memplan/--split-nodes/--segment-report`，
> 由 kc-p3 落盘；已与 kc-ir 协调，kc-ir 已于 08:20 确认其 int8/f32 hunk 落盘并复核）

## 1. 目标与原则

在 Graph IR v2（`xmnpu_ir.py`）之上实现通用、**opt-in** 的图优化 pass，核心约束：

1. **默认行为不变**：不开启 `optimize=True` / `--opt` 时，导入后的图、lowering 输入与最终 plan 文本逐字节不变
   （默认 plan sha256 实测：mnist `5c650c473905b449a04e03c9f709d9602274241a0437d5c2beac8123142393f4`、
   super_resolution `baa804278ab745daf6bb05ad5639dc6e78329d2bfe17a2c6637f6e9b428d673d`）。
2. **逐位安全/有证明**：每条代数改写要么在浮点位级恒等（`x * 1.0`、f16 原生舍入的常量折叠），要么对整数精确；
   任何不确定的情形（非有限值、±0 符号歧义、超规模常量、图输出）都**跳过并计数**，绝不近似。
3. **确定性**：不依赖墙钟/随机；同一输入多次运行结果与 stats 一致。
4. **诊断统一**：shape/type 校验产出 `xmnpu_ir.Diagnostic`（`E_SHAPE_INFER` / `E_ATTR_VALUE` / `E_UNSUPPORTED_OP` /
   `E_DTYPE` / `E_RANK` 等），`strict=True` 时抛 `XmnpuError`。
5. **可回退**：点式链融合产出内部 IR 节点 `FusedPointwise`，lowering 前由 `expand_fused` 无损还原为原节点序列；
   若 IR 未注册该 op（例如 kc-ir 尚未合入），pass 自动跳过融合并记录 note，不报错。
6. **不修改图输出**：凡节点输出是 `graph.outputs` 之一，fold/simplify/identity 直接跳过，保持输出名/lowering 约定与
   e2e IO 契约不变。

## 2. API 与 Pass 清单

```python
import xmnpu_passes as P
res = P.optimize_graph(graph, passes=P.DEFAULT_PASSES, max_iterations=8, strict=True)
g = res.graph                      # 优化后图（可能含 FusedPointwise）
print(res.stats)                   # JSON 安全统计
ge, ex = P.expand_fused_with_stats(g)   # lowering 前还原
diags = P.verify_shapes(graph)     # shape/type 校验（纯函数）
```

- `PASS_NAMES = ("fold", "simplify", "identity", "fuse", "conv_affine", "dce")`；
  `DEFAULT_PASSES = ("fold", "simplify", "identity", "fuse", "dce")`（**不含 conv_affine**）；
  `AFFINE_PASSES = ("fold", "simplify", "identity", "conv_affine", "fuse", "dce")`（显式 opt-in；conv_affine 总被提前到 fuse 前）。
- 管线按 `passes` 顺序迭代（最多 `max_iterations=8`）直至无改动；每轮后校验 shape/type（可 `--no-verify` 关闭），
  最后 `topo_sort` 并写入 `metadata["xmnpu_passes"]`。
- `OptimizeResult` 含 `graph / stats / diagnostics / notes / changed`，`to_dict()` 为 JSON 安全（不含图本体；
  compile report 的 `optimization` 另含 `expand_fused` 统计）。
- 错误：未知 pass 名 `E_ATTR_VALUE`；`optimize_graph` 前 `graph` 需是 `IR.Graph`（否则 `E_INPUT`/`E_TYPE` 类诊断）。

### 2.1 `fold` 常量折叠

- 白名单：`Add/Sub/Mul/Max/Min/Neg/Abs/Relu/Clip`（算术）与
  `Reshape/Flatten/Transpose/Squeeze/Unsqueeze/Concat/Split/Slice/Identity/Dropout`（结构）。
- 浮点按 numpy **原生 dtype** 运算（f16 用 `np.float16` 原生舍入，f32 用 `np.float32`），与 importer/参考实现一致，
  保证逐位一致。
- **跳过条件（计数 `skipped_*`）**：
  - 结果含 NaN/Inf（非有限）；
  - `Max/Min/Clip/Relu` 可能产生 ±0 符号歧义（如 f16 `max(-0, +0)` 的符号与后端 `tile_max_f16` 可能不同）；
  - `Clip` 的 min/max 边界或常量形状无法严格按 ONNX 语义解释（例如缺省边界产生 ±0 语义差异）；
  - 输入/输出元素总数超过 `FOLD_DEFAULT_MAX_ELEMS = 1 << 20`（1,048,576）；
  - 任一输入不是常量（运行时值）；
  - 节点输出是图输出（保持 I/O 契约）。

### 2.2 `simplify` 代数化简（逐位精确规则）

- 浮点：`Add(x, -0.0)`、`Sub(x, +0.0)`、`Mul(x, 1.0)`、`Div(x, 1.0)`（`+0.0` 加法会改变 `-0.0` 符号，不化简；
  `Add(x,+0.0)` 保留）；`Relu(Relu(x))`；`Neg(Neg(x))`。
- 整数：`Add(x, 0)`、`Sub(x, 0)`、`Mul(x, 1)`、`Div(x, 1)`（int8/u8/i32/int64 等，`-0` 与 `+0` 相同）。
- 不满足条件（非常量、类型/形状不符、图输出）跳过；不改变中间值的 shape/dtype。

### 2.3 `identity` 恒等结构算子消除

- `Reshape/Flatten/Squeeze/Unsqueeze/Transpose`（单位 perm）、单输入 `Concat`、单输出 `Split`、`Identity/Dropout`：
  仅当输入与输出 `dtype`、`shape`、`layout` 完全一致且输出非图输出时删除节点（下游改接输入值）。

### 2.4 `fuse` 点式链融合

- 可融合 op：一元 `Relu/Neg/Abs/Clip/LeakyRelu/Exp/Sigmoid/Tanh/Sqrt/Reciprocal/Sign/Floor/Ceil/Round/Sin/Cos/
  Softplus/HardSigmoid/HardSwish/Elu/Selu/Identity/Dropout`，二元 `Add/Sub/Mul/Div/Min/Max/Pow`，三元 `Where`。
- 条件：浮点 dtype；链内中间值只有 1 个消费者且不是图输出；每个节点只有 1 个输出；外部输入 dtype 一致且
  可广播到链的输出 shape（允许广播常量，如 Clip 的 min/max、bias）；按拓扑顺序扩展。
- 产物：单个 `FusedPointwise` 节点，`attrs["ops"]` 保存子 op 链（每个子 op 的 `op/inputs/attrs/out/out_name/
  out_dtype/out_shape/out_layout`，输入引用 `@i` 外部输入 / `$j` 前序子 op 输出），节点 `inputs` 为外部值、
  `outputs=[链最终输出]`，替换位置为链中最后一个节点处。
- `expand_fused` 按 `attrs["ops"]` 精确还原节点与中间 Value（即使 DCE 已删除中间值也可重建），已用于
  `compile_model(optimize=True)`（lowering 前自动展开，尚未实现运行时融合内核）。
- 统计：`fused_groups`、`fused_nodes`、`expanded_nodes` 等。

### 2.5 `dce`

- 从 `graph.outputs` 做反向可达，删除不可达节点与死值（含死常量）；保留输入与图输出。
- 中间值被融合/DCE 删除后，`expand_fused` 仍可重建（Value 元数据存于 `FusedPointwise.attrs["ops"]`）。

### 2.6 `verify_shapes`

- 纯函数，覆盖 prepared 模型用到的 op（Conv/QLinearConv/Add/Sub/Mul/Relu/Neg/Abs/Identity/MaxPool/AveragePool/
  GlobalAveragePool/Resize/MatMul/Gemm/BatchNormalization/Reshape/Flatten/Transpose/Squeeze/Unsqueeze/Concat/Split/
  Slice/Gather/Clip/LeakyRelu/Exp/... 与 `FusedPointwise`）及量化 op；产出 `E_*` 诊断（`E_SHAPE_INFER`、
  `E_ATTR_VALUE`、`E_DTYPE`、`E_RANK`、`E_UNSUPPORTED_OP` 等）。`strict=True` 时非空即抛错。

### 2.7 `conv_affine`（opt-in：Conv + BN/scale+bias 数值融合）

- 识别单消费者链：`Conv(NCHW, f16/f32, const 权重) → [BatchNormalization] → [Mul(per-channel const)] → [Add(per-channel const)]`，
  至少含一个 Mul/Add 才改写（支持带/不带 BN、带/不带 bias 的 Conv）。`fold_conv_affine(graph)` 单独调用亦可用。
- 数值契约（**声明**）：权重/偏置在 f32 中合并（`w2=w*sc`、`b2=b*sc+sh`，BN 公式与 lowering `_analyze_bn` 一致：
  `sc=scale/sqrt(var+eps)`、`sh=bbn-mean*sc`），合并后权重按 Conv dtype 存（f16 只舍入一次）、bias 存 f32（lowering 再做
  f16 舍入 / Conv 偏置路径由 lowering 处理）；原链是 Conv f16 + post-BN 折入 f16 + f16 Mul/Add（多次舍入）。
  因此 **不与原链逐位一致**：减少 f16 舍入次数、更接近 f32 参考；需用 local golden 验证（densenet121 实测 max_ulp 下降、
  仍在容差内，见 `notes/xmnpu-p3-fusion.md`）。
- 安全条件：per-channel 常量必须可广播且展开后仅依赖通道轴、逐位一致（含 `-0.0`）、有限浮点；BN 仅 `training_mode=0/spatial=1`；
  4 个 BN 常量有限、`var+eps>0`；链上节点输出不得是图输入、不得被多次使用（除链内单消费者），输出若为图输出则停止在它之前；
  Conv 权重必须有限。任何不满足都跳过并计入 `affine_skipped`（不报错、不改图）。
- 统计（`report["optimization"]["stats"]["passes"]["conv_affine"]`）：`affine_folded_groups / affine_removed_nodes /
  affine_folded_bn / affine_folded_mul / affine_folded_add / affine_skipped`；`report["optimization"]["applied"]` 列出触发过的 pass。
- 默认关闭；`--opt --passes fold,simplify,identity,conv_affine,fuse,dce` 或 `xmnpu_passes.optimize_graph(g, passes=P.AFFINE_PASSES)`；
  不开启时默认 plan sha 完全不变（mnist `5c650c473905…` 已验证）。

## 3. 集成与兼容性

- `xmnpu_compile.compile_model(..., optimize=False, passes=None)`：默认关闭；开启时在 `import_onnx` 后执行
  `optimize_graph`，并在 report 增加 `optimization`（`to_dict()` + `expand_fused` 统计），随后在 lowering 前
  `expand_fused_order_preserving`/`expand_fused_with_stats`，lowering 输入完全等价。
- CLI：`xmnpu_compile.py MODEL --opt [--passes fold,simplify,identity,fuse,dce] ...`；
  `xmnpu_passes.py MODEL --default-batch 1 [--json] [--out opt.json] [--out-expanded exp.json]`。
- 与 kc-ir（task-83）：`FusedPointwise` 由 kc-ir 在 `xmnpu_ir.py` 注册为 **IR 内部 op**（不在 `P0_LOWERABLE_OPS`，
  importer 无对应 handler，占位 `_op_FusedPointwise` 抛 `E_UNSUPPORTED_OP` 并提示用 `xmnpu_passes` 产出/展开），
  `IR_OPS` 测试计数相应更新；本模块只在 `IR.IR_OPS` 已含 `FusedPointwise` 时启用融合，否则自动跳过（带 note）。
- 共享文件：`tools/xmnpu_compile.py` 仅最小 hunk（签名 + 两处 opt-in 调用 + 三个 CLI flag），不改变默认分支；
  kc-ir 将在其上追加 int8/f32 precision 通路，完成后需回归 f32/int8 × `--opt/--memplan` 组合。

## 4. 本地验证结果

### 4.1 单元/集成测试

```bash
tools/mlvenv/bin/python tools/test_xmnpu_passes.py
# 24/24 passed in ~25s
```

覆盖：shape/type 校验正负例与 prepared 模型校验；f16 原生舍入折叠逐位一致；f64 折叠；结构 op 折叠；跳过规则（非有限、
±0 歧义、超限、图输出）；simplify 规则；identity 消除；DCE 与融合中间值重建；融合/展开与数值逐位一致；
融合边界（多消费者/输出边界/广播/混合 dtype 不融合）；opt-in 管线与默认 sha；FusedPointwise 未注册回退；
CLI JSON/错误码；诊断码全部为已知 `E_*`；5 模型 local e2e 逐位；**conv_affine 单测**（Conv→BN→Mul→Add f32/f16/f64、
输出边界、跳过条件、`fold_conv_affine` 不改输入图）。

### 4.2 真实模型（prepared ONNX，`import_onnx(default_batch=1)`）

| 模型 | 节点 前→后 | FusedPointwise | values 前→后 | consts 前→后 | constB 前→后 | 展开节点 | 耗时 |
|---|---|---|---|---|---|---|---|
| mnist | 11→9 | 2 | 21→17 | 9→7 | 34248→23992 | 11 | <0.01s |
| super_resolution | 10→10 | 0 | 21→21 | 10→10 | 238708→238708 | 10 | <0.01s |
| emotion_ferplus | 52→37 | 13 | 89→68 | 36→30 | 35030880→35030856 | 52 | 0.01s |
| googlenet | 143→143 | 0 | 263→262 | 118→117 | 27994228→27994224 | 143 | 0.02s |
| mobilenetv2 | 100→100 | 0 | 284→278 | 183→177 | 13951632→13951560 | 100 | 0.02s |

说明：mnist 的 2 个融合来自 `Conv` 之后的 `Add+Relu` 链；emotion_ferplus 的 13 组（28 个点式节点）来自其多处
`Add/Relu/Clip...` 链；googlenet/mobilenetv2 的少量 values/consts 减少来自 DCE 清理未被引用的常量。

conv_affine（opt-in，`survey_affine2.json` 15 个 M1 模型实测，`import_onnx(default_batch=1)`）：

| 模型 | 折叠组 | 删除节点 | BN/Mul/Add | 节点（默认管线） | 节点（conv_affine+fuse） | values | constB | 跳过 |
|---|---|---|---|---|---|---|---|---|
| densenet121 | 59 | 177 | 59/59/59 | 426 | 367 | 1275→921 | 32584608→32434848 | 3712 |
| emotion_ferplus | 10 | 10 | 0/0/10 | 37 | 37 | 68→68 | 35030856 不变 | 65 |
| mnist | 2 | 2 | 0/0/2 | 9 | 9 | 17→17 | 23992 不变 | 5 |
| 其余 12 模型 | 0 | 0 | 0/0/0 | — | 同默认 | — | — | 4–114 |

（“节点（默认管线）”已是默认 `DEFAULT_PASSES` 不含 conv_affine 后的节点数；densenet121 再经 conv_affine 后 fuse 组从 121/363
降到 62/186；mnist 的 2 个 Conv→Add 折入后不再有融合组。）

### 4.3 local-only e2e 逐位一致（5 模型，`compile_model(..., run_reference=True)`）

`test_e2e_local_models_bitwise` 对比默认 vs `optimize=True`：`outputs_fnv64` 完全相等
（mnist、super_resolution、emotion_ferplus、googlenet、mobilenetv2）。全程仅 host 端 interpret/参考，无 adb、无设备访问。

**默认冻结清单（6 模型 × 5 模式，P3 真机队列口径）**：`mnist,super_resolution,emotion_ferplus,densenet121,mobilenetv2,googlenet` ×
`base,opt,memplan,affine,autosplit`（`--local-golden`），30/30 编译成功、local golden 全部 fail_count=0。
报告已发布到 `models/reports/p3_compare_queue.json`（sha256 `ef865551e218ef7df470c3d46376929fcd04a1c68e081a15d733cb17c1aa6676`）、
`p3_compare_queue.md`（`570fb83f50b674298b2f74fc69f85038880450d9b5e0b734ff2a1847842a6905`）、
`p3_plan_manifest.json`（`be7227d0d4daef0c8a01067d3f2fdfdb621cb948f4789d836c0cf143de0d25eb`）。追加 `opt_memplan`/`affine_memplan`
模式亦已验证（6 模式时 36/36 ok）。结果：

- `opt` / `memplan` / `autosplit`：6 模型全部 **True**（逐位一致）；densenet121/mobilenetv2/googlenet/super_resolution 的
  autosplit 报告含 `runner_args=["--split-nodes","3000","--no-inspect"]`（1 段且低于 4096 阈值时不触发）。
- `affine`：mnist、super_resolution、emotion_ferplus、mobilenetv2、googlenet 为 **True**；**densenet121 为 False**
  （`non_bitwise_allowed=True`；IR fnv64 相等、local golden 容差内 `fail_count=0`：base max_abs 0.021592 / max_ulp 11634 →
  affine max_abs 0.028683 / max_ulp 10812）。

（旧 6 模式 36/36 运行说明：`tools/xmnpu_p3_compare.py --models mnist,super_resolution,emotion_ferplus,densenet121,mobilenetv2,googlenet
--modes base,opt,affine,memplan,opt_memplan,affine_memplan --local-golden`。）

口径：`bitwise_equal_to_base` 以编译计划真实输出（`local.outputs_sha256`，golden 输入经 `GC.interpret`）为准，无 local 时回退
`compile_model` 参考 fnv64（同时字段 `ir_bitwise_equal_to_base` 单独记录 fnv64 比较）。

完整数据见 `models/reports/p3_compare_queue.json` / `.md` 与 `p3_plan_manifest.json`（复现命令见 §6），汇总表见 `notes/xmnpu-p3-fusion.md`。

### 4.4 回归

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_passes.py` | 24/24 PASS（含 conv_affine 与 f64 折叠测试） |
| `tools/test_xmnpu_memplan.py` | 20/20 PASS（含 memplan 的 4 模型 local e2e） |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS（35.8s） |
| `tools/test_xmnpu_guard.py` | 119/119 PASS |
| `tools/test_xmnpu_preflight.py` | 35/35 PASS |
| `tools/test_xmnpu_lowering.py` | 99/99 PASS |
| `tools/test_xmnpu_compile.py` | 28/28 PASS |
| `tools/test_xmnpu_p3_autosplit.py` | 16/16 PASS（见 `notes/xmnpu-p3-autosplit.md`） |
| `tools/test_xmnpu_ir.py` | 34/34 PASS（含 kc-ir 最新改动） |
| `tools/test_xmnpu_p3_compare.py` | 12/12 PASS（含 FSR4 1080p route/stage-only 安全路径测试；`--quick` 9/9） |
| `tools/test_xmnpu_p3_compat.py` | 5/5 PASS（f16 默认/opt/memplan/opt+memplan/affine 逐位、f32 非量化、int8 语义） |
| `tools/test_xmnpu_fsr402_full.py`（默认本地） | 6/6 PASS（64x40/320x240 本地逐位、compile-only 64x40 不变） |

## 5. 局限与后续

- **尚无运行时融合内核**：`fuse` 只减少图/编译侧节点并在 lowering 前展开，未发射融合 TileIR/单 kernel；
  真正融合内核发射需 P2/P3 后端配合（记录在 `FusedPointwise.attrs["ops"]` 中，可直接复用 TileBuilder 表达式）。
- 折叠白名单保守：未折叠 `Div`（除零/舍入）、`LeakyRelu`/`Clip`（边界语义）、超越函数（ULP 风险）；
  未做量化传播、布局传播、跨节点广播折叠的激进规则。
- 代数规则仅覆盖最常见恒等；`Add(x, +0.0)` 因 `-0` 符号不化简；未做 CSE/公共子表达式消除。
- `optimize_graph` 默认 `strict=True`，模型有问题会抛 `XmnpuError`（含诊断码）；需要宽容模式时用 `verify_shapes`
  先检查或捕获。
- 与 kc-ir int8/f32 通路的组合测试：`tools/test_xmnpu_p3_compat.py` 现 **5/5 PASS（无 skip）**。已覆盖：f16 默认/opt/memplan/
  opt+memplan/affine 编译 ok 且 fnv64 逐位一致；f32 非量化仍 `lowering_unsupported`（CLI exit 3）；f32 int8 图在
  `tools/xmnpu_onnx_int8.py` 落地后抛 `E_INT8_COMPILE_NOTIMPL`（compile 侧 int8 发射尚未集成，CLI exit 2 无 Traceback；
  待 kc-ir/kc-asm 完成 `lower_int8_graph` 后自动切换为编译+逐位对比）；passes 对 int8 图 fold/simplify/identity/conv_affine/fuse/dce
  不变性 + `lower_int8_graph+interpret_ir` 与 golden 逐位一致（`stats.schema=="xmnpu_int8_semantic_v1"`）。
- `conv_affine` **不与原链逐位一致**（按设计：少一次/多次 f16 舍入），只对 densenet121 做了 local golden 验证；
  f16 常量/偏置舍入差异在极端 ULP 边界仍可能出现（容差内）；若要逐位一致路径请保持默认关闭。
- conv_affine 仅识别 NCHW Conv + 单消费者 BN/Mul/Add；对常量权重做 f32 重算时大权重（如 densenet ~32MB const）复杂度
  O(const 元素数)，耗时较高（见 fusion 笔记），仅 opt-in。

## 6. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"

# passes 单元/集成测试（host-only）
tools/mlvenv/bin/python tools/test_xmnpu_passes.py

# 单个模型优化（IR JSON 输出 + 展开后 IR）
tools/mlvenv/bin/python tools/xmnpu_passes.py models/prepared/super_resolution.onnx \
  --default-batch 1 --json --out /tmp/opt_ir.json --out-expanded /tmp/exp_ir.json

# compile opt-in（默认 plan sha 不变，--opt 打印 optimization 统计）
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mnist.onnx \
  --precision f16 --default-batch 1 --json --out /tmp/xmnpu_opt_out
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mnist.onnx \
  --precision f16 --default-batch 1 --opt --json --out /tmp/xmnpu_opt_out

# conv_affine（opt-in）
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/densenet121.onnx \
  --precision f16 --default-batch 1 --tile-backend tileir --opt \
  --passes fold,simplify,identity,conv_affine,fuse,dce --json --out /tmp/xmnpu_affine_out

# 默认清单 6 模型 × 5 模式（base/opt/memplan/affine/autosplit）对照与冻结 manifest（host-only）
tools/mlvenv/bin/python tools/xmnpu_p3_compare.py \
  --models mnist,super_resolution,emotion_ferplus,densenet121,mobilenetv2,googlenet \
  --modes base,opt,memplan,affine,autosplit --local-golden \
  --json-out models/reports/p3_compare_queue.json \
  --md-out models/reports/p3_compare_queue.md \
  --manifest-out models/reports/p3_plan_manifest.json \
  --work-root /tmp/kc_p3_run/queue_work

# 对照工具测试（--quick 为纯逻辑/轻量）
tools/mlvenv/bin/python tools/test_xmnpu_p3_compare.py
tools/mlvenv/bin/python tools/test_xmnpu_p3_compare.py --quick

# 与 kc-ir int8/f32 通路的组合测试（host-only）
tools/mlvenv/bin/python tools/test_xmnpu_p3_compat.py

# FSR4 1080p 离线路线报告（compile-only，不触设备）
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --shape 1920x1080 --compile-only \
  --route-report models/reports/p3_fsr4_1080p_route.json

# 1080p staging 演练（不调用 adb；1.9GB 临时文件写 artifacts/xmnpu/fsr402_full/tmp/1920x1080，用后可清理）
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p --stage-only

# 1080p 真机（仅 lead 设备窗口放行后；内部 flock .devlock + timeout 3600 + 只对 golden 比对）
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --device-verify-1080p

# 全链默认本地回归（64x40/320x240 逐位 + compile-only，不触设备）
tools/mlvenv/bin/python tools/test_xmnpu_fsr402_full.py
```

*最终更新：2026-12-22（kc-p3）*
