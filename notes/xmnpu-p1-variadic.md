# P1 Max/Min 变参（n>=2）主机支持（2026-12-25，Round 28）

## 1. 范围与结论

- **目标**：补齐 P1 逐点算子边界——ONNX `Max`/`Min` 允许 `n>=2` 个输入，
 算子级 dtype 需一致，逐级 NumPy 广播；图级 lowering 用左折叠二元 tile 链实现；
  形状校验与常量折叠不能只看前两个输入。
- **实现**：`tools/xmnpu_onnx_importer.py`、`tools/xmnpu_lowering.py`、
  `tools/xmnpu_passes.py` 及对应 3 个测试文件；仅主机/离线，**未触设备/ADB**，
  无新 ELF/plan、无 guard 规则/waiver 变更。
- **验收**：IR 35/35、lowering 138/138、passes 28/28、compile 30/30、
  guard 209/209、preflight 65/65、QA 26/26、robustness 40/40（合并后主仓复跑仍绿）。
  既有 2 输入行为、单输入拒绝和逐位语义未退。
- **未完成/限制**：新链未上真机；运行时索引/非常量跨形广播仍按既有边界拒绝；
  ONNX 模型内常量广播与运行时同形输入可用；`Max/Min` 的 P3 幂等规则仍只作用二元；
  n 元常量节点不进入 P3 二元常量折叠（导入器已在全常量时折叠）。

## 2. 代码改动

### 2.1 ONNX 前端（`tools/xmnpu_onnx_importer.py`）

- 新增 `_variadic_minmax_ctx(self, ctx: _Ctx, op: str) -> _OpResult`
  （约 line 841），`_op_Min`/`_op_Max` 改为调用它。
- 校验 `len(inputs) >= 2`；`n<2` 报 `E_GRAPH`（"expects at least 2 input(s)"），
  单个输入的 Max/Min 仍明确拒绝。
- 所有输入必须是同一 `ARITH_DTYPES` dtype（错误 `E_DTYPE`）；逐级用
  `_broadcast_shapes` 求输出形状，任一输入广播失败报 `E_SHAPE_INFER`。
- 全部输入为常量时按输入顺序 `np.maximum`/`np.minimum` 折叠（与二元左折叠一致）；
  输入列表中常量与图输入混合时，按普通 `Max`/`Min` 节点进入 IR。

### 2.2 图级 lowering（`tools/xmnpu_lowering.py`）

- `_lower_elementwise`（约 line 1295）按 `node.op` 校验输入数目：`Max/Min` 至少 2，
  `Add/Sub/Mul` 恰好 2。
- 按 `node.inputs` 顺序做左折叠：第一步是 `in0` 与 `in1`，之后每步把前一步结果
  与下一个输入做二元 `tile_max_f16`/`tile_min_f16` 节点（可走 TileIR 或 legacy）；
  中间结果写入内部 scratch 缓冲，最后一步写 `_out_buf(out)`；`tile_ops` 计数按
  实际二元步数递增。2 输入时仍只生成一个二元节点，行为与 Round 27 相同。
- `LOWERING_OPS["Max"/"Min"]` 的 strategy 文本改为 n>=2 左折叠说明。

### 2.3 图优化/校验（`tools/xmnpu_passes.py`）

- `verify_shapes` 的 `Min/Max` 分支不再只查 `inputs[:2]`：对**每个**输入做
  dtype 一致性检查、全部形状用 `_broadcast_many` 求广播形状，输出形状与广播结果
  不一致或缺失输入时给出 `E_SHAPE_INFER`/`E_GRAPH`（错误码沿用既有定义）。
- `_eval_fold_node` 的 `_FOLD_BINARY` 增加 `len(arrs) != 2` 即跳过。原因：n 元
  `Max/Min` 若被 P3 的二元 folder 误折叠，只会计算前两个输入，静默丢弃第三及以后
  输入，属于错误优化；现在 P3 不做该折叠（全常量 n 元图由导入器折叠）。
- `Max(x,x)/Min(x,x)` 幂等规则仍只处理二元节点，不会误处理 n 元节点。

## 3. 测试与证据

所有命令在合并后的主仓（或等价工作树）运行，均为主机/离线：

| 测试 | 结果 | 关键覆盖 |
|---|---|---|
| `tools/test_xmnpu_ir.py` | **35/35** (5.92 s) | `test_import_variadic_max_min`（`--only variadic` → 1/1）：3 runtime Max 广播 `[2,1,4]/[1,3,1]/[1,1,4]→[2,3,4]`、4 输入 Min 含常量、后位输入 dtype 不符、广播失败、1 输入 E_GRAPH、全常量全输入折叠、`fold_constants=False` 保留 3 输入节点 |
| `tools/test_xmnpu_lowering.py` | **138/138** | `variadic_max_min_accuracy`、`variadic_max_min_chain_stats`（tile_ops>=5、legacy_nodes>=5）、`variadic_max_min_tileir_accuracy`（tileir_ops>=5、tileir_fallback==0、max_abs==0）；`run_lowered` 增加可选 `tile_backend` 参数 |
| `tools/test_xmnpu_passes.py` | **28/28** (24.34 s) | 新 `test_variadic_max_min_verify_and_fold_skip`：3 输入 Max 通过 `verify_shapes`；第 3 输入 dtype 错误报 `E_DTYPE`；`fold_constants` 跳过 n 元节点且不丢输入；`--only variadic` → 1/1 |
| `tools/test_xmnpu_compile.py` | **30/30** | 编译链回归未受影响 |
| `tools/test_xmnpu_guard.py` | **209/209 PASS** | 无 guard 规则/ELF 变更 |
| `tools/test_xmnpu_preflight.py` | **65/65** (2.94 s) | 预检回归 |
| `artifacts/xmnpu/qa/run_local_tests.py` | **26/26 PASS** (34.6 s) | 本地 QA 全绿 |
| `tools/test_xmnpu_robustness.py` | **40/40 PASS** | 诊断/fuzz 回归 |

- `compile_model(optimize=True)` 对带非常量跨形广播（如 y `[1,3]`）的 3 输入 Max
  仍按既有规则报 `E_LOWERING`，不是本轮引入；非常量输入与输出同形的 2 输入路径
  行为不变；变参同形/常量广播输入已由 lowering 测试覆盖。
- 未新增/修改 guard 登记、waiver、ELF、plan；本任务没有真机运行与设备锁操作。

## 4. 独立验证（免费模型）

- 由 `free-iceman`（`dsh-opencode-go/iceman-contributor-free`）在只读工作目录
  `/tmp/free_eval/iceman` 用其自写 `probe_simplify.py` 独立复核 P3 simplify 规则
  （该轮 pass 基线 27/27）；lead 随后复跑并合并后测试通过：
  - `Transpose` 逆置换对消（rank2/3/4、缺省 perm）正确；中间输出有额外消费者时
    只消外层；外层为图输出时不消；三连 p,p⁻¹,p 消去一对、残留一个转置且语义不变。
  - `Max/Min(x,x)` 对 f16/f32/f64/i32/u8 启用，fp8/bool 跳过。
  - 多输出内层 `Abs`、外层消费其中一个输出时规则不触发（守卫生效），
    `verify`/`verify_shapes` 与数值位一致。
  - 边界：负轴 perm `[0,-1,-2]` 未被规则识别且 `verify_shapes` 报 `E_ATTR_VALUE`；
    bf16 实测未化简（既有规则未声明覆盖）。
  - 未发现新的错改 bug；其结论由 lead 复跑关键项与主回归交叉验证。
- `free-beam` 的 P1 逐点独立验证当时仍在运行，不计入本任务结论；其结果另记。

## 5. 限制与后续

1. **真机未验**：新 n 元 Max/Min 链目前只经过 IR/lowering/compile/QA 主机测试；
   需要后续按设备红线（持锁、超时、冻结最小用例）做单窗真机核对。
2. **运行时广播**：非恒定输入的跨形广播仍不支持（既有边界）；支持的是常量广播
   与同形非常量输入。
3. **P3 折叠**：P3 二元常量折叠跳过 n 元节点；ONNX 导入时全常量已被前端折叠。
   后续若要把 n 元常量折叠纳入 P3，需要按步折叠并保持逐位语义。
4. **简化规则**：`Max/Min(x,x)` 只处理二元；三连转置等边界未进一步化简，非错误。
5. `free-iceman` 发现的负轴 perm 规范化与 bf16 覆盖属于既有 simplify 规则范围，
   不在本轮 Max/Min 目标内。

## 6. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_ir.py --only variadic
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py --only variadic
tools/mlvenv/bin/python tools/test_xmnpu_passes.py --only variadic
tools/mlvenv/bin/python tools/test_xmnpu_ir.py
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_passes.py
tools/mlvenv/bin/python tools/test_xmnpu_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
tools/mlvenv/bin/python tools/test_xmnpu_robustness.py
```

## 7. 文件

- 修改：`tools/xmnpu_onnx_importer.py`、`tools/xmnpu_lowering.py`、
  `tools/xmnpu_passes.py`、`tools/test_xmnpu_ir.py`、
  `tools/test_xmnpu_lowering.py`、`tools/test_xmnpu_passes.py`。
- 文档：`notes/xmnpu-p1-variadic.md`（本文件）、
  `notes/xmnpu-toolchain-status.md` §82、`notes/xmnpu-v1-acceptance.md`、
  `README.md`。
- SDK 同步：`sdk/xmnpu/tools/` 对应 3 个工具与 3 个测试；
  `sdk/xmnpu/notes/` 同步本笔记与 status/acceptance；同步记录
  `notes/xmnpu-p1-sdk-sync-20261225-variadic.md`。
