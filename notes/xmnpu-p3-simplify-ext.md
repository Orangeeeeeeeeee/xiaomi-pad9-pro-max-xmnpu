# xmnpu P3 `simplify` 扩展：Transpose 逆置换对消、Max/Min 幂等、Abs 幂等

日期：2026-12-24
任务：Team task-32（`simplify27-impl`，tree=tree-0660ddd2eb4d0074）；纯主机、未触设备/adb、未 commit、未改
`xmnpu_lowering.py` / `xmnpu_ir.py` / importer / artifacts / SDK。
改动文件（仅三个）：

- `tools/xmnpu_passes.py`（+120 行，含复核后的 2 行 Abs 多输出 guard）
- `tools/test_xmnpu_passes.py`（+277 行，24 → 27 项测试，含 Abs 多输出负例）
- `notes/xmnpu-p3-simplify-ext.md`（本文件，新建，未跟踪）

## 1. 规则与实现位置

均为 `algebraic_simplify()` → `_pass_simplify()` 内的逐位安全规则（`simplify` pass 保持 opt-in，
默认 `compile_model` 行为不变；passes 顺序与注册名未变）。

1. **`Transpose(p) ∘ Transpose(p⁻¹) → identity`**（`tools/xmnpu_passes.py:1493-1544`）
   - 要求：外层 Transpose 单输入且其输出**不是图输出**（沿用 `_pass_simplify` 通用保护），
     内层 producer 是另一个 Transpose（单输入/单输出）；内层输出 `y` 满足
     `y == inner.outputs[0] == outer.inputs[0]`。
   - perm 校验：`_simplify_transpose_perm()`（`tools/xmnpu_passes.py:1368-1387`）接受缺省 perm
     （`reversed(range(rank))`，与 ONNX Transpose 缺省一致）或恰好为 0..rank-1 的两两不重复整数
     list/tuple；bool、非整数、长度不符、重复/越界 perm 返回 None，不化简。
   - `p1` = 内层 perm（作用于 x→y），`p2` = 外层 perm（作用于 y→z）；要求 `p2 == inverse(p1)`，
     且 `yv.shape == permute(xv.shape, p1)`、`zv.shape == permute(yv.shape, p2)`、
     `zv.shape == xv.shape`、`zv.dtype == yv.dtype == xv.dtype`、`zv.layout == xv.layout`。
     x/y/z 的 value metadata 缺失或异常一律跳过（外层 try 捕获，不产生部分改写）。
   - 改写：`_replace_uses(graph, out, x)`（外层输出替换为最内层输入），删除外层节点；
     内层节点只有在 **`y` 不再被任何未删除节点消费、且 `y` 不是图输出/图输入**时才一并删除。
     若内层输出仍有其它消费者或本身是图输出，则保留内层节点，只删除外层节点。
     因此不会破坏中间消费者、多输出图或图输出语义。
   - 中间有其它消费者时，`stats["simplified_nodes"]` 只计被删的外层节点（+ 恰当时内层），
     rule 名 `transpose(transpose_inv(x))`。

2. **`Max(x, x) → x`、`Min(x, x) → x`**（`tools/xmnpu_passes.py:1546-1564`）
   - 要求恰好 2 个输入、两个操作数是**同一个非空 SSA 名**（相同 producer/value），
     输出非图输出（通用保护），xv/zv 都存在且 dtype/shape/layout 一致。
   - dtype 边界：整数（i8/i16/i32/i64、u8/u16/u32/u64）与浮点 f16/f32/f64 启用；
     **fp8/fp8e5m2 与 bool 不启用**（is 判断先排除 fp8，再要求 `IR.dtype_info().kind in
     ("int","uint","float")`，bool 被排除）。
   - 数值论证（NaN/±0）：本仓 IR/前端语义对 Max/Min 采用 numpy `np.maximum`/`np.minimum`
     （host 参考与 pass 统一口径）。`np.maximum(x,x)`/`np.minimum(x,x)` 对任意位型**返回 x
     本身（不是仅 `f(f(x))==f(x)`）**——实测 f16 全部 65,536 个位型（含 ±0、±Inf、qNaN/sNaN
     各种 payload）`np.maximum(x,x)` 与 `np.minimum(x,x)` 逐位等于 x；f32 代表性 NaN payload、
     ±0、±Inf、sNaN 同样 0 差异；ORT CPUExecutionProvider（opset 13，f16/f32）对同操作数
     Max/Min 也逐位 0 差异。因此 NaN 传播/payload 与 -0 符号都保持不变，字节级等价。
   - rule 名 `max(x,x)` / `min(x,x)`；`_replace_uses(out→x)` 后删节点。
   - 说明：fp8 无本仓 numpy host 原生参考，跳过而非近似；bool 对 ONNX Max/Min 语义不属于
     数值域（ONNX Max/Min 通常不用于 bool），跳过并保持保守。

3. **`Abs(Abs(x)) → Abs(x)`**（`tools/xmnpu_passes.py:1565-1582`，作为允许的 ≤1 条安全幂等规则）
   - 要求外层 Abs 单输入；其输入 `y` 的 producer p 也是 Abs（p 非自身、未删除、单输入），
     y/z metadata 齐全且 dtype/shape/layout 一致；dtype 同 Max/Min：整数/uint/f16/f32/f64，
     fp8/bool 跳过（理由同上）。
   - 改写：外层输出重定向到内层 Abs 输出 `p.outputs[0]`，删除外层节点（保留内层）；
     rule 名 `abs(abs(x))`。
   - 数值论证：`abs(abs(x)) == abs(x)` 对浮点所有位型成立（包括 -0→+0 后保持 +0；
     NaN 符号位清零后第二次不变；±Inf 不变）；对整数 `numpy.abs` 在 INT_MIN 上的绕回位型
     也确定且 `abs(abs(v)) == abs(v)` 逐位成立（因此同样安全，属于 bit-exact 而非数学扩域）；
     对 uint 恒等。验证：f16 全 65,536 位型、f32 特殊位型（±0/±Inf/NaN payload/sNaN）
     `abs(abs) == abs` 0 差异。

**逐位保证的范围**：所有规则只在上述条件满足时改写；任一 metadata 缺失、perm 非法、
dtype 不支持、广播不匹配、外层输出为图输出或生产者链不成立时一律不化简（不会部分提交）。

## 2. 测试

新增测试（`tools/test_xmnpu_passes.py`）：

- `test_simplify_transpose_inverse_pairs`（第 548 行起）：正例（p 与 p⁻¹，包括缺省 perm
  反转对消）→ 规则计数 2 / 节点折叠；反例：非逆 perm、重复 perm（不化简）、第二 Transpose
  输出为图输出（保留）、中间输出有其它消费者（只删外层、保留内层）、metadata/shape 检查；
  用 `_eval_graph` 对 Max/Min/Abs 做 before/after 位级比较（含 f16 NaN payload、±0）；
  Transpose 用例检查节点消除/保留与输出重定向，所有合法图在改写后 `graph.verify()==[]`。
- `test_simplify_max_min_idempotent`（第 654 行起）：f16 普通/±0/±Inf/NaN payload 数值前后
  `bytes` 相等；i32 规则；不同操作数不化简；输出为图输出不化简；fp8 跳过。
- `test_simplify_abs_idempotent`（第 735 行起）：f16 含 ±0/NaN payload 前后 bytes 相等；
  i32（含 INT_MIN 位型）规则；输出为图输出保护；fp8 跳过。

基线（改前，/tmp/kc_simplify_baseline.log）：`24/24 passed in 26.02s`。
改后（/tmp/kc_simplify_after.log）：

```
tools/mlvenv/bin/python tools/test_xmnpu_passes.py
27/27 passed in 24.09s, 0 failed
```

其它只读验证（纯主机，未触设备）：

- `tools/mlvenv/bin/python -m py_compile tools/xmnpu_passes.py tools/test_xmnpu_passes.py` 通过。
- `tools/mlvenv/bin/python tools/test_xmnpu_passes.py --only simplify -v` → 4/4 passed。
- f16 全位型 / f32 特殊位型 numpy 幂等 & 恒等检查通过；ORT CPU Max/Min 同操作数 f16/f32
  0 位差异。
- 既有 `test_compile_default_sha_and_optin`、`test_e2e_local_models_bitwise` 均在 27/27 中通过，
  证明默认（未 opt-in）SHA 与模型端到端位级结果未因新规则改变；`_pass_simplify` 只在
  显式 `--opt` / `simplify` 启用时运行。

## 3. 边界与未决

- 未改动其它 pass 或默认编译路径；新规则仅在 `simplify` pass 中生效。
- 未修改 `xmnpu_lowering.py` / `xmnpu_ir.py` / importer / artifacts / SDK；未触设备/adb；
  **未 git commit**。
- `git diff --stat`（本次，初审时）：`tools/xmnpu_passes.py | 118 +`、`tools/test_xmnpu_passes.py | 257 +`；
  §4 修复后为 +120 / +277。
  当前工作树另有他人改动（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`、
  `notes/xmnpu-p1-elementwise-ext.md`），本任务未触碰。
- 文件 SHA256（初审版本，§4 修复前）：
  - `tools/xmnpu_passes.py`
    `cf73b8d835f9fdc91e05028d91dc4e2679b99366878bb32315357f53ec3e3a9f`
  - `tools/test_xmnpu_passes.py`
    `dd5e66e264a6262c5dcc30a6e7c7d38c0c26c587fbb07d61e406a26efc5c67b1`
- 遗留：无功能性阻塞；待 lead 审核后提交。未运行真机（按任务要求不触设备）；无设备侧影响。

## 4. 独立复核与修复（kc-model，2026-12-24 18:48）

- 初审见 `notes/xmnpu-p3-simplify-review.md`：**FAIL（1 MEDIUM）**。复核对
  `Abs(Abs(x))` 规则指出：原实现只检查内层节点 `p.op == "Abs"` 与单输入，未检查
  `len(p.outputs) == 1` / `p.outputs[0] == nd.inputs[0]`；对可通过 `graph.verify()`
  与 `verify_shapes()` 的多输出 Abs IR 反例（`Abs1(x→[a,b])`，`Abs2(b→c)`，
  `Relu(c→r)`），会错误地把消费者从内层 `b` 改接到 `a`。
- 已修复 `tools/xmnpu_passes.py`：在取 `p` 后增加 `len(p.outputs) != 1 or
  p.outputs[0] != nd.inputs[0]` 即 `continue`；`tools/test_xmnpu_passes.py`
  `test_simplify_abs_idempotent` 增加多输出 Abs 负例（`graph.verify()`、
  `verify_shapes()` 通过且化简后节点/输入不变）。
- 复跑：`tools/mlvenv/bin/python tools/test_xmnpu_passes.py` → `27/27 passed
  in 23.27s, 0 failed`。复核 LOW 项（Transpose 正例缺非自逆 perm、缺
  ONNX→compile 端到端、f32/f64/uint 数值覆盖不足、设备侧 NaN/±0 未验）保留为限制；
 真实 NPU 位级行为未验（无设备触碰）。

## 5. lead 收尾与回归（2026-12-24 18:59）

- 独立复核最终 PASS（`notes/xmnpu-p3-simplify-review.md` 141 行 /
  11,592 B / sha256 `14e50fd7ed5c7fc869e9e70dbc3177424e460b8057136794807ea2c1b0318471`；
  初审 FAIL 与 delta PASS 均保留）。
- 最终代码/测试：`tools/xmnpu_passes.py` sha256
  `42671e33ea536d0aba942a0dcd927c234c258c02f3912a819a6e42e4d41df1c0`（2,703 行，
  +120）；`tools/test_xmnpu_passes.py` sha256
  `002ca60cad4e1dac2743410726bf540920ec6464345a6da9894ff2330dff0a70`（1,494 行，
  +277）。工作树仅包含本轮 4 个源码/测试文件、4 篇新笔记与用户 AGENTS.md 变更。
- 主机回归：passes **27/27（25.05 s）**、lowering 135/135、IR 34/34（5.64 s）、
  compile 30/30、guard 209/209、preflight 65/65（3.033 s）、robustness 40/40、
  QA 26/26（34.8 s）；全部 rc=0。仅主机/离线，未触设备/ADB、未改 guard/preflight
  规则或 waiver、未新增 ELF/plan；真实 NPU 上 NaN/±0 行为与 opt-in 以外路径未验。
  LOW 项（Transpose 非自逆正例、ONNX→compile e2e、f32/f64/uint 覆盖）保留为限制。
