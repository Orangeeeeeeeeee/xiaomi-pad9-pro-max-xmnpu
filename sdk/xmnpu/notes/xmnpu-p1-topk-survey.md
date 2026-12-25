# xmnpu P1 TopK host 支持可行性调研（多输出 IR 约束）

- 日期：2026-12-25
- 分支/基线：`ice/topk-survey @ 85a6222`（`main`）
- 工作树：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_topk_survey`
- 性质：**只读/设计调研，不实现 TopK 生产代码**；不触设备/adb/su/NPU；不改 guard/preflight/阈值/默认行为；不改主仓/其他 worktree/文档同步文件。

## 1. 规范核实（ONNX 1.24 / opset 13–17 / TopK-11）

核实方式（host-only，本地 `tools/mlvenv`，`onnx 1.24.0`）：

```bash
export TMPDIR='/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_topk_survey'
tools/mlvenv/bin/python - <<'PY'   # onnx.defs + ReferenceEvaluator 探针
from onnx import defs
schema = defs.get_schema('TopK', 11, '')
...
PY
```

### 1.1 schema（`defs.get_schema('TopK', 11, '')`）

- domain: `""`（ai.onnx），`since_version=11`（覆盖 opset 13–17）。
- 输入：
  - `X`：`T`（tensor），必需。
  - `K`：`tensor(int64)`，必需。语义为“包含单个正值的 1D tensor”（schema doc: “integer argument k ... 1D tensor of a single positive value”；实际 ReferenceEvaluator 按 `ink[0]` 读取，**1D `[1]` 可用**；0-D scalar 在本环境 ReferenceEvaluator 上触发 `IndexError`，因此实现应按 schema 接受 1D 单元素，是否额外兼容 0-D 需显式决定并测试）。
- 输出（**2 个输出**）：
  - `Values`：`T`，与 `X` 同 dtype。
  - `Indices`：`I`（`int64`）。
- 属性（均 INT，可选）：
  - `axis` 默认 `-1`（沿该轴取 top-k；负轴按 rank 归一化，语义同 ONNX 通用规则）。
  - `largest` 默认 `1`（1=取最大 k 个，0=取最小 k 个）。
  - `sorted` 默认 `1`（1=结果排序；0=返回值/索引顺序**未定义**）。

### 1.2 形状/类型语义（schema doc + ReferenceEvaluator 实测）

- 输出 shape：`[a_0, ..., a_{axis-1}, k, a_{axis+1}, ..., a_{n-1}]`（仅 axis 维由 `dim` 变为 `k`，其余维与 `X` 相同）；`Values`/`Indices` shape 相同。
- `Values` dtype = `X` dtype；`Indices` dtype = `int64`（实测 f16 输入 -> `Values float16, Indices int64`）。
- `axis` 默认 -1（实测默认按最后一维）。
- `K` 可为 graph input，也可为 initializer/const（实测两者均可运行）。
- `K` 约束（ReferenceEvaluator 实测）：
  - `K>0` 必需；`K==0` -> `ValueError`（“k must be a single positive value, not 0”）。
  - `K<0` -> `ValueError`。
  - `K > axis_dim` -> 越界错误（`IndexError`）。
  - `K` 必须是“单个值”；非 1D 单元素形态不符合 schema 预期（实现应结构化诊断）。
- tie 语义（schema doc 明确 + 实测确认）：“Given two equivalent values, this operator uses the indices along the axis as a tiebreaker. That is, the element with the lower index will appear first.”
  - 实测：`x=[3,1,3,2,3], k=3, largest=1, sorted=1 -> Values [3,3,3], Indices [0,2,4]`（并列时原轴下标小者先）。
  - `largest=0, sorted=1`：`[1,2,3], [1,3,0]`（最小值优先，tie 同样按原下标小者先）。
- `sorted=0`：schema 明确“order ... is undefined”。ReferenceEvaluator 在本环境给出确定性结果（同一输入重复运行一致），但**不能把该确定性当作 ONNX 规范保证**；MVP 若支持 `sorted=0`，必须在文档/测试中写死“按本实现确定性行为/或固定策略”，并注明 ONNX 未规定顺序。
- shape inference：`K` 为 const 时可推断输出 axis 维为 `k`；`K` 为动态输入时无法静态推断该维（onnx shape_inference 对动态 K 仅保留符号/未知）。

## 2. 当前基线代码现状（与多输出/TopK 相关）

基线：`ice/topk-survey @ 85a6222`，`IR_OPS` 共 78（含 `ScatterND/ScatterElements`；**无** `TopK/ArgMax/ArgMin/GatherND`，这些在并行分支上）。`test_xmnpu_ir.py` 在本基线断言 `len(IR.IR_OPS)==78` / `len(IM.IMPLEMENTED_OPS)==78`。

### 2.1 IR（`tools/xmnpu_ir.py`）

- 数据结构已天然支持多输出：`Node.outputs: List[str]`（`ir.py:661-740` 左右）、`Graph.add_node` 接受 outputs 序列、`to_dict/from_dict` 原样保留、`verify` 逐个检查输出名/SSA/值存在（`ir.py:~980-1085`）且**不要求单输出**；只要求“至少一个输出”。
- `Graph.interpret`（`ir.py:1248-1415`）是**最小 host 解释器**，当前对已实现 op 显式单输出绑定：
  - ScatterND/ScatterElements/Identity 均检查 `len(nd.outputs) != 1` 后才 `env[nd.outputs[0]] = ...`。
  - 通用路径直接 `E_UNSUPPORTED_OP`（无通用多输出分发）。
  - 返回时按 graph outputs 名取值（与多输出无冲突）。
- 结论：IR 结构层无多输出阻塞；`interpret` 需要为 TopK 增加“写两个输出”的分支（局部改动）。

### 2.2 Importer（`tools/xmnpu_onnx_importer.py`）

- 核心已支持多输出：
  - `_OpResult.specs` 为按输出排列的 `(dtype, shape)` 列表（`~114-170`）；`_Ctx.outputs`/`check_nouts` 支持任意输出数。
  - 主循环（`~4565-4765`）按 `zip(res.specs, outs)` 校验/建 value/建 node，也支持 fold 产出多数组（`len(arrays)==len(res.specs)`，逐个写 const）；`Split` 已是真实多输出实现（`_op_Split` 返回多个 specs + fold 返回 list）。
  - 图输出 finalize 按名字检查存在即可（不假设单输出 producer）。
- 现有单输出约束主要是各 handler 自己的 `ctx.check_nouts({1})` / 显式拒绝（如 MaxPool 拒绝 Indices 第二输出、LayerNorm/BatchNorm 限制）。
- TopK 当前状态：`_UNSUPPORTED_HINTS["TopK"] = ...`（`~3940`），无 handler；因此会走 `E_UNSUPPORTED_OP`。
- 结论：importer 框架可直接承载 TopK 双输出；需新增 `_op_TopK`，不需要改核心 multi-output 机制。

### 2.3 Lowering（`tools/xmnpu_lowering.py`）

- 大量代码按单输出假设写死 `node.outputs[0]`（dispatch、buffer 命名、alias/ready/view 记录、各 `_lower_*`）。这是**设备/plan lowering 路径**，不是 host importer/IR interpret。
- 默认未知 op fail-closed：`E_LOWERING "lowering: op %r is not supported by P1 lowering (node %r)"`（`~5665` 附近）；ScatterND/ScatterElements 已有显式 fail-closed 提示（模式可复用）。
- `LOWERING_OPS` 无 TopK。
- 结论：若 TopK 仅做 host MVP，lowering 只需加一条显式 fail-closed（局部、安全）；**不应**尝试通用多输出 lowering。

### 2.4 Passes / 其他（`tools/xmnpu_passes.py` 等）

- `xmnpu_passes.py` 存在多处 `len(nd.outputs) != 1` 守卫/`outputs[0]` 假设（CSE/常量折叠/死代码/模式匹配等）。这意味着：多输出节点通常会被这些 pass **跳过（保守）**，但必须逐点确认没有“先取 outputs[0] 再假设唯一输出”的不安全路径。
- `xmnpu_lowering.py` / 其他工具也有 `outputs[0]` 假设（见 grep），但都在 lowering/代码生成侧；host-only TopK 不会进入设备 lowering。

## 3. TopK host MVP 的最小安全改动清单（建议范围）

> 目标：**仅 host importer + IR interpret（可选常量折叠）+ lowering fail-closed**；不触 plan/device/kernel/runtime/ABI/ELF。

### 3.1 IR（`tools/xmnpu_ir.py`）

1. `EXTRA_OPS` 增加 `"TopK"`；`OP_CATEGORY["TopK"] = "index"`（或 `"reduction"/"sort"`，但需与现有分类风格一致；建议单独注释说明为 host-only MVP）。
2. `IR_OPS`/计数随之 +1（本基线 78 -> 79；注意与并行分支 ArgMax/ArgMin/GatherND/GatherElements 合并时需调和计数，属集成问题）。
3. `Graph.interpret` 增加 `TopK` 分支（局部，放在现有特例附近）：
   - 输入：`data, k_tensor`（2 输入）；属性：`axis` 默认 -1，`largest` 默认 1，`sorted` 默认 1。
   - 校验：`k_tensor` 为 int64（或可接受可安全转 int64 的标量/1D 单元素，按决策固定）；取单个 k 值；`k>=1 && k<=axis_dim`；axis 归一化；rank>=1。
   - 语义：沿 axis 取 top-k；tie 按原下标小者先（与 schema 一致）；`largest` 控制最大/最小；`sorted==1` 按值排序（tie 已由下标稳定）；`sorted==0` 采用**确定性策略**（建议与 ReferenceEvaluator 对齐的稳定选择/或显式文档化），并在 note/测试中固定。
   - 输出：**两个** `np.ndarray`（Values dtype 与 data 一致，Indices dtype int64），写入 `env[nd.outputs[0]]` 和 `env[nd.outputs[1]]`；校验 `len(nd.outputs)==2`。
4. 不改 verify/拓扑/SSA 通用逻辑（已兼容多输出）。

### 3.2 Importer（`tools/xmnpu_onnx_importer.py`）

1. 移除 `_UNSUPPORTED_HINTS["TopK"]`。
2. 新增 `_op_TopK(self, ctx)`：
   - `ctx.check_nouts({2})`（Values, Indices 顺序固定为 ONNX 输出顺序）。
   - `ctx.check_inputs(2, 2)`；`X=data`，`K=K`。
   - `K` 必须为 const/initializer（推荐强制，`E_ATTR_VALUE/E_UNSUPPORTED_OP` 风格按现有习惯；理由见 §4.1）；解析为单个 int64 标量值（接受 shape `[1]`，可选接受 `[]` 但需谨慎）。
   - 属性：`axis` 默认 -1（归一化）；`largest` 默认 1 仅 {0,1}；`sorted` 默认 1 仅 {0,1}（严格）。
   - `data` 静态 shape、rank>=1；axis 合法；`k>=1 && k <= data.shape[axis]`（否则 `E_SHAPE_INFER/E_ATTR_VALUE`）。
   - 输出 specs：`[(dx, out_shape), ("i64", out_shape)]`，其中 `out_shape` = data.shape[:axis] + (k,) + data.shape[axis+1:]。
   - fold（可选但建议）：当 `X` 也是 const 时可折叠（复用 numpy 实现）；一般 `X` 非 const 则不折叠。折叠必须返回 2 个数组。
3. 不改 importer 核心多输出/折叠/SSA 逻辑。

### 3.3 Lowering（`tools/xmnpu_lowering.py`）

1. 在 dispatch 中对 `TopK` 显式 fail-closed（仿 ScatterND/ScatterElements 文案）：
   - `E_LOWERING`，node/op 上下文完整；hint 明确“host importer/IR interpret MVP only; no device/kernel/runtime/topk ABI wired; TopK 输出为双输出（Values/Indices）且需要排序/选取内核，当前未支持”。

### 3.4 测试（建议，若进入实现阶段）

- 新增 `tools/test_xmnpu_onnx_topk.py`（host-only）：
  - 正例：rank1/2/3；axis=-1/0/正轴；largest 0/1；sorted 1；k=1/若干；f32/f16/int32（Values dtype 跟随输入，Indices int64）；K 为 initializer const（1D `[1]`）；与 `onnx.reference.ReferenceEvaluator` 对拍（**仅 `ImportError` 跳过，不吞断言/运行异常**）+ 独立 numpy 参考对拍。
  - tie 用例（并列值）验证 indices 按原下标小者先。
  - `sorted=0`（若实现）单独标注“按实现确定性行为”并与 ReferenceEvaluator 对拍（同时记录 spec 未定义）。
  - 负例：动态 K（非 const）-> 结构化诊断；K<=0 / K>axis_dim；axis 越界；largest/sorted 非 0/1；K dtype 非 int64；非 1D 单元素 K；rank0；输出数不是 2（模型构造）等。
  - lowering fail-closed（`E_LOWERING`）。
- 更新 `tools/test_xmnpu_ir.py`：registry 计数 78->79（本基线）+ TopK 注册/非 lowerable 断言；注意并行分支合并冲突。
- 回归：`py_compile`；`test_xmnpu_ir.py`；现有 scatter/gather/gather_elements/gather_nd/argmaxmin（存在的分支）/lowering/passes 定向回归。**不跑全量重型套件**（按要求）。

## 4. 风险与约束

### 4.1 关键风险

1. **K 必须静态可知（MVP 约束）**：TopK 输出 shape 的 axis 维 = `k`。当前 importer/IR 形状体系要求静态 int 维；动态 K 会导致输出 shape 无法静态推断，importer 现有路径会失败/不一致。**建议 MVP 强制 K 为 const initializer/folded scalar(1D 单元素) int64**，否则 `E_*` 诊断（类似 GatherElements 对 indices 的约束）。
2. **`sorted=0` 语义未定义**：ONNX 允许任意顺序。若实现/测试绑定 ReferenceEvaluator 的具体顺序，会形成“实现定义”而非“规范定义”；需在 note/测试显式声明。最保守：MVP 仅支持 `sorted=1`（或支持但文档化确定性策略）。
3. **多输出节点对 pass 的潜在影响**：`xmnpu_passes.py` 多处假设单输出；虽多数有 `len(outputs)!=1` guard（会跳过），但仍需审计“先取 `[0]` 再使用”的路径（如死代码/常量传播/模式匹配）。TopK host-only 不进 lowering，但会进 IR/importer/passes 管线。
4. **lowering/图编译单输出假设广泛**：`xmnpu_lowering.py` 大量 `node.outputs[0]`；TopK 若误入 lowering 会出错——必须显式 fail-closed（不是默认 unknown 也可，但显式更清晰，含 multi-output/无 ABI 原因）。
5. **K=0 / 负数 / 超界 / 非 int64 / 非单元素**：ReferenceEvaluator 对 K<=0、越界报错；MVP 必须结构化诊断，不可裸异常。
6. **标量 K 表示**：schema 文本说 1D 单值 tensor，但 ONNX 也常见 scalar；ReferenceEvaluator 本环境对 0-D K 取值失败（`ink[0]`），但 1D `[1]` 正常。建议实现接受 1D 单元素（必须）并可选接受 0-D（若接受需专门处理取值）。
7. **并行分支计数冲突**：本基线 IR_OPS=78；ArgMax/ArgMin 分支已做 +2（到 79/81 视基线），GatherElements/GatherND 也各 +1。TopK 实现会再 +1，合并时需调和 `test_xmnpu_ir.py` 计数与断言。
8. **无设备/无 kernel**：TopK 需要选取/部分排序内核（axis 方向 top-k），当前无 NPU kernel/ABI；本调研不触碰。

### 4.2 不建议在 MVP 中做的事

- 不做动态 K、非常量 K。
- 不做 device/lowering/runtime plan/ELF/ABI。
- 不做 `sorted=0` 的“未定义顺序”放任（要么拒绝，要么固定确定性并声明）。
- 不做通用多输出 lowering 框架重构（超出 P1 小步）。

## 5. 工作量评估与建议

### 5.1 工作量（host MVP，小步）

- **S（小）/约 0.5–1 个子代理回合**（前提：严格按 const-K + 静态 shape + fail-closed lowering 范围，不动 passes/lowering 通用逻辑）：
  - IR 注册 + interpret 分支：~60-120 行。
  - importer `_op_TopK`：~80-140 行。
  - lowering fail-closed：~10 行。
  - 测试：~150-250 行。
  - note：1 个 md。
- 风险主要在“多输出首次作为真实语义节点（非 Split 折叠/非 MaxPool 拒绝）”的 pass 兼容性审计；需要跑定向回归（ir/importer/lowering/passes/现有 gather/scatter/argmaxmin）。

### 5.2 推荐

**推荐做 host MVP（保守范围），但排在当前已落地 MVP（GatherElements/GatherND/ArgMax/ArgMin）之后、作为下一小步。**

推荐顺序/范围：
1. 先做 **TopK host-only MVP（const K、静态 X、axis/largest/sorted 严格校验、双输出 Values/Indices、lowering fail-closed）**。
2. 强制约束：`K` 必须为 const int64 1D 单元素（值>0 且 <= axis_dim）；`axis` 归一化；`largest/sorted in {0,1}`；`X` 静态、rank>=1、dtype 在项目支持集内；输出 Values dtype=X dtype、Indices int64。
3. `sorted=0` 若支持，测试按 ReferenceEvaluator 确定性对拍，但文档注明 ONNX 顺序未定义；若想更保守可先仅支持 `sorted=1`（实现更简单、语义更稳）——**建议默认支持 0/1 但固定确定性行为并写清**。
4. 不改 device/lowering/plan/kernel/ABI；不改 passes 通用逻辑（除非审计发现真实 bug，且需单独最小补丁+证据）。
5. 合并时注意 IR_OPS 计数与并行分支冲突（与 GatherElements/GatherND/ArgMax/ArgMin 同类问题）。

**不建议暂缓的理由**：多输出核心机制在 importer/IR 结构层已存在（Split 先例）；改动可局部、可 fail-closed、可被 host 测试完全覆盖。

**需要暂缓/升级评审的触发条件**（出现则停止并报告）：
- 发现 passes 对多输出节点存在非守卫的 `outputs[0]` 写坏语义（非“跳过”）且修复会扩散；
- 需要支持动态 K（会牵涉形状系统/推断）；
- 要求设备 lowering/kernel（缺 top-k NPU kernel/ABI，超出 host MVP）。

## 6. 证据/复现（本调研）

```bash
cd '/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_topk_survey'
export TMPDIR='/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_topk_survey'

# schema
tools/mlvenv/bin/python - <<'PY'
from onnx import defs
s=defs.get_schema('TopK',11,'')
print([(i.name,i.type_str) for i in s.inputs])
print([(o.name,o.type_str) for o in s.outputs])
print({n:(a.type.name, (defs.get_schema('TopK',11,'').attributes[n].default_value and __import__('onnx').helper.get_attribute_value(a.default_value))) for n,a in s.attributes.items()})
PY

# ReferenceEvaluator 语义探针（见本调研命令记录：ties/axis/largest/sorted/K const/input/K<=0/K>dim/f16）
tools/mlvenv/bin/python - <<'PY'  # (probe script used in-session)
...
PY

# 代码定位
grep -n "TopK" tools/xmnpu_onnx_importer.py tools/xmnpu_lowering.py tools/xmnpu_ir.py
grep -n "check_nouts\|class _OpResult" tools/xmnpu_onnx_importer.py
grep -n "def _op_Split" tools/xmnpu_onnx_importer.py
grep -n "outputs\[0\]\|len(nd.outputs) != 1" tools/xmnpu_ir.py tools/xmnpu_lowering.py tools/xmnpu_passes.py
```

（本调研未修改任何 py/测试/文档以外的生产代码；未跑设备/重型全量套件。）
