# xmnpu P1 TopK host MVP（多输出）实现笔记

- 日期：2026-12-25
- 分支：`ice/topk-mvp`（基线 `main 85a6222`）
- 前置：调研提交 `e1bbf6e`（`notes/xmnpu-p1-topk-survey.md`，cherry-pick 自 `edb47e2`）
- 约束：仅主机/离线（importer + IR interpret + 诊断/lowering fail-closed）；不触设备/adb/su/NPU；不改主仓/其他 worktree/文档同步文件；不改 guard/preflight/阈值/默认行为；不新增 ELF/plan/device/kernel/runtime/topk ABI。

## 1. 规范/范围（ONNX TopK-11, opset 13–17）

- 输入：`X`（任意 importer 支持 dtype，静态 shape，rank>=1），`K`（int64，**常量 initializer，1-D shape `[1]`**，值 k∈[1, axis_dim]）。
- 属性：`axis` 默认 -1（支持负轴）、`largest` 默认 1、`sorted` 默认 1；`largest/sorted` 仅接受 0/1。
- 输出（2 个）：`Values`（dtype 同 `X`，shape 为 X 在 axis 维替换为 k）、`Indices`（int64，同 shape）。
- 语义：
  - `largest=1` 选最大 k 个，`largest=0` 选最小 k 个。
  - tie 规则：值相同按**原轴索引较小者优先**（与 ONNX schema/ReferenceEvaluator 一致）。
  - `sorted=1`：选中元素按 value（按 largest 方向）再按原索引排序输出。
  - `sorted=0`：ONNX 规范未定义顺序；本 MVP 采用**确定性顺序**（按 value 方向 + 原索引选中后保持该确定性顺序，不做额外重排），测试仅验证 value/index 对应与集合一致，不把 ReferenceEvaluator 的 `sorted=0` 顺序当规范。

## 2. 代码改动（最小）

- `tools/xmnpu_ir.py`
  - `EXTRA_OPS`/`OP_CATEGORY` 注册 `TopK`（`index`，registry 78→79）；`IR_OPS`/`IMPLEMENTED_OPS` 随注册表同步。
  - `Graph.interpret` 新增 `TopK` 分支：校验 2 输入/2 输出、K 为 int64 1-D `[1]` 单元素、axis/largest/sorted/k 范围；按“值主键 + 原索引次键”选择（tie 保低索引），`sorted=1` 再按值/索引排序，`sorted=0` 保持确定性选择顺序；写出 `Values`(dtype X) 与 `Indices`(int64)。
- `tools/xmnpu_onnx_importer.py`
  - 移除 `_UNSUPPORTED_HINTS["TopK"]`；新增 `_op_TopK`：`check_nouts({2})`/`check_inputs(2,2)`；严格 attrs（axis/largest/sorted）；X dtype 必须在 importer `DTYPES`；K 必须 const initializer + int64 + shape `[1]` + k∈[1,axis_dim]；axis 范围检查；输出 specs `[(dt,out_shape),("i64",out_shape)]`；常量折叠（X/K 均 const 时）返回 values+indices。
- `tools/xmnpu_lowering.py`
  - `TopK` 显式 fail-closed `E_LOWERING`（说明 host IR/importer MVP 存在但无 device/kernel/runtime topk ABI；给出 MVP 约束 hint），避免误入 plan lowering。

## 3. passes 多输出审计（证据）

审计对象：`tools/xmnpu_passes.py` 中 `outputs[0]`/单输出假设。
- 安全（有守卫）：`_is_fusable_node` 要求 `len(nd.outputs) != 1` 直接返回 False，故 pointwise fusion 不会触及 TopK；abs(abs) 简化要求 `len(p.outputs)==1` 且输出/输入匹配；qdq/conv pattern、BN affine fold 等均有单输出约束；DCE/const-fold 按 outputs 列表处理。
- 可见但不误伤：checker 的 `nd.outputs[0] if nd.outputs else None` 仅用于单输出 op 的预期名提示；reshape/transpose 等 const-fold 路径读取 `outputs[0]` 但这些 op 本身单输出且 fold 只在匹配结果时写回。
- 结论：**未发现会误改/误删 TopK 双输出的非守卫语义路径**；本次不改 passes 代码，仅新增回归测试 `test_passes_preserve_topk_multi_output`（`optimize_graph` 后 TopK 仍为双输出且 interpret 结果不变）。

## 4. 结构化诊断/负例（无裸异常）

- importer/IR：`E_DTYPE`（X 非支持 dtype / K 非 int64）、`E_ATTR_VALUE`（K 非 const/非 `[1]`/多元素/k 越界/axis 越界/largest|sorted 非 0|1）、`E_SHAPE_INFER`（rank0）、`E_GRAPH`/`E_UNSUPPORTED_OP` 由通用校验兜底。
- lowering：`E_LOWERING`（TopK host-only，不进 device lowering）。

## 5. 测试与证据

- `tools/test_xmnpu_onnx_topk.py`：**26/26 PASS**（正例：rank1/2/3、axis=-1/0/1/负轴、largest 0/1、sorted 0/1、ties 低索引优先、f16/i32/u8、k==axis_dim、X const 折叠；负例：K 非 const/0-D/非 int64/多元素/axis OOB/k==0/k>dim/sorted|largest 非法/rank0/不支持 dtype(bf16)；lowering fail-closed；passes 保留双输出）。ReferenceEvaluator 仅 `ImportError` 跳过；`sorted=0` 对 ReferenceEvaluator 仅做集合/值-索引一致性校验（顺序未定义）。
- `python -m py_compile tools/xmnpu_ir.py tools/xmnpu_onnx_importer.py tools/xmnpu_lowering.py tools/xmnpu_passes.py tools/test_xmnpu_ir.py tools/test_xmnpu_onnx_topk.py`：**PASS**。
- `tools/test_xmnpu_ir.py`：**36/36 PASS**（registry 78→79；TopK/ScatterND/ScatterElements host-only 非 lowerable 断言）。
- `tools/test_xmnpu_passes.py`：**35/35 PASS**。
- `tools/test_xmnpu_lowering.py`：**311/311 PASS**。
- `tools/test_xmnpu_onnx_gather.py`：**12/12 PASS**。
- `tools/test_xmnpu_onnx_scatter.py`（ScatterND）：**12/12 PASS**。
- `tools/test_xmnpu_onnx_scatter_elements.py`：**16/16 PASS**。

## 6. 限制/未做

- 仅 host MVP：无 plan/device/kernel/runtime/topk ABI/ELF/lowering 实现；TopK lowering 明确 fail-closed。
- K 仅支持 const int64 1-D `[1]`（不支持 runtime/dynamic K、0-D scalar K、多元素 K）；X 仅静态 shape。
- `sorted=0` 顺序按本实现确定性处理（非 ONNX 规范承诺）；不支持 bf16 等 importer 未注册 dtype。
- 未跑设备/全量重型套件；未 push；未改主仓/其他 worktree/文档同步文件/guard。
