# P1 Scatter 覆盖可行性调研（主机只读）

> **状态与口径（Round 59 集成，2026-12-25）**：仅主机/离线只读调研；**Scatter 尚未实现**
> （ONNX importer v2 仍以 `E_UNSUPPORTED_OP` 拒绝），**未设备验证**；未改生产代码/guard/ABI，未新增 ELF/plan。

- 日期：2026-12-25
- 分支/基线：`ice/p1-scatter-survey @ ab7000b`
- 任务：`Timeline: tree=tree-0660ddd2eb4d0074; tasks=p1-scatter-survey`
- 约束：只读调研 + 本笔记；不改生产代码；不触设备/adb/su/NPU；不 push；不在 `/tmp` 建大文件。

## 1. 结论（先行）

1. **当前 v1/v2 主链路不支持 Scatter**：ONNX importer v2 对 `ScatterND`/`ScatterElements` 直接报 `E_UNSUPPORTED_OP`（带 hint）；IR/lowering/graph compiler/guard/preflight 无 scatter op/节点/校验路径；23 个模型库 ONNX 中未检出 Scatter 算子。
2. **现成底座只有 xnnl 侧有限 ScatterNd 探针证据**，不能直接等同于 ONNX ScatterND 语义：xnnl `ScatterNd` 已实测的是 `reduction=0`、rank2、`indices` int32 LINEAR、同 dtype/shape 约束下的 overwrite 语义；ONNX ScatterND/ScatterElements 的 indices=int64、axis/negative index/OOB/duplicate/reduction 规则更宽，且项目当前无 scatter ABI/内核接入 xmnpu plan/runner 的证据。
3. **不建议 P1 直接做“通用动态 Scatter”**。最小安全增量应限定为：**主机 importer/lowering 仅支持静态、可证明安全的常量索引 Scatter 子集**（先 `ScatterND`，`reduction=none`，indices 为 initializer 常量，负索引可静态归一化，越界/重复按 ONNX 规则在导入期明确拒绝或按语义处理），通过 IR 分解为已有 copy/slice/concat/gather-like 搬移原语或显式逐元素写计划；动态 indices / 通用 reduction / ScatterElements 继续给清晰 `E_UNSUPPORTED_OP`/`E_SCATTER_*` 诊断。
4. **阻塞点**：通用运行时 scatter 需要新 kernel/ABI/描述符/guard 证据；当前 ISA/ABI 缺口表明确“scatternd ABI 待抓”，P1 不应生成新 scatter 编码。

## 2. 调研范围与证据来源

阅读/检查：
- 路线图/架构/状态：`notes/xmnpu-general-compiler-roadmap.md`、`notes/xmnpu-compiler-architecture.md`、`notes/xmnpu-toolchain-status.md`
- 前端调查：`notes/xmnpu-p1-frontend-v2-survey.md`
- ISA/语义缺口：`notes/xmnpu-isa-gaps.md`、`notes/xnnl-fg-semantics.md`
- 代码：`tools/xmnpu_onnx_importer.py`、`tools/xmnpu_ir.py`、`tools/xmnpu_lowering.py`、`tools/xmnpu_guard.py`、`tools/xmnpu_preflight.py`、`tools/xmnpu_graph_compiler.py`、`tools/xmnpu_model_lib.py`
- xnnl 探针/原型（背景）：`tools/npu/src/xnnl_fg_semantics_probe.cpp`、`tools/npu/src/xnnl_ops_probe2.cpp`、`tools/npu/fullgraph_model.py`
- 模型库：`models/**/*.onnx`（用 onnx loader 扫描 op_type）

## 3. ONNX 语义（opset 13–17）

> 依据：本机 `onnx.defs.get_schema`（opset 13/16/18 查询）+ ONNX 算子语义。项目目标 opset 为 13–17（`notes/xmnpu-general-compiler-roadmap.md:11`，`tools/xmnpu_onnx_importer.py` 头注释 opset 13–17）。

### 3.1 ScatterND

Schema（`onnx.defs`）：
- since version: 13（domain `""`）
- inputs: `data(T)`, `indices(tensor(int64))`, `updates(T)`
- output: `output(T)`
- attrs: `reduction` STRING, optional, default none（v16/v18 schema 可见；v13 语义基线为 none）

语义要点（v1 调研口径）：
- 输出 `output` 是 `data` 的拷贝后按 `indices` 写入 `updates` 的结果；`output.shape == data.shape`，dtype 与 `data/updates` 一致。
- `indices` 必须是 int64；最后一维 `indices.shape[-1] = K` 表示索引元组长度（不是索引条数），要求 `K <= rank(data)`。
- `updates.shape` 必须等于 `indices.shape[:-1] + data.shape[K:]`（即每个索引元组定位到 `data` 的一个切片）。
- `indices` 的每个分量选择对应轴位置；负索引语义（若允许）按轴长度归一化；越界为错误。
- `reduction`：
  - `none`：覆盖写（duplicate index 行为在 ONNX 规范中属于未定义/实现敏感；安全子集应拒绝重复）。
  - `add/mul/max/min`：对同一位置重复写入按 reduction 聚合（opset 16+ 属性）。
- 对静态 shape 编译器：`data/indices/updates/output` shape 必须静态可推导；`indices` 值若为动态，则无法在编译期展开为确定写地址。

### 3.2 ScatterElements

Schema（`onnx.defs`）：
- since version: 13
- inputs: `data(T)`, `indices(Tind)`, `updates(T)`；`Tind` 为 int32/int64
- output: `output(T)`
- attrs: `axis` INT optional default 0；`reduction` STRING optional（v16+）

语义要点：
- 输出是 `data` 的拷贝后沿 `axis` 按 `indices` 写入 `updates`；`indices.shape == updates.shape`，rank 与 `data` 相同。
- `axis` 可负（归一化到 `[0, rank)`）。
- `indices` 元素给出目标轴上的位置；负索引归一化后必须在范围内；越界错误。
- `reduction`：`none/add/mul/max/min`（同上，`none` 为覆盖；重复索引在 none 下不安全）。
- 与 ScatterND 区别：ScatterElements 按元素/轴定位，不携带“索引元组长度 K”；更像 gather_elements 的写版本。

### 3.3 相关算子（顺带）

- `GatherND` / `GatherElements`：读版本；importer 当前也未支持（`tools/xmnpu_onnx_importer.py:3760-3761`）。GatherND 与 ScatterND 共享 indices 元组/shape 规则；GatherElements 与 ScatterElements 共享 axis/indices shape 规则。若后续做 Scatter，可复用“索引规范化/边界检查/shape 推导”公共逻辑。
- 已支持 `Gather`（axis=0 限制较强）可作为实现思路参考，但 Gather 是读、Scatter 是写+别名敏感。

## 4. 当前支持现状（代码证据）

| 层 | 现状 | 证据 |
|---|---|---|
| 模型库/规格 | Scatter/ScatterND/ScatterElements 被列为 v1 目标/扩展关注项；模型库未见实际使用 | `tools/xmnpu_model_lib.py:89`；`notes/xmnpu-general-compiler-roadmap.md:13,24,49`；`models/**/*.onnx` 扫描结果：0 个含 Scatter op |
| ONNX importer v2 | 明确拒绝，诊断 `E_UNSUPPORTED_OP`，hint 来自 `_UNSUPPORTED_HINTS` | `tools/xmnpu_onnx_importer.py:3762-3763`（hints）；`4418-4433`（handler 缺失 -> `E_UNSUPPORTED_OP`，message 含 "not supported by importer v2 (opset 13-17 subset)"，hint 取 `_UNSUPPORTED_HINTS`） |
| IR v2 | 无 Scatter op 定义/专门校验；通用节点结构可承载但无语义/shape 规则 | `tools/xmnpu_ir.py` 无 Scatter 字符串；IR 设计为通用 op 容器（`notes/xmnpu-compiler-architecture.md` 说明 Graph IR v2） |
| Lowering | 无 Scatter 分支；只有 Gather(axis=0) 专门 lowering | `tools/xmnpu_lowering.py:166`（Gather op entry）、`:4465-4635`（`_lower_gather`，axis=0/常量或受限运行时索引/K<=64）；全文件无 Scatter 实现 |
| Graph compiler / codegen | 无 Scatter 节点编译 | `tools/xmnpu_graph_compiler.py` 无 Scatter；有 gather 相关实现（非 scatter） |
| Guard / preflight | 无 scatter 专项规则；有 gather*TmaSt 线程/K 硬保护（说明运行时 index 类 kernel 风险已被 guard 建模） | `tools/xmnpu_guard.py:1749-1752,1779-1797,11086-11140`（`E_GATHER_THREADS`/`GATHER_TMA_MAX_K=64`/slot 检查）；无 Scatter 规则；`tools/xmnpu_preflight.py` 无 Scatter |
| ISA/ABI/runner | 无 xmnpu scatter 指令/描述符/runner ABI 接入证据；ISA 缺口表标记 scatternd ABI 待抓 | `notes/xmnpu-isa-gaps.md:35`（row 12）；`notes/xmnpu-toolchain-status.md:27,83,87,350`（scatter 未做/ABI 未抓） |
| xnnl 参考原型（非 xmnpu 主链） | 有 ScatterNd CreateGraph 探针与 fullgraph 试验，但受限且不等于 ONNX/importer 支持 | `notes/xnnl-fg-semantics.md:89-176`（ScatterNd 11 参、rank2、indices int32 LINEAR、reduction 必须 0、overwrite/copy-in、同 VA 双描述符实测）；`tools/npu/src/xnnl_fg_semantics_probe.cpp:101,726,893,1019`；`tools/npu/src/xnnl_ops_probe2.cpp:176`；`tools/npu/fullgraph_model.py:291,294,316,348,...`（xnnlScatterNdCreateGraph int8 reduction=NONE 用于 concat/D2S 原型） |

### 4.1 为什么当前会拒绝（实际路径）

1. `tools/xmnpu_onnx_importer.py:3762-3763` 将 `ScatterND`/`ScatterElements` 放入 `_UNSUPPORTED_HINTS`（提示“outside the current v1 op subset”）。
2. `_process_nodes` 遍历 ONNX 节点时查找 `_op_<OpType>` handler（`tools/xmnpu_onnx_importer.py:4418-4433`）；Scatter 无 handler，直接抛 `XmnpuError("E_UNSUPPORTED_OP", ..., node/op/hint)`。
3. 由于 importer 阶段即失败，IR/lowering/guard 不会收到 Scatter 节点；因此不存在后续 silent fallback。

这是正确的 fail-closed 行为（符合 AGENTS.md “不静默降级/忽略不支持属性”）。

## 5. xnnl ScatterNd 实测边界 vs ONNX 需求

| 维度 | xnnl ScatterNd 实测（参考） | ONNX ScatterND/ScatterElements | 差距 |
|---|---|---|---|
| API/位置 | `xnnlScatterNdCreateGraph`（xnnl 图 API），11 参 | ONNX 算子，进入 xmnpu importer/IR/lowering | 不在 xmnpu 编译链 |
| indices dtype | INT32（校验） | ScatterND: int64；ScatterElements: Tind int32/int64 | dtype/宽度不一致 |
| indices layout | `LAYOUT_LINEAR` 必须；NHWC indices 拒绝 rc=1 | ONNX tensor 语义，无 xnnl layout 概念 | 需映射/校验 |
| rank/shape | rank 1..6；`updates.rank == indices.rank-1+in.rank-indices.shape[last]`；out.shape==in.shape | 同构规则（ONNX 规范）；ScatterElements 还有 axis/同 rank | ScatterElements 语义不同 |
| reduction | 必须 0（`XNNL_REDUCE_NONE`），否则 rc=2 | none/add/mul/max/min（reduction attr） | add/mul/max/min 无证据 |
| 负索引/越界/重复 | 探针未覆盖负索引/越界/重复；语义为 overwrite copy(in) 再写 updates | ONNX：越界非法；负索引归一化；重复在 none 下实现敏感 | 必须显式定义 |
| 实测范围 | rank2 [16,16] int8，K=4/8，inplace/独立 out、两节点链、同 VA rank2/rank4 view | 任意静态 rank/dtype/shape（v1 仍受静态 shape 限制） | 仅极窄证据 |
| 设备 ABI | “scatternd ABI 待抓” | 需要 xmnpu plan/kernel ABI 才能落地 | 缺口明确（ISA gaps row 12） |

## 6. 可行路径对比

### 路径 A：编译期常量 indices 分解（推荐作为 P1 最小增量）

思路：仅当 `indices`（及 ScatterElements 的索引张量）是 initializer/常量且形状静态时，在 importer 或 lowering 前分解为已有静态搬移节点。

可分解形态（保守）：
- `ScatterND, reduction=none, K==rank(data), indices 为常量`：每个索引元组定位一个标量/切片。可分解为 `out = Identity/Copy(data)` + 对每个 update 位置执行受限的切片写入。
- `ScatterElements, reduction=none, indices 常量`：可按 axis 展开为逐位置赋值/拼装。
- 实现载体可选：importer 生成 `Where/Concat/Slice` 等组合（但“写单点”表达笨重）；或 lowering 生成已有 copy/gather/tile/copy2d 序列；或新增 IR 内部 op 但 lowering 仍受限。

优点：
- 不需要新设备 ISA/ABI/内核；可先走 `interpret`/host 仿真。
- 完全静态、可做越界/负索引/重复索引检查，fail-closed。
- 与项目“先本地后真机、静态 shape、清晰诊断”一致。

缺点/风险：
- 仅覆盖常量 indices；动态 indices 常见于高级模型但 P1 静态子集可暂不支持。
- 展开后节点数可能膨胀（索引条数 * 切片大小）；需预算/上限。
- “写入同一输出 buffer 的多个切片”需要明确别名/顺序语义；若映射到底层 buffer 写，必须保证不产生未定义重叠写或按 ONNX 定义顺序处理重复索引。
- ScatterElements 的一般轴写在现有 IR/lowering 中没有通用原语，可能需要先引入内部 `Scatter`/`CopySliceAssign` 节点再在 lowering 受限展开。

### 路径 B：动态 indices 运行时 kernel（不建议 P1 首选）

思路：为 ScatterND/ScatterElements 增加 runtime kernel（类似 gather，但执行写入）。

需要的条件：
- 新内核/ISA/ABI：索引读取、地址计算、边界检查、reduction 原子/串行策略、dtype 支持矩阵；当前 `scatternd ABI 待抓`（`notes/xmnpu-isa-gaps.md:35`）。
- TMA/DMA/描述符：通用 scatter 不是简单连续 copy2d；可能需要逐元素/逐切片访存，TMA 描述符形态未验证。
- guard/preflight：索引范围、K/rank/dtype、reduction、重复索引策略、buffer alias/barrier、线程/资源上限。
- 并发/安全：动态 indices 可能越界/重叠写；设备侧越界可导致内存破坏/挂死，违反 AGENTS.md 安全红线。

优点：
- 通用，覆盖动态 indices。

缺点：
- 证据不足、风险高；需要真机 ABI 抓包与 kernel 原型，不符合本轮“主机只读调研、不触设备”。
- reduction/add/mul/min/max 需要定义冲突写语义与原子性；ONNX none+重复索引本身也不应静默。

### 路径 C：仅扩展诊断/能力矩阵（可立即做，低风险）

思路：不实现 scatter，但把拒绝原因细化为按 op/属性的结构化诊断（reduction 非 none、动态 indices、indices dtype、rank 约束），并补模型库/前端矩阵。

优点：零运行风险，改善可观测性。
缺点：不提升覆盖。

## 7. 推荐的最小安全增量（主机+interpret/仿真，不触设备）

### 7.1 推荐范围（MVP）

仅支持 **ScatterND** 的一个极窄静态子集：
- `reduction == "none"`（缺省）；
- `data/updates` dtype 在现有 IR 支持的数值 dtype 内（先 f16/f32/i32/u8/i8 等与现有搬移能力一致的子集；具体以 lowering 能力表为准）；
- `indices` 为常量 initializer（int64），可在导入期转为静态 int64 数组；
- `data/indices/updates/output` shape 全静态；
- `indices.shape[-1] == rank(data)` 或受控的 K（先要求 `K == rank(data)`，即逐元素点写，避免切片写复杂度）；
- 负索引按轴大小归一化后必须在 `[0, dim)`；
- 任一索引越界 -> `E_INDEX_OOB`（或现有 E_SHAPE/E_ATTR 类别的明确子码）；
- 重复索引在 `reduction=none` 下 -> 明确拒绝（`E_SCATTER_DUPLICATE_INDEX`）或按实现定义但必须文档化；推荐拒绝。
- 输出 buffer 与 data 逻辑等价：先拷贝 data，再应用更新。

暂不支持（明确拒绝）：
- `ScatterElements`（axis 语义不同，后续单独做）；
- `reduction` 为 `add/mul/min/max`；
- 动态 indices（非 const）；
- `indices` 非 int64（ScatterND）；
- `K < rank(data)` 的切片写（MVP 不做）；
- 非静态 shape / 动态 rank；
- 任何需要设备新 scatter kernel/ABI 的路径。

### 7.2 实现落点（后续实现任务建议，不在本次）

1. **Importer**：新增 `_op_ScatterND`（先不做 ScatterElements）。
   - 校验 inputs=3、attrs 仅 `reduction`、dtype/shape 规则。
   - 若 indices 非常量或 reduction!=none 或 K!=rank(data) 或重复索引，抛清晰 `XmnpuError`（不要走通用 unsupported）。
2. **IR**：可先不新增专用 op kind；若分解在 importer 完成，产出已有 op 序列。但“逐点写”用通用 op 很难表达且会膨胀；更稳妥是新增内部 IR op（如 `ScatterNDConst`）仅供 lowering/interpret，且 lowering 阶段仍可 fail-closed。
3. **Lowering/interpret**：host interpret 先支持（参考 numpy/indexing）；plan lowering 仅接受已验证的常量索引展开模式。
4. **Guard/preflight**：若未来出现 runtime scatter node，必须默认拒绝未知 scatter kernel/desc；常量分解后不应出现 scatter runtime 节点。
5. **测试**：先 host 单测（shape 推导、负索引、越界、重复、reduction 拒绝、dtype、K!=rank 拒绝、interpret 数值）。

### 7.3 验收标准（建议）

- `tools/mlvenv/bin/python -m pytest -q tools/test_xmnpu_ir.py` 不退化。
- 新增 `tools/test_xmnpu_onnx_scatter.py`（后续任务）：覆盖 ScatterND MVP 正例/负例；全部 host pass。
- 负例诊断码稳定：动态 indices/reduction!=none/K!=rank/越界/重复索引分别可区分。
- 不修改 guard/ISA/kernel；不生成任何 scatter 设备 ELF/plan。

## 8. 诊断建议（后续实现时）

| 场景 | 建议诊断 | 说明 |
|---|---|---|
| `ScatterElements` / 非 MVP ScatterND | `E_UNSUPPORTED_OP`（保留）或 `E_SCATTER_UNSUPPORTED` | 明确给出子集边界：仅支持常量 indices + reduction=none + K==rank(data) 的 ScatterND |
| indices 非 const | `E_SCATTER_DYNAMIC_INDEX` | 动态 indices 需运行时 kernel，P1 未支持 |
| reduction 非 none | `E_SCATTER_REDUCTION_UNSUPPORTED` | xnnl/设备侧无 reduction 证据 |
| indices dtype 非 int64 (ScatterND) | `E_DTYPE` | ONNX 规范约束 |
| 负索引归一化后越界/越界 | `E_INDEX_OOB` | 指明 axis/索引值/维度 |
| 重复索引且 reduction=none | `E_SCATTER_DUPLICATE_INDEX` | 避免未定义行为 |
| K!=rank(data) | `E_SCATTER_UNSUPPORTED` | MVP 不做切片写 |
| shape 不满足 updates 规则 | `E_SHAPE_INFER` | 指明期望/实际 |

## 9. 风险与边界

- **语义风险**：Scatter 的重复索引在 `reduction=none` 下是高风险点；必须拒绝或明确定义顺序，不能静默。
- **安全风险**：动态 indices 若下放到设备且无边界检查，可能 OOB 读写/挂死；与 AGENTS.md “不执行未验证 ISA/非法描述符/无界循环”冲突。
- **ABI/ISA 风险**：`notes/xmnpu-isa-gaps.md:35` 明确 scatternd ABI 待抓；P1 不生成新 scatter 编码。
- **性能风险**：常量展开会放大节点数；需设置上限（如最大索引条数/最大更新元素数）并报 `E_LIMIT`。
- **内存/别名风险**：scatter 是 in-place 语义（逻辑上 out=data copy 后写）；若 lowering 复用 buffer，必须满足图编译器 alias/hazard 规则，避免与 data 生产者/消费者冲突。
- **覆盖风险**：模型库当前 0 个 Scatter ONNX；实现前应确认真实需求模型，避免无收益扩展。

## 10. 建议的后续任务拆分（不在本轮执行）

1. `p1-scatternd-const-mvp`：Importer+IR+interpret 主机支持 ScatterND 常量索引 MVP（无设备）。
2. `p1-scatternd-lowering`：将 MVP 分解到现有 plan 节点（copy2d/gather/tile）并做 host compile/interpret 对拍。
3. `p1-scatter-elements`：在 ScatterND MVP 稳定后再评估 ScatterElements。
4. `p2-scatter-runtime`：仅在出现真实动态 indices 模型需求时，先做 ABI 抓包/设备探针设计（需用户授权的真机窗口）。

## 11. 本次交付

- 新增本笔记：`notes/xmnpu-p1-scatter-survey.md`
- 未改生产代码；未触设备；未 push。
