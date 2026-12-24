# P1 逐点扩展：Max / Min / Neg / Abs 主机 lowering

日期：2026-12-24；负责：kc-lower；Timeline：tree=tree-0660ddd2eb4d0074，
tasks=elem27-impl（Team task-31）；范围：`tools/xmnpu_lowering.py`、
`tools/test_xmnpu_lowering.py`、本 note。仅主机 lowering 与 host interpret，
**未触设备/adb，未改 guard/preflight/IR/importer/artifacts/SDK，未新增 ELF，未 commit**。

## 1. 修改内容与设计

- `tools/xmnpu_lowering.py`
  - `ELEMENTWISE` 原 `Add/Sub/Mul` 增加 `"Max": "max", "Min": "min"`，直接复用现有
    `_lower_elementwise`：rank-4 NCHW / rank-3 NLC / rank-2 NC 输出，常量操作数经
    `_full_from_const_array` 物化完整 hex/zero 缓冲，非常量操作数必须与输出同形
    （`_operand_ready_same` 等价检查），否则 `E_LOWERING`。运算优先走 tilegen
    `_tile_nodes("binary", "max"/"min", ...)`（`tile_pointwise`），无 tilegen 时回退
    legacy `tile_max_f16` / `tile_min_f16`（与 `Add/Sub/Mul` 同路径）。
  - 新增 `_lower_neg_abs`（dispatch 在 `ELEMENTWISE` 后）：
    - `Neg` = `tile_mul_f16(x, -1)`（f16 `-1` 常量经 `_materialize_scalar` 缓存/物化）。
    - `Abs` = `tile_mul_f16(x, -1)` → `tile_max_f16(x, -x)` → `tile_add_f16(maxed, +0)`；
      中间结果用 `_scratch` 缓冲，最终输出仍为 `_out_buf`，`ready` 元数据与
      `_lower_elementwise`/`_lower_relu` 一致（`buf/rank/N/H/W/C/Cp/logical_shape`，
      rank-3 额外 `L`）。tilegen 与 legacy `tile_*_f16` 两条路径都支持。
      `+0` 步骤用于把 `Abs(-0)` 规范化为 `+0`（host 下 `np.maximum(-0, +0)` 保留 `-0`，
      而 ONNX `Abs` 语义期望 `+0`）。
  - `LOWERING_OPS` 新增 `Max/Min/Neg/Abs` 条目（category=elementwise）并更新
    P1 unsupported hint 文案；`max/min/neg/abs` 的 `lowering_supported_ops()` 与
    probe 自动同步。
  - `pack_input` / `unpack_output` 补充 rank-3 NLC：逻辑 `[N,L,C]` 物理 `[N,L,Cp]`
    `Cp=_align(C)`，padding 通道置零，与 `_io_entry` 的 rank-3 契约一致（host 测试
    rank-3 逐点/逐位路径使用）。
- `tools/test_xmnpu_lowering.py`
  - 新增 13 条断言（section `2b`），覆盖：
    `LOWERING_OPS`/`ELEMENTWISE` 表成员；Max/Min rank-4 两输入与常量广播（含负值、
    f16 舍入后精确 0.0 误差与 legacy path 计数）；Neg/Abs rank-4 精度、路径计数、
    `-0/+0` 符号；rank-3 `pack_input/unpack_output` 逐位往返 + padding 为 0；
    rank-3 NLC 与 rank-2 NC 的 Max/Min/Abs 结果与物理布局；非常量广播形状不匹配的
    受控 `E_LOWERING` 诊断。
- 未修改：`tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`（Max/Min/Neg/Abs
  已由 importer/IR registry 支持，本次只消费）。

## 2. 语义、数值与边界（host interpret）

- 计算 dtype 为 f16；host 比较以输入先转 f16 再转 f32 为参考。新增测试中 Max/Min、
  Neg、Abs 的 max_abs 均为 `0.0`（对 f16 舍入后的操作数逐位一致）。
- 探针（`m=NaN, +inf, -inf, -0, +0`，对照常量 1.0，host `GC.interpret`）：
  - `Max(NaN,1)=NaN`，`Min(NaN,1)=NaN`（沿用 `np.maximum`/`np.minimum` 的 NaN 传播）；
  - `Neg(+0)=-0`，`Neg(-0)=+0`，`Neg(-inf)=+inf`；
  - `Abs(-0)=+0`（+0 归一化步骤生效），`Abs(+0)=+0`，`Abs(-inf)=+inf`；
  - `Min(-0,1)=-0`（`Min` 两操作数相等符号时保留第一操作数；不影响数值比较）。
- 非常量广播仍不支持（与非常量 `Add/Sub/Mul` 相同的既有 `E_LOWERING` 边界）；
  非常量必须与输出同形同物理布局。
- Max/Min 按 ONNX 两输入语义实现；importer 的 `_binary_ctx` 只接受 2 输入，3+ 变参
  `Max/Min` 仍不在本次范围（若 import 不通过会给出 importer 诊断）。
- `Abs` 额外发射一个 `tile_add_f16`（共 3 个 tile 节点）；`-1` f16 常量按
  `n_el` 物化并缓存（2 字节/有效+padding 元素），大张量会增加 plan hex 负载。
- 真实 NPU 内核/指令级 NaN、signed-zero、舍入行为**未真机验证**；本次只有
  host interpret 证据，tilegen 路径仅代码级复用现有 `lower_binary`。

## 3. 测试命令与结果

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py` | `SUMMARY 135 passed, 0 failed`（基线 122 + 新增 13）；EXIT=0 |
| `tools/mlvenv/bin/python tools/test_xmnpu_ir.py` | `34/34 passed in 5.68s, 0 failed`；EXIT=0 |

- 定向测试全部为 host ONNX→IR v2→P1 lowering→GC.compile/interpret→unpack；
  `max_abs=0.0`；`pack_unpack_rank3_bits` 断言物理字节 `1*4*16*2`、值逐位相等、
  padding 全 0。
- 工作树（提交前）：仅 `M tools/xmnpu_lowering.py`、`M tools/test_xmnpu_lowering.py`，
  外加未跟踪的 `notes/xmnpu-p1-elementwise-ext.md`（提交由 lead/后续流程统一处理）。

## 4. 遗留与限制

- 未触设备，因此真机 tile_max/min/mul/add 的 NaN/±0 行为待真机（持锁）验证。
- 非常量逐点广播（例如 `[1,3,4,4]` 与运行时 `[1,3,1,1]`）仍为既有限制，
  需后续广播/多块 tile lowering；本次保持清晰 `E_LOWERING`。
- 3+ 输入变参 `Max`/`Min` 未在 importer 层支持；如需支持需改 importer
  （超出本次写范围）。
- **独立复核补充（`notes/xmnpu-p1-elementwise-review.md` F1/F2）**：Max/Min 的
  ±0 tie-break 在 legacy 与 TileIR 路径不完全逐位一致（legacy `np.maximum` 保留
  第一操作数，TileIR `lower_binary` 保留第二操作数；数值相等但符号位可差）；
  在未统一契约前，不得宣称两条路径在所有 ±0 输入上逐位一致。`Neg` 的 rank3/4
  物理 padding 通道为 `-0`（f16 `0x8000`），`unpack_output` 丢弃 padding 后逻辑
  输出正确；若下游直接消费物理 padded buffer，需约定/规范化该 padding。
  两条均经 host 复核，未触设备；TileIR/NaN/±0/Inf 与 padding 的 NPU 行为待真机。

## 5. lead 收尾（2026-12-24 18:59）

- 独立复核：`notes/xmnpu-p1-elementwise-review.md` 167 行 / 11,322 B / sha256
  `894266bbee9613293b65507826f550ba09e2df29124389a04cfde0ba77113c64`；
  结论 PASS（主机 lowering，无阻断），记录 1 个既有 TileIR/legacy ±0 tie-break
  差异（F1，MEDIUM 仅说明，不阻断本轮）与 2 个 LOW（Neg padding 为 `-0`；TileIR/NaN/Inf/
  padding 测试覆盖不足），I1 为 importer 3+ 输入既有限制。均未在本轮修改，作为已知边界保留。
- 最终改动：`tools/xmnpu_lowering.py` sha256
  `44a5e485a8ea2de91ace663f9964e6d55e97018c7fb583c74747d6204a9cee30`
  （4,176 行，+68/-2）；`tools/test_xmnpu_lowering.py` sha256
  `82c98be230fd1fc87c06a6b22dfd2b28e3178d51f3d2f30fc811a789e835aab0`
  （1,277 行，+115）。主机回归：lowering **135/135**、IR 34/34（5.64 s）、
  compile 30/30、guard 209/209、preflight 65/65（3.033 s）、robustness 40/40、
  QA 26/26（34.8 s）；全部 rc=0。仅主机/离线，未触设备/ADB、未改 guard/preflight、
  无新 ELF/plan。真实 NPU 上 tile_max/min/mul/add 与 Abs 三步链未验。
