# P1 Cast 浮点 f16↔f32 主机 lowering（Round 32，仅主机）

- 时间：2026-12-25 03:00–03:15（Asia/Shanghai）
- 基线：`3c9a9f1`（Round 31，工作树干净）；本任务只改 P1 lowering 与测试，无 ELF/plan 产物变化。
- 性质：**仅主机/离线**；未触设备、ADB、guard/preflight 规则或 waiver；未新增依赖，不涉及 int8 lowering 路径。

## 1. 结论

P1 lowering 现在支持 ONNX `Cast`（以及由前端分解为 `Cast` 的 `CastLike`）的 **f16 ↔ f32** 浮点别名：
P1 内部计算恒为 f16，且 `io_layout` 浮点边界本来就用 f16 物理缓冲，因此这两类 Cast 不产生任何节点，
只保持/复制输入的就绪缓冲与视图元数据。其余 Cast（f64、float8、int8/16/32/64、bool 等）仍以结构化
`E_LOWERING` 拒绝，并带有 hint；不在本轮扩大类型覆盖面。该改动只影响主机 lowering，主机测试全绿，未做真机验证。

## 2. 语义与边界

- **允许**：源 dtype 与目标 dtype 均属于 `{f16, f32}`，节点无 `saturate` 属性，且输入/输出 shape 相同。
  - 输入是符号视图且非常量时：输出复制该视图（保持 NHWC/reshape 等视图关系），不发节点。
  - 输入是就绪缓冲（含 NHWC 视图的 `ready`）时：输出复制 ready 元数据并更新 `logical_shape`；**保留 `nhwc` 等字段**，
    因此 `Transpose_NHWC → Cast → Transpose_NCHW` 仍为两个 no-op 视图。
  - 输入非常量且不在视图表中时通过 `_ensure_ready`；动态值不写副本。
- **拒绝**（`E_LOWERING`，`op=Cast`）：
  - 源或目标为 f64 / bf16 / float8 / 整数 / bool；
  - 存在 `saturate` 属性（该属性仅对 float8 目标有意义）；
  - 输入输出 shape 不一致；
  - 非 float Cast 不会尝试隐式转换或静默降级。
- 与 `verify_shapes`/常量折叠的关系：`verify_shapes` 已对 Cast 做 shape 推断与目标 dtype 校验；常量 Cast 在
  importer 中正常折叠；N-ary 等其它 pass 规则不受影响。本轮未改 `xmnpu_passes.py`。
- **已知限制**：常量经视图别名（如 Reshape/Transpose 产生的非常量视图）在 `fold_constants=False` 时
  可能无法被 `_ensure_ready` 物化；标准 importer 的 `fold_constants=True` 路径与现有模型路径不受影响。
  其它 dtype、真机、量化 Cast、CastLike 的其它属性未扩展。

## 3. 实现

修改 `tools/xmnpu_lowering.py`：

1. 从 `xmnpu_ir` 导入 `canonical_dtype`（line 84）。
2. `LOWERING_OPS["Cast"]`（line 134）：`category="type"`，strategy 说明 f16↔f32 alias 与其余类型拒绝。
3. 在 `LoweringContext.lower()` 的 Identity/Dropout 分支后加入 Cast 分支（line 3798）：读取
   `node.attrs["to"]` 与输入的 `dtype`，完成 dtype/shape/saturate 检查；允许路径复制 `views` 或 `ready`
   （保留 `nhwc`）并跳过发节点。
4. 模块 docstring 增补 Cast 说明；不支持算子的 hint 文本将 `Cast(f16↔f32)` 列入支持列表。
5. 未改变 TMA/guard/preflight/runner/生成器；未新增 ELF 或 plan。

测试新增：

- `tools/test_xmnpu_lowering.py`（SUMMARY 前）：
  - `cast_f16_f32_alias_accuracy`：`Cast(f32→f16) → Mul(0.5) → Cast(f16→f32)`，期望 f16 乘积逐位为 0；
  - `cast_nhwc_view_alias_accuracy`：`Transpose[0,2,3,1] → Cast(f16) → Transpose[0,3,1,2]`，
    验证 Cast 不丢 NHWC 视图（否则第二个 Transpose 会落入不支持分支）；
  - `cast_f64_unsupported`：Cast 到 f64 抛 `E_LOWERING` 且诊断 `op=Cast`。
- `tools/test_xmnpu_compile.py`：通过公开 `compile_model(..., lowering="p1", run_reference=True)`
  编译 `Cast f32→f16 → Relu → Cast f16→f32`，验证 API 状态 ok 与 reference 输出存在。

## 4. 验证

本机回归（`/tmp/round32_regress.log`，2026-12-25 03:07–03:09）：

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_ir.py` | 35/35 passed in 5.87 s |
| `tools/test_xmnpu_lowering.py` | **151 passed, 0 failed**（原 148 + 3 Cast） |
| `tools/test_xmnpu_passes.py` | 29/29 passed in 25.29 s |
| `tools/test_xmnpu_compile.py` | **32 passed, 0 failed**（原 30 + 2 Cast） |
| `tools/test_xmnpu_guard.py` | 209/209 PASS（7.863 s） |
| `tools/test_xmnpu_preflight.py` | 65/65 PASS（3.142 s） |
| `tools/test_xmnpu_robustness.py --no-write` | 40/40 PASS |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS（36.2 s） |

本机直接调用编译 API 的 Cast 冒烟也返回 `status=ok`；所有命令在 normal main 工作树运行，未使用设备锁。
未运行 `models/reports/p4_robustness.json` 写入（`--no-write`）。`free-beam` 只读复核（task `p1-cast-review`）
已完成：在其独立运行中 lowering **151/151**、compile **32/32**、全量 QA 26/26；确认 dtype 拒绝、
`saturate`/shape 错误、view/ready 两路 nhwc 保留与 const 物化均符合预期，**无阻断性 bug**。
Low 级缺测建议（ready 分支 nhwc 自动用例、非法 saturate/shape 直接 IR 单测、f32/f16 const 用例、
pixel_shuffle/chain/flatten view、Cast stats/notes）本轮未补，留作后续加固；结论见
`/tmp/free_eval/beam_r32/review.md`（临时，不纳入仓库）。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_compile.py
# 完整回归脚本（与 /tmp/round32_regress.log 对应）
tools/mlvenv/bin/python tools/test_xmnpu_ir.py
tools/mlvenv/bin/python tools/test_xmnpu_passes.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_robustness.py --no-write
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

## 6. 后续

- 真机（可选）：本改动无新 ELF/plan，只改变主机 lowering 的 Cast 支持；若要做真机验证，可在后续单独的冻结 case 中进行，
  不能把本轮主机结论写成真机已通过。
- 进一步类型覆盖（i8/u8、per-axis、量化 Cast、CastLike 属性、f64 边界）仍属于 P1 量化/类型通用化的后续工作。
- free-beam 提出的 Low 级测试加固（const 输入、ready 分支 nhwc、非法属性直接 IR、更多 view kind、
  Cast stats/notes）留作后续；本轮实现无需修改。
