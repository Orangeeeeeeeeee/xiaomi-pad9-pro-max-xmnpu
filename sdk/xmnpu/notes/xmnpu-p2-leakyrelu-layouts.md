# Round 47 P2 LeakyRelu 布局通用化（TileBackend / legacy）

> 日期：2026-12-25 09:10（Asia/Shanghai）· 实现：lead · 复核：free-beam（只读）
> 范围：**仅主机/离线**；未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver；默认
> `tile_backend=None` 路径不变。未使用 iceman。

## 1. 结论

`TileBackend` 的 `lower_leakyrelu` 生成 hook（Round 45 接入）本身与 rank 无关，但
`tools/xmnpu_lowering.py::_lower_leakyrelu` 在 Round 45 仍只解析 rank-4 NCHW，导致
NHWC / rank-3 NLC / rank-2 NC 在进入 hook 前被拒绝。Round 47 让 LeakyRelu 复用
HardSwish/HardSigmoid 已建立的 `_f32_activation_layout` + `_ready_after_f32_activation` 布局/元数据路径，
对 **rank-4 NCHW、rank-4 NHWC、rank-3 NLC、rank-2 NC** 均支持 legacy 与 TileIR 两个路径。

- lowering：**275/275 passed, 0 failed**（Round 46 的 273 + 新增 2 checks）
- tilegen：**190 checks PASS**（未改 `lower_leakyrelu` 实现，仅回归确认）
- 全量主机回归：`OVERALL_RC=0`（见 §5）
- free-beam 只读复核：**PASS（无阻断 bug）**（见 §6）
- 仅主机/离线：**未真机验证**；无新 ELF/plan。

## 2. 背景与动机

- Round 45 为 LeakyRelu 接入 `_tile_nodes("leakyrelu", ...)`；legacy 路径保留
  `tile_max_f16 + tile_min_f16 + tile_mul_f16 + tile_add_f16`，但 rank 只支持 4 且按 NCHW 解释。
- Round 46 用 `_f32_activation_layout` 支持 Hardsigmoid 的 rank-4 NHWC/rank-3/rank-2，并将
  ready 元数据统一到 `_ready_after_f32_activation`；其复核指出 LeakyRelu 仍缺这些布局。
- HardSwish 的 Round 45 实现已覆盖布局；LeakyRelu 的生成 hook 与布局无关，Block 改动只在
  lowering 入口的布局解析与 ready 写回。本轮不改 `tools/xmnpu_tilegen.py`。

## 3. 实现

文件：`tools/xmnpu_lowering.py`

- `_lower_leakyrelu` 改为：

  ```python
  out, out_shape, r, N, H, W, C, Cp, _rows, n_el, rank, L, nhwc = \
      self._f32_activation_layout(node, "LeakyRelu")
  ```

  从而接受 rank-4 NCHW/NHWC（NHWC ready 的 `[N,H,W,C]` 逻辑布局）、rank-3 NLC、rank-2 NC；
  空张量、不支持 rank、非零 padding 约束不一致等由该 helper 结构化拒绝（`E_LOWERING` /
  `E_SHAPE_INFER` 等，沿用既有 helper 语义）。
- 两条输出路径的成功分支统一调用
  `_ready_after_f32_activation(out, out_shape, N, H, W, C, Cp, rank, L, nhwc, out_buf)`：
  rank-4 写 `rank/N/H/W/C/Cp/logical_shape`，NHWC 追加 `nhwc=True`；rank-3 追加 `L`；rank-2
  只带 N/C 元数据。原有 rank-4 NCHW ready 字段/取值不变。
- TileBackend 路径仍是 `_tile_nodes("leakyrelu", r["buf"], out_buf, int(n_el), alpha, "f16")`：
  backend 存在且成功时发出单 `tile_pointwise` 节点；backend 缺失、返回空或抛异常时回退 legacy
  四算子并计入 `tileir_fallback` 与 `tile_ops += 4`。
- `LOWERING_OPS["LeakyRelu"]` strategy 文案更新为
  `"tile_max_f16 + tile_mul/tile_add (alpha); rank4 NCHW/NHWC, rank3 NLC, rank2 NC; optional TileIR hook"`。
- 未改：TileBackend `lower_leakyrelu`、alpha 处理、`tile_pointwise` 节点格式、导入器、
  guard/preflight、内核表。

## 4. 语义与差异

- **数值**：生成 hook 对 f16 输入做与 legacy 相同的 `max(x,0) + min(x,0)*alpha` f16 运算
  （alpha 按 f16 舍入）。free-beam 独立验证 direct generated 对全部 65536 个 f16 位型在
  alpha=0.2/0.0/-0.3/1000.0 时均为 **bitwise equal**；lowering 上 legacy 与 TileIR 的
  唯一差异是输入 `+0.0` 时 legacy `-0.0` 与 TileIR `+0.0` 的零符号（TileIR min/max 对零的
  符号语义不同），数值比较一致。
- **NaN/Inf**：NaN 传播为 NaN、Inf 按 alpha 符号传播；与 legacy 一致。alpha 非有限在 ONNX
  importer 的 `_op_LeakyRelu` 已以 `E_ATTR_VALUE` 拒绝，不会进入 lowering。
- **布局**：通道 padding 路径（如 C=5→Cp=16）在 NHWC、rank-3、rank-2 下由 helper 保证
  shape/Cp 一致，legacy 四算子与生成节点都按物理元素数 `n_el = rows*Cp` 计算，padding channel
  沿用输入的 0 值。
- **不支持**：f32 输出/非 f32 精度路径仍固定为 f16（当前 precision 固定 f16）；其他 rank、
  空张量仍结构化拒绝。仅主机离线验证，未做真机/ADB/NPU 验证，未生成新 ELF/plan。

## 5. 测试与全量回归

`tools/test_xmnpu_lowering.py` 新增 2 checks（Round 46 273 → **275**）：

- `leakyrelu_tileir_layouts_parity`：NHWC 链（Transpose→LeakyRelu→Transpose）、rank-3 NLC、
  rank-2 NC 同时以 legacy 与 `tile_backend="tileir"` 运行；所有输出数值相等，位型差异仅允许
  `(x|y)==0x8000`（±0 符号），并断言 `tileir_ops=3`、`tileir_nodes=3`、`tileir_fallback=0`。
- `leakyrelu_tileir_layouts_accuracy`：三种布局分别对比 NumPy f16 参考 `max(x,0)+min(x,0)*alpha`，
  误差 ≤1e-3。
- 既有 `leakyrelu_tileir_parity`（rank-4 NCHW）与 `leakyrelu_tileir_stats` 未改，继续通过。
- 既有 rank-4 NCHW legacy（含在 elementwise chain 中）继续通过。

主仓命令与结果：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py   # SUMMARY 275 passed, 0 failed
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_tilegen.py   # TOTAL 190 checks: PASS
```

全量主机回归（后台任务 `bash-a2535654898e4e8f`，日志 `/tmp/round47_regress.log`，`OVERALL_RC=0`）：
IR 35/35（5.86s）、lowering 275/275（5s）、passes 29/29（24.85s）、compile 32/32（6s）、
guard 209/209（7.954s）、preflight 65/65（3.041s）、robustness 40/40（`--no-write`，26s）、
QA 26/26（37.8s）。未改变既有真机冻结回归件。

## 6. free-beam 独立复核

- 报告：`/tmp/free_eval/beam_r47/review.md`；只读复核 **PASS（无阻断 bug）**，未改主仓、未触设备。
- lowering 275/275、tilegen 190/190；independent probe：NCHW/NHWC/rank3/rank2 全部通过
  legacy/tileir parity；全 65536 f16 位型 direct generated bitwise equal；alpha=0.0/-0.3/1000.0
  bitwise equal；fallback（backend=None/返回 None/抛异常）均完整 legacy 且 `legacy_tile_ops=4`；
  空张量 6 种空 shape 均结构化报错 `E_LOWERING`；alpha=inf 在 importer 阶段 `E_ATTR_VALUE` 拒绝。
- 非阻断建议/说明：legacy 与 TileIR 的 ±0 符号差异需文档写清（已写入 §4）；alpha 按 f16 舍入；
  f32 输出未支持；stats 按 backend 调用计数（单节点假设）；仅主机离线，未真机。
- 未使用 iceman。

## 7. 限制

- 仅主机/离线，未触设备/ADB、未真机验证，无新 ELF/plan。
- 仅 P1 lowering f16 逻辑路径；f32 输出未接入。
- legacy 与 TileIR 对 `+0.0` 输入的零符号可能不同；不可声称两者全位型逐位一致。
- 未做全部 shape/alpha 穷举（free-beam 做了全部 f16 位型 direct generated；lowering 为随机/特殊值）。
- Round 45 复核的其它限制仍存在（stats 计数按 backend 调用、空张量在布局校验报 E_LOWERING）。

## 8. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_tilegen.py
for c in "tools/test_xmnpu_ir.py" "tools/test_xmnpu_lowering.py" "tools/test_xmnpu_passes.py" \
         "tools/test_xmnpu_compile.py" "tools/test_xmnpu_guard.py" "tools/test_xmnpu_preflight.py" \
         "tools/test_xmnpu_robustness.py --no-write" "artifacts/xmnpu/qa/run_local_tests.py"; do
  tools/mlvenv/bin/python $c || exit 1
done
```

## 9. 文档与 SDK 同步

- 主笔记：本文件；同步记录：`notes/xmnpu-p2-sdk-sync-20261225-leakyrelu-layouts.md`（下一步写入）。
- 更新：`notes/xmnpu-toolchain-status.md` §101、`notes/xmnpu-v1-acceptance.md`、`README.md`。
- SDK 终版：**247 tools / 296 notes.md**（`notes/` 299 文件）、`sdk/xmnpu` **1,420 文件 /
  296985710 B**。同步 2 个工具与 4 篇 notes（修改 lowering、test；新增主笔记与同步记录；更新
  toolchain、acceptance）；root/SDK 共享文件 SHA-256 一致。详见同步记录。

## 10. 变更文件

- `tools/xmnpu_lowering.py`：`_lower_leakyrelu` 布局/ready 通用化 + strategy 文案
- `tools/test_xmnpu_lowering.py`：+2 checks（布局 parity + accuracy）
- `notes/xmnpu-p2-leakyrelu-layouts.md`（本文件，新增）
- `notes/xmnpu-toolchain-status.md`（§101）
- `notes/xmnpu-v1-acceptance.md`（顶部时间/引用/Round 47 条目）
- `README.md`（line 25 Round 47 条目、line 40 SDK 状态）
- `notes/xmnpu-p2-sdk-sync-20261225-leakyrelu-layouts.md`（新增同步记录）
- SDK 镜像：`sdk/xmnpu/tools/` 2 个文件、`sdk/xmnpu/notes/` 4 篇、`sdk/xmnpu/README.md`、
  `sdk/xmnpu/CHANGELOG.md`、`sdk/README.md`
