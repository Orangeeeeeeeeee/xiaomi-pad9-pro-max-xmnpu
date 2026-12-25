# P2 TileBackend 生成内核：HardSwish / LeakyRelu 点式激活 hook（Round 45）

> 日期：2026-12-25 08:20（Asia/Shanghai）· 实现：lead · 复核：free-beam（只读）
> 范围：**仅主机/离线**；不触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver；
> 默认 legacy lowering 路径保持不变，TileIR 仍需显式 `tile_backend="tileir"`（或 `"auto"`）选择。

## 1. 结论

在 P2 生成式内核沙盒（`TileBackend`）中新增两个点式激活的生成 hook：

- `lower_hardswish(x, out, n, dtype="f16", compute=None)`：单节点 `tile_pointwise`，
  f32 计算 `y = x * clip(x/6 + 0.5, 0, 1)`，f16 输入/输出；与 legacy HardSwish **位级一致**
  （含通道 padding 与 ±0）。
- `lower_leakyrelu(x, out, n, alpha=0.01, dtype="f16", compute=None)`：单节点 `tile_pointwise`，
  f16 计算 `y = max(x,0) + min(x,0)*alpha`；与 legacy LeakyRelu **数值一致**，
  负零输入时结果可能为 +0.0 而非 -0.0（TileIR min/max 语义，见 §3.3）。
- `tools/xmnpu_lowering.py` 的 `_lower_hardswish` / `_lower_leakyrelu` 在 legacy 路径前
  opt-in 调用上述 hook；成功则输出 `tile_pointwise` 单节点并维护 ready 元数据/统计，
  失败/返回 None 则保持 legacy 路径不变。
- 测试：`tools/test_xmnpu_lowering.py` 267→**269/269**（新增 2 个 check）；
  `tools/test_xmnpu_tilegen.py` **190 checks PASS**；主机全量回归全绿。

## 2. 背景与选型

- goal_round 43/300 继续 xmnpu v1.0 遗留项；P2 生成式内核缺口优先级高。
- 现有 `TileBackend` 已支持 `add/sub/mul/max/min` 二元点式、`relu`、`clip`、`exp` 的生成，
  但 HardSwish/LeakyRelu 在 P1 lowering 仍走多条手写 legacy tile 节点（HardSwish 还需
  全长 f32 常量缓冲 + f16↔f32 转换）。
- 本轮选择将两者作为**单节点点式 TileIR**生成的内核 hook，仍保持 opt-in；不改变默认
  legacy 路径与性能结论，也不改 `xmnpu_ops` 内核字典或设备 ELF。
- 未选择 HardSigmoid：其 P1 lowering 的 alpha/beta 对 padding channels 做了逐通道零填充
  掩码，单节点表达式会让 padded channels 产生非零输出，需要额外 mask 数据输入或后处理，
  风险更高，留待后续。

## 3. 实现

### 3.1 `tools/xmnpu_tilegen.py`

- 新增 `TileBackend.lower_hardswish`（line 813）：
  `expr = mul(load(a), min(max(add(mul(load(a), c(1/6)), c(0.5)), c(0)), c(1)))`，
  `dtype="f16"`、`compute="f32"`（默认）；节点名 `p2_hardswish_f16`。
- 新增 `TileBackend.lower_leakyrelu`（line 830）：
  `expr = add(max(load(a), c(0)), mul(min(load(a), c(0)), c(alpha)))`，
  `dtype="f16"`、`compute=dtype`（默认 `"f16"`）；节点名 `p2_leakyrelu_f16`。
- 两个方法都校验 `n >= 1` 与 `dtype in ("f16","f32")`，否则返回 `None` 交给 legacy；
  不新增 TileIR 表达式算子（只用既有 `max/min/add/mul/c`）。
- 类 docstring 已补充能力与语义说明（LeakyRelu 明确“数值相等、负零符号依 TileIR 语义”）。

### 3.2 `tools/xmnpu_lowering.py`

- `_lower_leakyrelu`（line 1830 附近）：取得 `out_buf` 后调用
  `self._tile_nodes("leakyrelu", r["buf"], out_buf, int(n_el), alpha, "f16")`（line 1842）；
  返回节点列表则 `_emit_tile_nodes`，写 ready（rank4 N/H/W/C/Cp/logical_shape，与 legacy 分支
  相同），直接返回；否则继续 legacy 4 个 f16 节点。`alpha` 仍取 attrs 默认 0.01。
- `_lower_hardswish`（line 1991）：在显式 f32 常量/缓冲构造之前调用
  `self._tile_nodes("hardswish", r["buf"], out_buf, int(n_el), "f16")`；成功则
  `_emit_tile_nodes` + `_ready_after_f32_activation(...)`（保留 NHWC/NLC/NC 布局元数据）
  后返回；否则走既有 f32 链（`x32*clip(x32/6+0.5,0,1)` → 单次 `dense_f32_f16`）。
- `tile_backend=None`/未启用时 `_tile_nodes` 不产生节点，行为与之前完全一致；
  未知/不支持时仍计 `tileir_fallback` 回退 legacy；无新图 pass、无新 buffer 类型。

### 3.3 语义边界

- HardSwish：表达式与 legacy f32 链完全同序（`x/6` 用乘 `1/6` 而非除；clamp 0/1；
  最后乘 x），f32 计算后仅一次 f16 输出转换，因此在主机解释器中与 legacy 位级一致
  （含 ±0、padded channels；额外探针覆盖 NaN/Inf/±65504、alpha 链）。
- LeakyRelu：legacy 使用 `tile_max_f16/tile_min_f16`，TileIR 表达式使用 `max/min`；
  两者对负零的符号处理不同：例如 `LeakyRelu(-0.0)` legacy 结果位型为 `0x8000`（-0.0），
  TileIR 为 `0x0000`（+0.0）。所有测试值的数值相等；差异仅为 ±0 符号位。
  该差异随 `tile_backend="tileir"` 选择出现；默认 legacy 不变。

## 4. 测试

- 修改 `tools/test_xmnpu_lowering.py`：新增 2 个 check（line 2234 附近）：
  - `hard_activations_tileir_parity`：HardSwish→LeakyRelu（C=5，padded Cp=16；含 ±0/±6 与
    随机值）比较 legacy vs `tile_backend="tileir"`；HardSwish 位级一致，LeakyRelu 数值相等
    且位型差异仅为 `0x0000/0x8000` 零符号。
  - `hard_activations_tileir_stats`：`tileir_ops==2`、`tileir_nodes==2`、`tileir_fallback==0`。
- 结果：`tools/test_xmnpu_lowering.py` → **269 passed, 0 failed**；
  `tools/test_xmnpu_tilegen.py` → **TOTAL 190 checks: PASS**；`py_compile` 通过。
- 临时边界探针（不入库）：α∈{0.01,0.2,1.0,2.0}、输入含 ±0/±Inf/NaN/±65504/小值，
  HardSwish 位级一致；LeakyRelu 数值相等，仅负零符号差异；C=5 padding 场景相同。

## 5. 全量主机回归

日志 `/tmp/round43_regress.log`，结束 `OVERALL_RC=0`：

| 步骤 | 结果 | 用时 |
|---|---|---|
| `tools/test_xmnpu_ir.py` | 35/35 | 7 s |
| `tools/test_xmnpu_lowering.py` | 269/269 | 6 s |
| `tools/test_xmnpu_passes.py` | 29/29 | 28 s |
| `tools/test_xmnpu_compile.py` | 32/32 | 5 s |
| `tools/test_xmnpu_guard.py` | ran=209 failures=0 errors=0 skipped=0 | 8 s |
| `tools/test_xmnpu_preflight.py` | 65/65 | 4 s |
| `tools/test_xmnpu_robustness.py --no-write` | 40/40 | 25 s |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 | 37 s |

`models/reports/p4_robustness.json` 未被写脏（`--no-write`）；未运行设备/ADB 测试。

## 6. 只读复核

free-beam 只读复核（未修改仓库、未触设备/ADB/NPU；报告 `/tmp/free_eval/beam_r43/review.md`，106 行）**PASS（无阻断 bug）**：

- HardSwish：65536/65536 f16 位型全部一致；lowering parity `hw_mismatch=0`。
- LeakyRelu：与 legacy 数值相等；除输入 `+0.0` 导致的 `±0` 符号差异外，其余 lane 位型全部一致
  （复核建议文档将“数值相等”明确为“除 ±0 符号外位型一致”；本轮据此校准了语义表述与测试注释）。
- 独立探针覆盖全部 65536 个 f16 位型、`C=5→Cp=16` 及 `(1,5,2,3)`/`(2,7,5,5)` 等 shape；
  默认 legacy 路径未变（`tile_backend=None` 时 `tileir_ops=0`、`tileir_fallback=0`）。
- 复核时点测试：lowering **269/269**、tilegen **190/190**。
- 复核发现（非阻断）：
  - **P2 / 中**：LeakyRelu 仍只支持 rank-4 NCHW，未继承 HardSwish 的 NHWC/rank-3/rank-2 布局能力；
    若 P1 要求 LeakyRelu 支持 NHWC，应迁移到 `_f32_activation_layout` 并保留 f16 compute/ready `nhwc`。
  - **P3 / 低**：f32 dtype 路径尚未被 lowering 接入（hook 固定传 `"f16"`）；stats 假设 backend 返回单节点；
    `alpha` 经 `_v1_const_val` 舍入为 f16，与 legacy `_materialize_scalar` 语义一致但需在文档中明确。

## 7. 限制

- 仅主机/离线；未真机、未进设备 runner、无性能数据。
- 仅当 `tile_backend="tileir"`（或 `"auto"`）时生效；默认关闭，不改变现有图结果。
- HardSwish 仅 f16 路径被 lowering 接入（与 legacy 一致）；`TileBackend` 方法允许 f32，
  但未接入 f32 logical lowering。
- LeakyRelu 仅 rank-4；其 TileIR 结果与 legacy 存在负零符号差异（数值相等），未尝试规避。
- LeakyRelu 仍未支持 NHWC（与 P1 legacy 能力一致；复核列为本轮唯一 P2 级非阻断发现）。
- `alpha` 按 f16 舍入（与 legacy `_materialize_scalar` 一致）；`TileBackend` 的 f32 dtype 选项未被 lowering 接入。
- HardSigmoid 仍未接入 TileBackend（padding mask 语义限制）。
- 未改变 `xmnpu_ops` 内核、guard/preflight 规则、waiver、ELF/plan 或 SDK 资产结构。

## 8. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_tilegen.py
# 全量主机回归（可参考 Round 43 日志命令）
tools/mlvenv/bin/python tools/test_xmnpu_ir.py
tools/mlvenv/bin/python tools/test_xmnpu_passes.py
tools/mlvenv/bin/python tools/test_xmnpu_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python tools/test_xmnpu_robustness.py --no-write
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

## 9. 变更文件

- `tools/xmnpu_tilegen.py`：两个 TileBackend activation hook + docstring。
- `tools/xmnpu_lowering.py`：`_lower_hardswish` / `_lower_leakyrelu` 接入与回退路径。
- `tools/test_xmnpu_lowering.py`：新增 2 个 TileIR hook checks。
- `notes/xmnpu-p2-act-tileir.md`（本文）、工具链状态 §99、acceptance、README、SDK 同步记录。
