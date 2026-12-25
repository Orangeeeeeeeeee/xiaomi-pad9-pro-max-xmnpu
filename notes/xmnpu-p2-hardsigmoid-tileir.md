# P2 TileBackend 生成内核：HardSigmoid hook（Round 46）

> 日期：2026-12-25 08:49（Asia/Shanghai）· 实现：lead · 复核：free-beam（只读，进行中）
> 范围：仅主机/离线验证；不触设备/ADB、不产生新 ELF/plan、不改 guard/preflight 规则或 waiver，
> 默认 `tile_backend=None` 的 legacy 路径不变。

## 1. 结论

- 在 `TileBackend` 新增 `lower_hardsigmoid`：用一个 `tile_pointwise` 节点完成
  `clamp(alpha*x + beta, 0, 1)` 的 f32 计算 + f16 输出（单次最终舍入）。
- 在 `xmnpu_lowering.py::_lower_hardsigmoid` 中接入 `tile_backend` opt-in 钩子；
  成功则发出生成节点并维护 ready 元数据/统计，任何失败回退原有 legacy dense/tile 链。
- 非 16 倍数通道 C→Cp 时，使用 f16 0/1 channel mask 作为 B 输入乘到仿射结果上，
  保证 padding channel 输出为零（取代 legacy 的 full f32 alpha/beta 常量中的零填充）。
- 主机测试：`tools/test_xmnpu_lowering.py` **273/273**、`tools/test_xmnpu_tilegen.py`
  **190 checks PASS**；全量主机回归全绿（见 §5）。

## 2. 背景与目标

Round 45 的 HardSwish/LeakyRelu TileBackend hook 已证明 P1 lowering 的 opt-in 生成路径可复用
TileIR 点式能力。HardSigmoid 的 legacy 实现使用 full f32 alpha/beta 向量（padding 处置 0）、
f32 affine、cast f16、f16 clamp `[0,1]`；本轮用单节点 f32 计算复刻该语义，并保留通道 padding
不变量，同时避免为生成路径构造两份 full-length f32 常量缓冲。

## 3. 实现

### 3.1 `tools/xmnpu_tilegen.py`

- 新增 `TileBackend.lower_hardsigmoid(x, out, n, alpha=0.2, beta=0.5, mask=None, dtype="f16", compute=None)`：
  - 构造 `aff = a*float(np.float32(alpha)) + float(np.float32(beta))`；
  - 若 `mask is not None`（C<Cp）：`aff = aff * b`（`b` 为第二个 f16 输入 0/1 向量），输入列表为 `[x, mask]`；
  - 表达式 `min(max(aff, 0.0), 1.0)`，输出 `f16`，`compute="f32"`，单节点 TileIR pointwise；
  - 对 `n<1`/非 f16/f32 dtype 返回 None（触发统一回退）。
- 方法文档补充了 padding mask 与“单次最终舍入”的契约。

### 3.2 `tools/xmnpu_lowering.py`

`_lower_hardsigmoid` 在 legacy 常量构造前执行：

- 若 `tile_backend` 为真：
  - C != Cp 时构造 `Cp` 宽 f16 向量（前 C 项为 1，其余 0），通过
    `_materialize_vector_repeat(mvec, rows, "hs_mask_<out>")` 生成 B 输入 mask（hex 常量，全零时复用 zero buffer）；
  - 调用 `_tile_nodes("hardsigmoid", r["buf"], out_buf_ir, n_el, float(alpha), float(beta), mask, "f16")`；
  - 成功则 `_emit_tile_nodes`、`_ready_after_f32_activation(...)` 并直接返回；失败/缺失方法由
    `_tile_nodes` 计数 `tileir_fallback`，继续走原 legacy 路径。
- `tile_backend=None` 时完全不调用钩子，legacy 节点/统计与之前一致。

### 3.3 布局与语义

- 复用 `_f32_activation_layout`：支持 rank-4 NCHW/NHWC、rank-3 NLC、rank-2 NC，输出 ready 元数据
  保留 `nhwc`/`N,H,W,C,Cp,logical_shape`（rank-3 含 L）。
- `alpha`/`beta` 先经 `np.float32` 舍入再传给 TileIR 常量；mask 使用 f16 0/1，乘法在 f32 计算域，
  对有效通道乘以 1.0 是精确的，不改变 affine 结果；padding channel 的 affine 结果乘以 0 后 clamp，
  保持零填充。
- 数值语义：legacy 是 f32 affine → f16 舍入 → f16 clamp；hook 是 f32 affine → mask 乘法 →
  f32 clamp [0,1] → f16 单次舍入。`0.0`/`1.0` 在 f16 精确，有限/Inf 输入下两者逐位一致
  （见 §5 的穷举探针）；NaN 输入两边仍输出 NaN，但 NaN payload/符号位不保证位型一致。

## 4. 测试

新增到 `tools/test_xmnpu_lowering.py`（放在既有 `hard_activations_tileir` 块之后）：

- `hardsigmoid_tileir_parity`：C=5→Cp=16，双层 HardSigmoid（默认 0.2/0.5 与自定义 0.25/0.6），
  输入含 ±0、±6、±2.5、随机 f16 值；legacy 与 tileir 输出逐位相等。
- `hardsigmoid_tileir_stats`：tileir_ops=2、tileir_nodes=2、tileir_fallback=0。
- `hardsigmoid_tileir_c16_parity`：C=16 单输入路径（无 mask），逐位相等且
  tileir_ops=1、nodes=1、fallback=0。
- `hardsigmoid_tileir_layouts_parity`：NHWC（C=5 经 Transpose 进出）、rank-3 NLC、rank-2 NC
  混合模型，三个 HardSigmoid 分支均逐位相等，tileir_ops=3/nodes=3/fallback=0。

额外临时探针（未加入仓库）：

- C=16：65,536 个 f16 位型全部输入；非 NaN（有限 + ±Inf）输出逐位一致，差异仅出现在 NaN 输入
  （2,044 个位型），两边输出均为 NaN 但位型不同。
- C=5（mask 路径）：全部 63,490 个非 NaN f16 位型（N=12,698, C=5, H=W=1）逐位一致。
- `tools/test_xmnpu_tilegen.py`：190 checks PASS，确认 TileBackend 其他路径未退化。

回归命令与结果：

- `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py` → `SUMMARY 273 passed, 0 failed`
- `tools/mlvenv/bin/python tools/test_xmnpu_tilegen.py` → `TOTAL 190 checks: PASS`
- 完整主机回归 `/tmp/round46_regress.log`：`OVERALL_RC=0`：
  - IR 35/35（5.92s）
  - lowering 273/273（5s）
  - passes 29/29（25.36s）
  - compile 32/32（6s）
  - guard 209/209（7.974s）
  - preflight 65/65（2.959s）
  - robustness 40/40（`--no-write`，25s）
  - QA 26/26（36.9s）

## 5. 复核

free-beam 只读复核 **PASS（无阻断 bug）**，报告 `/tmp/free_eval/beam_r46/review.md`；仓库未修改、未触设备/ADB/NPU。

- 复核时点主仓 lowering `273/273 passed, 0 failed`，tilegen `190 checks: PASS`；未提交前 HEAD 为 `d9475e5`。
- 独立探针：direct generated 4/4 全 65536 f16 位型 `mismatch=0`；alpha/beta 非默认（0.25/0.6、2.0/-1.0）与 `mask=None` 亦 bitwise equal；lowering parity 覆盖 C=5、C=16、NHWC、rank-3、rank-2，`mismatch=0`；padded channel 含 NaN（`equal_nan=True`）与 legacy 一致；fallback 探针在 backend 缺方法/返回 `None`/抛异常时 `tileir_fallback=1`、legacy `tile_ops=4`。
- 复核确认 hook 顺序、mask 乘在 affine 后 clamp 前、padded channel 乘 0 得 0、ready 元数据与默认 `tile_backend=None` legacy 完整回退均正确。
- 非阻断项：① stats 仍按 backend 调用次数计数，若未来 backend 产生多节点需重定义；② 非有限 alpha/beta 会使 Hook 抛 `TileIRError` 并回退 legacy（稳定保守，已在 §6 记录）；③ mask 为 f16 0/1，未来若非二值需重验；④ 空张量在 `_f32_activation_layout` 先报 `E_LOWERING`，与 legacy 一致。
- 说明：复核中“全 65536 f16 位型 bitwise equal”针对 direct generated 路径；lead 额外对 lowering 全 65536 位型穷举发现 2044 个 NaN 输入仅 NaN payload 位型不同（`equal_nan=True` 数值一致，有限/Inf 位型全部一致），本笔记 §4/§6 已按更严格口径记录。该差异不构成阻断，也不在正式测试中固化。

## 6. 限制与后续

- 仍仅支持 P1 lowering 的 f16 logical 路径；f32 dtype 未接入该 hook。
- NaN 输入的 payload/符号位不保证与 legacy 逐位一致（两边均是 NaN）；若需要严格 NaN 位型契约需另行设计。
- `alpha`/`beta` 非有限值（NaN/±Inf）时 TileBackend 常量校验会抛 `TileIRError`，由 `_tile_nodes` 回退 legacy；hook 仅承诺有限 alpha/beta。
- `tileir_ops` 仍按 backend 调用次数计数；当前 hook 固定产出单节点，未来多节点 backend 需调整统计口径。
- TileBackend hook 在 `tile_backend` 为真且 C<Cp 时会预先物化 mask 常量；若 backend 意外回退，已生成
  的 mask 常量会成为未使用输入（不改变数值/节点语义；当前仅后端缺失/异常时才会发生）。
- 未真机验证、未生成新 ELF/plan、未改 guard/preflight/waiver。
- 后续可考虑把 HardSigmoid 也用于 HardSwish 的中间 `hard_sigmoid(x)` 生成节点（当前 HardSwish
  仍是独立公式），或补 f32 输出/更多激活（如 HardSwish 已支持、LeakyRelu 的 NHWC/rank3 扩展）。

## 7. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_tilegen.py
```

## 8. 变更文件

- `tools/xmnpu_tilegen.py`
- `tools/xmnpu_lowering.py`
- `tools/test_xmnpu_lowering.py`
- `notes/xmnpu-p2-hardsigmoid-tileir.md`（本文件）
- 后续同步：toolchain status §100、acceptance、README、SDK
