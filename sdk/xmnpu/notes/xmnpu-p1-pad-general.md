# P1 Pad 四维零填充扩展（Round 38，仅主机）

- 时间：2026-12-25 05:30–05:47（Asia/Shanghai）
- 基线：`0f434e0`（Round 37，工作树干净）；本轮改动见提交。
- 性质：**仅主机/离线**；未触设备、ADB、guard/preflight 规则或 waiver；未新增 ELF/plan、无新内核；未新增依赖。
  free-beam 只做只读复核（按用户口径未使用 iceman）。
- 触发：P1 Pad 原实现只支持 rank-4 空间 H/W padding，batch/channel padding 会被静默当作 0（4 值 pads 路径）
  或直接拒绝（8 值 pads 中非空间维非零）；`_lower_pad` 的 `(b, e)` 解包实际已经接收 8 值但只消费
  `pt/pl/pb/pr`。本轮补齐 constant-0 的 batch/channel/spatial 四维 pads，并补上评审发现的边界诊断。

## 1. 结论

`tools/xmnpu_lowering.py::_lower_pad` 现在支持 rank-4 NCHW 输入、8 值固定 `pads` 属性
（`[pn0, pc0, pt, pl, pn1, pc1, pb, pr]`）的 `mode=constant, constant_value=0`：

- 输出逻辑 shape 必须等于 `(N+pn0+pn1, C+pc0+pc1, H+pt+pb, W+pl+pr)`；输出物理通道对齐
  `Cp_out = align(C_out)`；输出缓冲由 GC 以 `init="zero"` 分配，只把输入有效区域 copy 到输出
  对应偏移，未写区域（batch/channel/spatial padding，含物理 Cp padding）保持零。
- **无 channel pad**（`pc0=pc1=0`）走 per-N 的 spatial 快路径：每个 N 一个 copy2d，
  `rows=H, copy=W*Cp, src_row=dst_row=W*Cp`，`src_off=n*H*W*Cp`，
  `dst_off=(((n+pn0)*OH+pt)*OW+pl)*Cp`；batch pad 通过 `n+pn0` 偏移，batch 边界行保持零。
- **有 channel pad** 时按每 `(n,h)` 发射 copy2d 节点在物理 NHWC 上搬像素内通道，而不是整行复制：
  `rows=W, copy=C, src_row=Cp, dst_row=Cp_out`，
  `src_off=(n*H+h)*W*Cp`，`dst_off=((((n+pn0)*OH+h+pt)*OW+pl)*Cp_out+pc0)`；
  每侧 channel pad 的物理 Cp 对齐 padding 与空闲通道保持零。此路径最多允许 `N*H <= 4096`
  个 copy2d 节点（容量策略，超过则 `E_LOWERING`）。
- **空张量拒绝**：输入或输出任一维为 0（如 `H=0`、`N=0`）在读 ready 之前以
  `E_LOWERING` 明确拒绝，避免 GC compile/interpret 内的 `SystemExit`/`KeyError`。
- `mode=reflect` 仍只支持 spatial H/W（batch/channel pads 明确拒绝）；`mode=edge`、
  非零 `constant_value`、负 pads、rank != 4、pads 长度非 4/8 继续以 `E_LOWERING`/
  `E_SHAPE_INFER` 拒绝。无动态 tensor pads、无通道 padding 的 reflect 扩展。
- 复用 GC 既有 zero-init + copy2d，无新内核、无 ABI/guard 改动、**未真机**。

## 2. 实现

只改 `tools/xmnpu_lowering.py` 与 `tools/test_xmnpu_lowering.py`：

- `tools/xmnpu_lowering.py`：
  - `_lower_pad`（line 2744 起）：8 值 pads 解包为 `pn0,pc0,pt,pl,pn1,pc1,pb,pr`，
    计算期望输出 shape（line 2771 附近），新增空张量守卫（line 2782）；
    constant 0 分支按 `pc0/pc1` 分为 per-N 快路径（line 2819）与 channel copy2d
    路径（line 2826 起，节点上限 line 2829，copy2d line 2836–2839）；
  - ready 元数据更新为输出 `ON/OC/OH/OW` 与 `Cp_out`（`Cp_out = align(OC)`）；
  - `LOWERING_OPS["Pad"]` 策略描述更新为四维 zero pads + 快/通道路径 + N*H 上限 +
    reflect 仅空间（line 163）；模块 docstring 的 P1 Pad 摘要更新；
  - 未改 importer/passes/guard/preflight/图编译器/内核/runner；无新 plan/ELF；未触设备。
- `tools/test_xmnpu_lowering.py`：
  - 新增 `pad_zero_all_dims`（batch+channel+spatial pads 一次性，shape `[1,3,2,2]` →
    `[4,6,3,5]`，校验 accuracy 与 `channel_pad`）；
  - 新增 `pad_zero_channel_restride`（C=16→19、Cp 16→32、输出 shape `[1,19,4,4]`）；
  - 新增 `pad_zero_batch`（batch-only pads 走 spatial 快路径）；
  - 新增 `pad_reflect_batch_diag`（reflect batch pad 仍结构化拒绝）；
  - 复核后新增 `pad_empty_h`/`pad_empty_n` 空张量诊断、`pad_channel_cap_over`
    （N*H=4097 拒绝）、`pad_channel_cap_4096`（4096 边界可 lower，`legacy_nodes==4096`）
    共 7 + 4 = 11 个 checks（232 → **243**）；
  - 既有 `pad_zero`、`pad_reflect`、`pad_edge`、非零 constant/cval 诊断保留。

## 3. 测试与复核

### 3.1 本机测试

- `tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py`：OK。
- `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py`：**243 passed, 0 failed**
  （Round 37 基线 232 + 7 四维 Pad checks + 4 复核边界 checks）。
- 额外随机探针（临时 /tmp 脚本）：36 组随机张量形状/pads（含 C=1/2/3/5/7/16/17/32、
  非方 H/W、batch/channel/spatial 组合）全部与 `np.pad(..., mode='constant')` 误差 ≤ 1e-3。
- 全量主机回归（`/tmp/round38_regress2.log`，2026-12-25 05:44–05:47，复核修复后）：
  - `tools/test_xmnpu_ir.py`：35/35（6.10 s）
  - `tools/test_xmnpu_lowering.py`：243/243（6 s）
  - `tools/test_xmnpu_passes.py`：29/29（26.22 s）
  - `tools/test_xmnpu_compile.py`：32/32（6 s）
  - `tools/test_xmnpu_guard.py`：209/209（8 s；`ran=209 failures=0 errors=0 skipped=0`）
  - `tools/test_xmnpu_preflight.py`：65/65（3 s）
  - `tools/test_xmnpu_robustness.py --no-write`：40/40（25 s）
  - `artifacts/xmnpu/qa/run_local_tests.py`：26/26（34.8 s）
  - 首轮日志 `/tmp/round38_regress.log`（复核修复前，lowering 239/239）仅作历史。
  - 本机运行使用 `PYTHONDONTWRITEBYTECODE=1`；`--no-write` 未写脏 robustness 报告。
- 未运行真机/ADB；无新内核/ELF/plan；设备侧 zero-init 假设未独立验证（见 §4）。

### 3.2 free-beam 只读复核

- 任务：Timeline `p1-pad-general-review`（只读）；报告 `/tmp/free_eval/beam_r38/review.md`，
  探针 `/tmp/free_eval/beam_r38/probe_pad.py`、`probe_fuzz.py`、`probe_empty.py`、`probe_reject.py`；
  未修改仓库文件。
- 结论：**PASS（正维度模型），无阻断 bug**。复核时点 lowering 239/239；独立探针：
  - 5 个正维度代表性用例全部通过，max abs err ≤ 0.00065135956；
  - 30 组随机形状/pads（含 C=1/3/5/16/17/19、非方 H/W、batch/channel/spatial）全部通过；
  - 审计确认 GC 为 copy2d 输出注册 `init="zero"`，通道路径 `Cp` 16→32、src/dst row stride
    与偏移几何正确；batch 偏移正确；负 pads、reflect batch/channel、非零 constant、rank!=4
    均走结构化拒绝；`cval` 的 importer 常量属性与 lowering 一致。
- 复核意见及本轮处理：
  - Medium：空维度（`H=0`/`W=0`/`N=0`）会在 GC/interpret 中 `SystemExit`/`KeyError`
    → 已在 `_lower_pad` 形状校验后加空张量守卫（line 2782，`E_LOWERING` + hint），
    并加 `pad_empty_h`/`pad_empty_n` 两个 checks；
  - Medium：channel-pad 的 `N*H <= 4096` 上限边界未测 → 已加 `N*H=4097` 拒绝与
    `N*H=4096` 可 lower 的 checks（line 2829 检查；4096 边界仅 lower，不编译）；
  - Low：channel 分支 `try/except SystemExit` 实际未触发（`_copy2d` 只发 IR）
    → 保留，不影响行为；文档已声明；Large W 行拆分、reflect 代表性验证、设备端
    zero-init 未独立验证 → 列入 §4 残余风险。
- 按用户口径未使用 iceman；复核仅由 free-beam 完成。

## 4. 限制与残余风险

- **仅主机**：新路径未真机验证；没有新内核、无新 ELF/plan；channel pad 在 P1 中未接 GPU/NPU
  实机。
- 仅支持固定属性 pads 的 `mode=constant, constant_value=0` 与 spatial-only `reflect`；
  不支持 `edge`、非零 constant、负 pads、动态 tensor pads、reflect batch/channel pads、
  rank != 4。
- `N*H > 4096` 的 channel-pad 是容量策略拒绝；4096 边界只验证到 lower 阶段，未验证编译/执行
  时间与设备行为。
- 输出缓冲依赖 GC `init="zero"` 的零初始化语义；主机 `interpret` 已覆盖，设备端未独立验证。
- 大 W（行拆分）未独立压力测试；空张量（N/C/H/W 任一为 0）明确拒绝，不视为支持。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
# 全量主机回归（本轮最终日志 /tmp/round38_regress2.log）：
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_ir.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_passes.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_compile.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_guard.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_robustness.py --no-write
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```
