# P4 f16 严格 ≤2 ULP 整改：可行性调查与阶段方案

> **状态与口径（Round 59 集成审核，2026-12-25）**：本 note 仅为 **host 仿真 / 设计 / 可行性调查**记录，
> **不是设备验证**（未触设备/ADB/NPU，不得写 device proven）；文中的 `fused_bias`/Phase 1 设计**未落地生产代码**，
> 默认行为、guard、阈值与 device 路径均未修改。**ULP 严格口径已于 2026-12-28 由用户 m27439 授权 lead 裁定为 Path C（见 §0；原“待用户确认”表述为历史）**；
> 下文“建议 / 验收口径建议”均为待确认的调查建议，不构成已定政策。背景 ULP 审计一分支（`free-beam/ulp-audit`）
> 与 Phase 2 报告未在 Round 59 集成。
>
> 分支：`free-beam/ulp-fix`（`/tmp/free_eval/beam_ulp_fix`）  
> 基线：`1ce40c8`；调查提交：`666dfd5`  
> 背景审计：`/tmp/free_eval/ulp_audit/report.md`  
> 本 note 是把 `/tmp` 报告落盘到仓库，便于后续追踪；不修改 guard、阈值或默认 device 路径。

## 0. 2026-12-28 裁定（Path C；用户 m27439 授权）

- 用户 m27439（2026-12-28）回复“批准，ulp口径由你抉择”；AB2b 探针 D 单窗同时获批准（另案离线设计/guard 审查）。
- **v1.0 浮点模型级门禁**：声明的 atol/rtol（默认 0.02/0.02；mobilenetv2 0.05、candy/mosaic 0.6 为已声明特例）。15 个真实 f16 模型 fail_count=0；P4 5 个合成非 CNN 独立门禁 5/5（atol=rtol=0.02）。
- **严格 ≤2 ULP 保留为诊断指标**：`tools/xmnpu_ulp_report.py`（host-only 只读），当前全量 strict Fail、atol 门禁 Pass；不隐藏、不宣告严格达标。单 kernel/新增算子以 ≤2 ULP 诊断与误差归因跟踪。
- **Path A**（通用 f32 累加/单次舍入 conv，预计 8–15 轮，TMA recipe 未解）列为 v1.x 工作，不阻断 v1.0；**Path B** 不可行。
- 影响：验收 2 由 PARTIAL 调整为 **PASS（Path C 口径）**；验收 3/4 仍 PARTIAL；Gate M2/M3/M4 不变；严格 ULP 覆盖缺口继续在 P4 证据矩阵中如实标记；不修改阈值、编译器、guard、设备证据。
- 证据：本文件 §1–§3、`notes/xmnpu-p4-ulp-audit.md`、`notes/xmnpu-p4-ulp-diag.md`、`tools/xmnpu_ulp_report.py`；既有设备数据仍为 15 f16 + 2 int8 + 5 synthetic。

## 1. 结论先行

- 当前 ISA/ALU/TMA 能力允许设计 **f16 输入 → f32 累加 → f16 单次舍入（bias 融合）** 的自研 conv，但仓库尚无通用实现。
- stock `convSplitHW` 不能融合 bias；bias 由 `tile_add_f16` 在 f16 输出后相加，存在 second rounding。
- 主机仿真显示：bias second rounding 可造成最大 95 ULP；融合 bias 后最大 1 ULP（4×4, C=OC=8, K=3, 8 seeds）。
- deep f16 模型仍会逐层舍入；当前证据不支持把 strict ≤2 ULP 作为 15 模型发布门禁。
- 调查建议（**待用户确认，非已定口径**）：保留默认 atol/rtol 门禁；strict ≤2 ULP 仅用于新增算子、单 kernel、小图回归与趋势记录。

## 2. 已证实证据

- ISA：ALU 有 f32 MUL `602/00`、f32 ADD `602/01`、f16↔f32 CVT `758/02`/`744/0c`；TMA 支持 f16/f32/u8/s8 buffer。无 FMA，累加为显式 ADD，顺序可控。
- `exactconv` 已在 k2s2 上证明 f32 单累加器 + bias 融合 + 单次舍入真机位相等（6 内核，40496 B，md5 `f6595503...`）。
- `_conv_ref` f16 路径：float32 累加后 cast f16。
- stock conv 路径：bias 由 `tile_add_f16` 在 f16 输出后加（second rounding）；本地集成参考按该语义 0 ULP。
- lowering `_bias_broadcast`：bias 先 cast f16，重复 materialize，再 `tile_add_f16`。
- 默认门禁：atol/rtol；`ULP_TARGET=2` 仅 `--strict-ulp`。
- 主机审计：单层 f16 conv 主机 f32-accum vs ORT CPU f16 max_ulp_all=1（3 seeds）。
- 主机仿真：`tools/xmnpu_ulp_accum_sim.py`，8 seeds，max current 94 ULP，fused max 1 ULP；sanity test PASS。

## 3. 未证实 / 假设 / 推测

- 假设：stock `convSplitHW` 内部也是 f32 累加后 cast f16（与 conv_ref 一致，但无 ELF 源码证据）。
- 推测：融合 bias 可降低 mobilenetv2 ~0.04 noise floor，但 deep f16 storage 仍可能导致 strict >2。
- 推测：对齐 ORT 累加顺序可消除单层 1 ULP 系统差，但 ORT 内部顺序未在仓库记录。
- 推测：candy/mosaic 大值若改 f32 输出/中间可改善，但需要 f32 conv 与 f32 图栈，成本高。

## 4. 可行性结论

| 目标 | 当前能力 | 可行性 |
|---|---|---|
| f16 输入→f32 累加→f16 单次舍入（bias 融合） | ALU/CVT/TMA 支持；exactconv 已证 k2s2 | 可行，但需自研通用 conv kernel |
| 修改 stock convSplitHW 融合 bias | 无源码/不可 patch device ELF | 不可行 |
| 全模型 f32 存储/中间 | f32 ops 存在，但 conv 仅 f16/i8 | 高成本，P2/P3 级 |
| strict ≤2 ULP 作为 15 模型发布门禁 | deep f16 舍入 + 顺序差异 | 当前证据不支持 |

## 5. 分阶段方案

### Phase 0：语义与探针（主机）
- 固化 reference note：ORT CPU f16 conv 累加顺序、bias 融合与否、f16 storage per layer。
- 新增小图 strict ULP 回归：单 conv、pointwise、GAP/reduce。
- 记录 `max_ulp` / `max_ulp_nonzero` 趋势，不改阈值。

### Phase 1：host/interpret 层
- 评估 `_conv_ref` / lowering / interpret 增加 opt-in `fused_bias` 的最小方案（仅主机/仿真；不改默认 device 路径）。
- 用主机数值对比 current vs fused，量化 second rounding。
- 对 mobilenetv2 代表性层/模型给出差异估计（需 ORT 累加顺序假设）。

### Phase 2：ISA/内核
- 基于 exactconv 模板，先实现 1x1/3x3 f16 conv 的 f32 accum + bias 融合 + 单次 cast。
- 离线 simulator 先行，再单窗真机验证。
- 仅在真机位相等后接入 graph compiler 作为可选 op。

### Phase 3：模型级
- 对 candy/mosaic 评估 f32 中间/输出或保持 declared atol。
- 若 strict 仍 >2，记录为 f16 storage 固有舍入，不放宽阈值。

## 6. 风险与阻塞

- stock conv 无法 patch；通用 f32-accum conv 未实现；exactconv 仅 k2s2。
- 证据缺口：ORT 内部累加顺序、device conv 实际 accum 顺序、mobilenetv2 层级 fused 改善量。
- 设备验证必须后续持锁、超时、最小规模进行。
- f32 accum kernel 的性能/SMEM 可能劣于 stock；deep f16 storage 仍导致 ULP 累积。

## 7. 验收口径调查建议（待用户确认；Path A/C 决策未定）

- 保留默认 atol/rtol 门禁为发布标准。
- strict ≤2 ULP 仅用于新增算子、单 kernel、小图回归、趋势记录。
- 对 15 v1 模型记录 `max_ulp_nonzero` 趋势，不作为 fail。
- 若路线图必须对 15 模型严格 ≤2 ULP，需先完成 Phase 2 并证明收益。

## 9. Phase 1 主机 fused-bias 语义对比（未改默认路径）

### 9.1 最小方案设计（opt-in，仅主机/仿真）

在真实代码中增加 `fused_bias` 语义选项时，最小改动应为：

1. `_conv_ref(..., fused_bias=False, bias=None)`：
   - current：`acc f32 -> cast f16 -> add bias(f16)`（现状）。
   - fused：`acc f32 -> add bias(f32) -> cast f16`。
2. conv node 可选字段 `fused_bias` 与 `bias`；interpreter 仅在显式开启时走 fused，否则保持 stock/tile_add 路径。
3. lowering：`_bias_broadcast` 默认不变；仅当节点声明 `fused_bias=True` 时跳过外部 bias add，并把 bias 交给 conv 语义。
4. 默认 device 路径永远 current，因为 stock `convSplitHW` 无法融合 bias；fused 只对 host 仿真或未来自研 kernel 有意义。

该方案不改变 guard、阈值、默认行为，也不要求 device ELF 变更。

### 9.2 主机对比结果

- 单 conv（4×4, C=OC=8, K=3, 8 seeds）：current max 94 ULP；fused max 1 ULP。
- 小型 MobileNetV2-like block（8×8, C=8, expansion=2, 3 seeds）：current max 16 ULP；fused max 0 ULP。
- 结论：bias second rounding 是可量化、可移除的误差源，但仅移除 second rounding 不解决 deep f16 storage 的逐层舍入；mobilenetv2 仍为 14718 max_ulp_nonzero，因此不能仅靠 fused bias 达到 strict ≤2 ULP。

### 9.3 Phase 1 产物

- `tools/xmnpu_ulp_phase1_mobilenet.py`
- `tools/test_xmnpu_ulp_phase1_mobilenet.py`（PASS）
- ORT 累加顺序假设：主机参考采用 kh,kw 顺序的 sequential f32 accum；ORT/device 可能不同，单层差异约 1 ULP。

## 8. 关键文件与产物

- `tools/xmnpu_ulp_accum_sim.py`
- `tools/test_xmnpu_ulp_accum_sim.py`（PASS）
- `tools/xmnpu_exactconv_ops.py` / `tools/xmnpu_kernels_exactconv.py`
- `tools/xmnpu_convgen.py` / `notes/xmnpu-conv-general.md`
- `tools/xmnpu_e2e_model.py`
- commit `666dfd5` on `free-beam/ulp-fix`
