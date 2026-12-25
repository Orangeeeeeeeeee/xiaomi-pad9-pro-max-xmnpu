# P4 f16 严格 ≤2 ULP 整改：可行性调查与阶段方案

> 分支：`free-beam/ulp-fix`（`/tmp/free_eval/beam_ulp_fix`）  
> 基线：`1ce40c8`；调查提交：`666dfd5`  
> 背景审计：`/tmp/free_eval/ulp_audit/report.md`  
> 本 note 是把 `/tmp` 报告落盘到仓库，便于后续追踪；不修改 guard、阈值或默认 device 路径。

## 1. 结论先行

- 当前 ISA/ALU/TMA 能力允许设计 **f16 输入 → f32 累加 → f16 单次舍入（bias 融合）** 的自研 conv，但仓库尚无通用实现。
- stock `convSplitHW` 不能融合 bias；bias 由 `tile_add_f16` 在 f16 输出后相加，存在 second rounding。
- 主机仿真显示：bias second rounding 可造成最大 95 ULP；融合 bias 后最大 1 ULP（4×4, C=OC=8, K=3, 8 seeds）。
- deep f16 模型仍会逐层舍入；当前证据不支持把 strict ≤2 ULP 作为 15 模型发布门禁。
- 建议：保留默认 atol/rtol 门禁；strict ≤2 ULP 仅用于新增算子、单 kernel、小图回归与趋势记录。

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

## 7. 验收口径建议

- 保留默认 atol/rtol 门禁为发布标准。
- strict ≤2 ULP 仅用于新增算子、单 kernel、小图回归、趋势记录。
- 对 15 v1 模型记录 `max_ulp_nonzero` 趋势，不作为 fail。
- 若路线图必须对 15 模型严格 ≤2 ULP，需先完成 Phase 2 并证明收益。

## 8. 关键文件与产物

- `tools/xmnpu_ulp_accum_sim.py`
- `tools/test_xmnpu_ulp_accum_sim.py`（PASS）
- `tools/xmnpu_exactconv_ops.py` / `tools/xmnpu_kernels_exactconv.py`
- `tools/xmnpu_convgen.py` / `notes/xmnpu-conv-general.md`
- `tools/xmnpu_e2e_model.py`
- commit `666dfd5` on `free-beam/ulp-fix`
