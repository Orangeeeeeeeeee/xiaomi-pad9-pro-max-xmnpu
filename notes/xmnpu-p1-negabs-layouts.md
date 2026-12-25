# xmnpu P1 Neg/Abs 布局扩展：rank-4 NHWC

## 改动
- `tools/xmnpu_lowering.py::_lower_neg_abs` 改为复用 `_f32_activation_layout` / `_ready_after_f32_activation` 做布局解析与 ready 元数据，支持 rank-4 NHWC（ready.nhwc=True）并正确传播 nhwc、N/H/W/C/Cp；rank-4 NCHW、rank-3 NLC、rank-2 NC 行为保持。
- 空张量（n_el<=0）经 `_f32_activation_layout` 结构化拒绝（E_LOWERING）。
- f16 计算语义保持：Neg=x*-1，Abs=max(x,-x)+0（canonical +0）；binary TileBackend hook / legacy 回退保持。
- `LOWERING_OPS` 中 Neg/Abs strategy 文案补充布局与 hook 信息。

## 测试
- `tools/test_xmnpu_lowering.py`：280 passed, 0 failed（新增 negabs_tileir_layouts_parity/accuracy、nan/zero、empty rejection、NCHW 回归；原有 275 项保持）。
- `tools/test_xmnpu_tilegen.py`：190 checks PASS。
- 主机回归：IR 35/35、lowering 280/280、passes 29/29、compile 32/32、guard、preflight、robustness 40/40、QA 26/26 全通过；日志 `/tmp/free_eval/beam_negabs/regress.log`。

## 限制
- 仅主机/离线验证，未触碰设备。
- NHWC 路径依赖上游 Transpose/ready 元数据正确；未扩展新算子或渲染逻辑。
- TileIR parity 为 f16 位级一致（Neg/Abs 无零符号差异）。
