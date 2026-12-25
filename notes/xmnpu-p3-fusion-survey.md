# P3 融合与布局差距调查 + 主机增量设计报告

## 0. 结论先行
- 现状：P3 融合/布局仍为 0/4（v1.0 验收口径）。现有 `fuse`/`conv_affine` 已落地但默认保守、opt-in；运行时无 conv+逐点融合内核，量化-卷积融合未做。
- 可主机完成：图级 conv_affine、点式链 FusedPointwise、常量/BN 折叠、layout pass 识别；这些已可离线验证（host golden/guard）。
- 需设备/新 ABI：运行时 fused kernel（conv+epilogue）、量化 conv 融合、NHWC layout 融合、性能 A/B。
- 建议：保持默认保守；先扩展主机图融合覆盖（conv+pointwise、quant QDQ）与数值契约测试；设备内核留 P2/P3 后端。

## 1. 支持矩阵（证据）
| 能力 | 状态 | 证据 |
|---|---|---|
| fold/simplify/identity | 默认 | xmnpu_passes.DEFAULT_PASSES |
| fuse (pointwise chains) | 默认 | _pass_fuse -> FusedPointwise; lowering expand_fused |
| conv_affine | opt-in | fold_conv_affine; notes xmnpu-p3-fusion.md; tests 1204+ |
| gemm_fused_conv (GAP+Flatten+Gemm) | lowering | xmnpu_lowering stats gemm_fused_conv; tests 444/753 |
| quant conv / QDQ fusion | 无 | grep 无 QDQ fuse |
| runtime fused affine kernel | 无 | notes: 未实现 |
| layout fusion (Transpose/Pad/Concat) | 无 | 各自独立 copy2d; 无 fuse |
| 常量折叠/BN 折叠 | 有 | _fold_bn_into_conv, fold |

## 2. 数值契约
- conv_affine：f32 合并，不与默认链逐位一致；声明 non-bitwise；host golden 容差验证。densenet max_abs 0.0216->0.0287, fail_count=0。
- fuse (FusedPointwise)：lowering 前展开，运行时仍逐 op 执行；数值与原链一致（expand 还原）。
- 量化：QDQ 逐位口径单独；未融合，无 second rounding 变化。

## 3. 分阶段方案
P0 (host, 低风险):
- 扩展 conv_affine 识别：Conv->Add/Mul（无 BN）已支持；增加 Conv->Relu/activation? 需数值契约。
- quant QDQ 融合设计：Q->Conv->DQ 合并为 quantized conv（需 lowering 支持 int8 conv），host golden 对照。
- pointwise chain fusion 覆盖更多 op（当前 _is_fusable_node 列表）。
P1 (host + lowering):
- conv+pointwise epilogue 融合为 Conv attrs（bias/activation）在 IR 层，lowering 生成单 conv 节点（非新 kernel），验证数值。
P2 (device):
- 运行时 fused kernel（conv+relu/bias）需新 ELF/ABI 验证；性能 A/B。

## 4. 风险与待设备项
- f16 舍入次数变化导致 non-bitwise；必须 local golden + guard。
- 共享大文件 xmnpu_passes.py/xmnpu_lowering.py 冲突风险；避免大改，先原型。
- 设备 kernel 未实现，不能声称性能提升。

## 5. 已做/未做
已做：survey、支持矩阵、设计；未做：新融合实现（避免冲突）；设备验证未触。
