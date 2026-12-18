# FSR4 4.0.2 模型结构速记（来自 SDK HLSL，lead 初步梳理）

来源：`artifacts/web/fsr4/fsr4-sdk-2.0.0/Kits/FidelityFX/upscalers/fsr4/internal/shaders/fsr4_model_v07_i8_balanced/passes_1080.hlsl`
（1080p 静态 shape 版本；另有 2160/4320 版本；i8 与 fp8 两套模型，每套 6 个预设）。
注：RE 仓库 `fsr4-re-4.1.0` 的 architecture/IMPLEMENTATION_GUIDE 针对 4.1.0 且部分为静态推测；权重/形状以 SDK HLSL 4.0.2 为准。本文件为 lead 初读，细节以 `tools/fsr4/` 的解析脚本产出为准。

## 14 个计算 pass（i8_balanced, 1080p，NHWC，括号为 (C,H,W)）
| pass | 算子 | 输入 → 输出 | 权重/参数 |
|---|---|---|---|
| 0 | `Conv2D_k2s2b` | NHWC_inputs (7,1080,1920, fp16?) → int8 (16,540,960) | weight (16,7,2,2) int8, bias (16,) fp16; k2 s2; 即 encoder1/DownscaleStridedConv2x2 |
| 1 | `ConvNextBlock` | (16,540,960) → (16,540,960) | dw 3x3 16, pw 16→32, pw 32→16; 残差+ReLU; encoder2/ResidualBlock_0 |
| 2 | `ConvNextBlock` | (16,540,960) → (16,540,960) | 同上; encoder2/ResidualBlock_1 |
| 3 | `FusedConv2D_k2s2b_QuantizedOutput` | (16,540,960) → (32,270,480) | weight (32,16,2,2), bias (32,); encoder2/downscale; 参数含 2 个 scale: 0.0158696, 0.0164043 |
| 4 | `FasterNetBlock<32,1>` | (32,270,480) → (32,270,480) | partial conv (16,16,3,3)+bias(16,), concat → pw_expand (64,32,1,1)+bias(64,), ReLU, pw_contract (32,64,1,1)+bias(32,), Add res; 5 个 scale 常数; encoder3/RB0 |
| 5 | `FasterNetBlock<32,1>` | (32,270,480) | encoder3/RB1 |
| 6 | `FusedConv2D_k2s2b_QuantizedOutput` | (32,270,480) → (64,135,240) | weight (64,32,2,2), bias (64,); scales 0.0174953, 0.0256480 |
| 7 | `FasterNetBlock<64,...>` | (64,135,240) → (64,135,240) | partial conv (32,16,3,3)+bias(32,), pw_expand (128,64,1,1)+bias(128,), pw_contract (64,128,1,1)+bias(64,); bottleneck/RB0 |
| 8 | `FasterNetBlock` | (64,135,240) | bottleneck/RB1 |
| 9 | `FNB_CT2D_ADD` | (64,135,240) → (32,270,480) | bottleneck/RB2 融合 `UpscaleConvTranspose2x2/upscale_conv/ConvTranspose` + `decoder3/skip_pop_0/Add`（有跨层 skip add！） |
| 10 | `FasterNetBlock<32,1>` | (32,270,480) | decoder3/RB1 |
| 11 | `FNB_CT2D_ADD` | (32,270,480) → (16,540,960) | decoder3/RB2 + UpscaleConvTranspose2x2 32→16 + decoder2/skip_pop_0/Add |
| 12 | `ConvNextBlock` | (16,540,960) → (16,540,960) | decoder2/RB2（注意 name 为 ResidualBlock_1 的输入 buffer，实际是 decoder2 RB2） |
| 13 | `CNB_CT2D` | (16,540,960) → (8,1080,1920) | decoder2 RB + UpscaleConvTranspose2x2 (weight (8,16,2,2), bias (8,)) → 最终 8 通道 int8，写 `buffer_fused_quantized_NHWC_output`；UpscaleConvTranspose2x2 为 k2s2 反卷积 |

注：pass9/11 说明网络有 encoder→decoder 的 skip 连接（`skip_pop_0/Add`），RE 文档“无 skip”是静态推断错误；具体 skip 源需从 call 参数与 buffer 名确认。`*_post` pass 是 scatter/数据重排（无算术）。

## 融合算子头文件（语义参考）
`artifacts/web/fsr4/fsr4-sdk-2.0.0/Kits/FidelityFX/upscalers/fsr4/dx12/ml2code_runtime/operators/int8_NHWC/`：
- `Conv2D_k2s2b.hlsli`(448 行)、`Conv2D.hlsli`(436)、`Conv2D_k3p1b.hlsli`、`Conv2D_k3p1gb.hlsli`、`ConvTranspose2D_k2s2b.hlsli`、`Relu.hlsli`、`Add.hlsli`、`Concat.hlsli`、`Pad.hlsli`、`QuantizeLinear.hlsli`
- `Fused/ConvNextBlock.hlsli`(562)、`Fused/FasterNetBlock.hlsli`(4054)、`Fused/FNB_CT2D_ADD.hlsli`(1264)、`Fused/CNB_CT2D.hlsli`(293)、`Fused/FusedConv2D_k2s2b_QuantizedOutput.hlsli`(1037)、`Fused/FusedConvTranspose2D_k2s2b_Add*.hlsli`、`Fused/FusedAdd_QuantizedOutput.hlsli`、`Fused/FusedConv2D_k1b_Relu.hlsli`
- 权重在 HLSL 中内嵌为 `static const uint embedded_..._dwords[N]`（int8 量化权重，对应 `QuantizedTensor4i8_NHWC`，带 per-tensor scale 如 0.00574…；bias 为 `Tensor1h`/fp16，`bias_dwords[8]`=16 个 fp16）。量化权重名含 `..._weight_quant_export_handler_QuantizeLinear_output_0`。
- 融合块参数示例 pass1 `ConvNextBlock(29.098199, 0.034366, 46.476467, 0.021516, ...)`：两对互为倒数（29.098≈1/0.034366, 46.476≈1/0.021516），即 (1/scale, scale) 形式的输入/输出量化尺度（细节待核对 .hlsli）。
- 计算语义（预期）：int8×int8 → int32 累加 + fp16 bias → 乘 s_a*s_w → ReLU → 量化到 int8（clamp + 舍入）。TOSA 对应：conv2d int8→i32 + bias i32（按 s_a*s_w 折算）+ rescale（multiplier/shift，per-tensor 或 per-channel）+ clamp（[0,255]/[-128,127]）；fused block 拆成多个 TOSA 算子。
- 输入/输出接口：`buffer_NHWC_inputs`(t0)/`buffer_fused_quantized_NHWC_output`(u0)，中间 pass 通过 ScratchBuffer 与 buffer 交换；模型输入输入可能是 fp16 7 通道（由 prepass/前处理给出，量化在 pass0 内做）。输出为 int8 8 通道。

## 待确认 / 下一步
- web-intel 产出 `tools/fsr4/`（per-pass JSON + 权重抽取 + numpy 参考）；lead 的 TOSA 生成器以此为准。
- 每个融合算子的精确量化算术（relu 前后 scale、残差 add 的 zero point、rounding）需读 .hlsli 或由参考实现反推。
- `FasterNetBlock` 的 partial conv 通道切分（16/32/48/64 的具体 slice）需从 call 参数与 .hlsli 确定。
