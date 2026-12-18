# FSR4 4.0.2 INT8 前端模型提取笔记（fsr4-frontend）

- 生成日期：2026-12-16；作者：web-intel（共享任务 fsr4-model）
- 模型来源：`artifacts/web/fsr4/fsr4-sdk-2.0.0/Kits/FidelityFX/upscalers/fsr4/internal/shaders/fsr4_model_v07_i8_balanced/{passes_1080.hlsl,pre.hlsl,post.hlsl,initializers.bin}`（AMD FidelityFX SDK 2.0.0，MIT，commit a525cb7）
- 固定变体：`fsr4_model_v07_i8_balanced` + 1080p（`--variant` 可选 i8_quality 等 6 个预设；拓扑相同、权重与 scale 不同）。
- 产出：`tools/fsr4/parse_hlsl.py`、`tools/fsr4/fsr4_model.json`（= `model.json`）、`tools/fsr4/weights/*.bin`（78 个权重/偏置 + `manifest.json`）、`tools/fsr4/extract_weights.py`、`tools/fsr4/fsr4_ref.py`、参考输出 `tools/fsr4/tests/*.npz`。

## 1. 输入/输出语义（pre/post 阶段）

模型只覆盖 14 个 ML pass（`fsr4_model_v07_i8_*` 的 prepass + pass1..12 + postpass 的卷积/转置卷积部分）。输入归一化/历史帧采样在 `pre.hlsl + pre_common.hlsli`，模型滤波器应用/输出合成在 `post.hlsl + post_common.hlsli`，均不属于 ML 图，仅决定张量含义：

- **输入 7 通道**（1080p 时为 1920×1080×7 fp16，通道维含 1 个零填充到 8 存储）：
  - ch0 = `MODEL_COLOR_NORMALIZE(Y_current) = 2*Y-1`，Y 来自 `RGBtoYCbCr(upsample_input)` 的亮度（Ka=0.2126, Kb=0.7152, Kc=0.0722）
  - ch1 = `MODEL_COLOR_NORMALIZE(Y_history)`
  - ch2 = `color_distance = sqrt((Cb_cur-Cb_hist)^2 + (Cr_cur-Cr_hist)^2 + 1e-6)`（Cb=(B-Y)/1.8556，Cr=(R-Y)/1.5748）
  - ch3..ch6 = `MODEL_RFM_NORMALIZE(recurrent[0..3]) = 2*rec-1`（recurrent 是上一帧输出的后 4 通道）
  - 参考：`include/gpu/fsr4/ffx_fsr4_upscale_resources.h:46-66` 定义两个 normalize 宏为 `2x-1`；`mlsr_optimized_includes.hlsli` 内含 `RGBtoYCbCr` 与 mu-law 采样等。上一帧历史默认是当前帧（reset 时）：`history = reset ? upscale_input.rgb : history`，`history = temporal_sample_weight*upscale_input.rgb + (1-tsw)*history`（默认 tsw=1）。
- **输出 8 通道 fp16**（1920×1080×8，p13 的 `buffer_fused_quantized_NHWC_output`）：ch0..3 = 模型滤波器参数（`model_color` 通道经 `apply_model_filter` 修正历史/颜色），ch4..7 = 新 recurrent 状态。fp16 输出并非最终 RGB，最终 RGB 在 `post_common.hlsli` 的 `apply_model_filter`/mu-law 之后合成。
- `*_post` pass 和 `ScratchBuffer` 中的 scatter 只做数据重排（无算术）；本前端按逻辑图忽略，仅记录每 pass 的 scratch 偏移（见 `model.json` 的 `scratch_map` 与 `output.scratch_offset`）。

## 2. 拓扑（14 pass；权重数 39，偏置数 39，共 78 tensor，与 RE 4.1.0 的 78 一致）

```
input 7ch fp16 1920×1080 (pre 阶段产出)
  p0  Conv2D_k2s2b fp16    7→16, 2x2 s2          → 960×540×16 int8   (encoder1/Downscale)
  p1  ConvNextBlock        16→16 dense 3x3       → 960×540×16 int8   (encoder2/RB0)
  p2  ConvNextBlock        16→16                  → 960×540×16 int8   (encoder2/RB1)
  p3  FusedConv2D_k2s2b    16→32, 2x2 s2          → 480×270×32 int8   (encoder2/Downscale, 分组输出)
  p4  FasterNetBlock<32,1> 32→32 partial3x3+copy  → 480×270×32 int8   (encoder3/RB0)
  p5  FasterNetBlock<32,1> 32→32                  → 480×270×32 int8   (encoder3/RB1；p9 的 skip 源)
  p6  FusedConv2D_k2s2b    32→64, 2x2 s2          → 240×135×64 int8   (encoder3/Downscale)
  p7  FasterNetBlock<64,2> 64→64                  → 240×135×64 int8   (bottleneck/RB0)
  p8  FasterNetBlock<64,2> 64→64                  → 240×135×64 int8   (bottleneck/RB1)
  p9  FNB_CT2D_ADD<64,2>   64→32 CT2D 2x+s kip(p5) → 480×270×32 int8   (bottleneck/RB2 + Upscale + Add)
  p10 FasterNetBlock<32,1> 32→32                  → 480×270×32 int8   (decoder3/RB1)
  p11 FNB_CT2D_ADD<32,1>   32→16 CT2D 2x+skip(p2) → 960×540×16 int8   (decoder3/RB2 + Upscale + Add)
  p12 ConvNextBlock        16→16                  → 960×540×16 int8   (decoder2/RB1)
  p13 CNB_CT2D<8>          16→8  CT2D 2x fp16     → 1920×1080×8 fp16  (decoder2/RB2 + Upscale)
```

跳跃连接：p9 加 p5 输出（32ch@480×270），p11 加 p2 输出（16ch@960×540），均在 FNB_CT2D_ADD 的 CT2D 上采样到输出分辨率之后、fp32 残差加、单次量化。

## 3. Pass 总表（i8_balanced, 1080p）

| pass | role | HLSL op | 输入 (W×H×C) | 输出 (W×H×C) | 输出 scales | 输入来源/scale | 备注 |
|---|---|---|---|---|---|---|---|
| 0 | prepass | `encoder1.DownscaleStridedConv2x2` | 1920×1080×7 | 960×540×16 | [0.0124752] | 外部输入 | fp16 输入/权重/偏置，fp32 累加→int8 量化 |
| 1 | main | `encoder2.ResidualBlock_0` | 960×540×16 [0.0124752] | 960×540×16 | [0.0343664, 0.0215163, 0.0243051] | p0 |  |
| 2 | main | `encoder2.ResidualBlock_1` | 960×540×16 [0.0243051] | 960×540×16 | [0.0394701, 0.0215163, 0.0214481] | p1 |  |
| 3 | main | `encoder2.DownscaleStridedConv2x2` | 960×540×16 [0.0214481] | 480×270×32 | [0.0158696, 0.0164043] | p2 |  |
| 4 | main | `encoder3.ResidualBlock_0` | 480×270×32 g=[0.0158696, 0.0164043] | 480×270×32 | [0.0164043, 0.0150834, 0.0159745, 0.0196904] | p3 |  |
| 5 | main | `encoder3.ResidualBlock_1` | 480×270×32 g=[0.0159745, 0.0196904] | 480×270×32 | [0.0196904, 0.0128691, 0.0172544] | p4 |  |
| 6 | main | `encoder3.DownscaleStridedConv2x2` | 480×270×32 [0.0172544] | 240×135×64 | [0.0174953, 0.025648] | p5 |  |
| 7 | main | `bottleneck.ResidualBlock_0` | 240×135×64 g=[0.0174953, 0.025648] | 240×135×64 | [0.025648, 0.0207437, 0.0175865, 0.0318092] | p6 |  |
| 8 | main | `bottleneck.ResidualBlock_1` | 240×135×64 g=[0.0175865, 0.0318092] | 240×135×64 | [0.0318092, 0.0215701, 0.0209899, 0.0331357] | p7 |  |
| 9 | main | `bottleneck.ResidualBlock_2 + bottleneck.UpscaleConvTranspose2x2` | 240×135×64 g=[0.0209899, 0.0331357]; 480×270×32 [0.0172544] | 480×270×32 | [0.0331357, 0.0249922, 0.0268553, 0.0213525, 0.0289553] | p8,skip:5 | skip=p5 ×0.0172544 |
| 10 | main | `decoder3.ResidualBlock_1` | 480×270×32 g=[0.0213525, 0.0289553] | 480×270×32 | [0.0289553, 0.0210744, 0.0204279, 0.0275748] | p9 |  |
| 11 | main | `decoder3.ResidualBlock_2 + decoder3.UpscaleConvTranspose2x2` | 480×270×32 g=[0.0204279, 0.0275748]; 960×540×16 [0.0214481] | 960×540×16 | [0.0275748, 0.0257886, 0.0263222, 0.0243642] | p10,skip:2 | skip=p2 ×0.0214481 |
| 12 | main | `decoder2.ResidualBlock_1` | 960×540×16 [0.0243642] | 960×540×16 | [0.028098, 0.0382796, 0.0331712] | p11 |  |
| 13 | post | `decoder2.ResidualBlock_2 + decoder2.UpscaleConvTranspose2x2` | 960×540×16 [0.0331712] | 1920×1080×8 | [0.0643052, 0.0534757, 0.129265] | p12 | 最终 fp16 输出；CT2D 输出按 fp16 舍入+bias fp16 加 |

注：输出 `scale` 为 None 表示该张量是多组 scale 的“分组输出”（p3/p4/p7/p8/p9 等），由消费者 `inputs[].scale_grouped` 携带；`model.json` 中每层的 `out_scale_grouped` 与 `out_channel_group_split=2` 给出前/后半通道的 scale。

### 3.1 各 pass 标量（HLSL 模板参数；`model.json` → `passes[i].scalars`）
| pass | op | scalars |
|---|---|---|
| 1 | encoder2.ResidualBlock_0 | rcprOutputScale0=29.0982, inputScale1=0.0343664, rcprOutputScale1=46.4765, inputScale2=0.0215163 |
| 2 | encoder2.ResidualBlock_1 | rcprOutputScale0=25.3356, inputScale1=0.0394701, rcprOutputScale1=46.4763, inputScale2=0.0215163 |
| 3 | encoder2.DownscaleStridedConv2x2 | quantOutputScale0=0.0158696, quantOutputScale1=0.0164043 |
| 4 | encoder3.ResidualBlock_0 | quantScale0=0.0158696, quantScale1=0.0164043, activationScaleFactor=0.0150834, quantOutputScale0=0.0159745, quantOutputScale1=0.0196904 |
| 5 | encoder3.ResidualBlock_1 | quantScale0=0.0159745, quantScale1=0.0196904, activationScaleFactor=0.0128691 |
| 6 | encoder3.DownscaleStridedConv2x2 | quantOutputScale0=0.0174953, quantOutputScale1=0.025648 |
| 7 | bottleneck.ResidualBlock_0 | quantScale0=0.0174953, quantScale1=0.025648, activationScaleFactor=0.0207437, quantOutputScale0=0.0175865, quantOutputScale1=0.0318092 |
| 8 | bottleneck.ResidualBlock_1 | quantScale0=0.0175865, quantScale1=0.0318092, activationScaleFactor=0.0215701, quantOutputScale0=0.0209899, quantOutputScale1=0.0331357 |
| 9 | bottleneck.ResidualBlock_2 + bottleneck.UpscaleConvTranspose2x2 | quantScale0=0.0209899, quantScale1=0.0331357, activationScaleFactor=0.0249922, fnbOutputScale=0.0268553, quantOutputScale0=0.0213525, quantOutputScale1=0.0289553 |
| 10 | decoder3.ResidualBlock_1 | quantScale0=0.0213525, quantScale1=0.0289553, activationScaleFactor=0.0210744, quantOutputScale0=0.0204279, quantOutputScale1=0.0275748 |
| 11 | decoder3.ResidualBlock_2 + decoder3.UpscaleConvTranspose2x2 | quantScale0=0.0204279, quantScale1=0.0275748, activationScaleFactor=0.0257886, fnbOutputScale=0.0263222 |
| 12 | decoder2.ResidualBlock_1 | rcprOutputScale0=35.5897, inputScale1=0.028098, rcprOutputScale1=26.1236, inputScale2=0.0382796 |
| 13 | decoder2.ResidualBlock_2 + decoder2.UpscaleConvTranspose2x2 | rcprOutputScale0=15.5508, inputScale1=0.0643052, rcprOutputScale1=18.7001, inputScale2=0.0534757, cnbOutputScale=0.129265 |

## 4. 逐层表（逻辑 shape、权重、偏置、scale、TOSA 字段）

权重文件在 `tools/fsr4/weights/`，偏置 `*_bias.bin`（fp16 little-endian）。`raw_shape` 是 HLSL 原始逻辑维（`raw_axes` 给出顺序）；`memory` 是以字节步长验证的物理内存序；`TOSA` 为 `model.json` 里附加的 `tosa_op/tosa_layout/tosa_shape/tosa_reorder` 字段。p0 的权重是 fp16、未量化（无 scale）；其余为 int8 权重 + per-tensor scale。

| pass.L | op | shape in→out (W×H×C) | 关键参数 | 权重 (file; scale; raw_shape; memory→TOSA) | bias | out scale(s) | 备注 |
|---|---|---|---|---|---|---|---|
| p0.L0 | conv2d | 7×1080×1920→16×540×960 | kernel=[2, 2]; stride=[2, 2]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=7; out_channels=16 | weights/p00_weights.bin; fp16 未量化(无 scale); raw=[2, 2, 7, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [16, 2, 2, 7] | weights/p00_bias.bin (float16) | [0.0124752] |  |
| p1.L0 | conv2d | 16×540×960→16×540×960 | kernel=[3, 3]; stride=[1, 1]; padding=[1, 1]; dilation=[1, 1]; groups=1; in_channels=16; out_channels=16 | weights/p01_dw_weight.bin; s=0.00574465; raw=[3, 3, 16, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [16, 3, 3, 16] | weights/p01_dw_bias.bin (float16) | [0.0343664] | dense 3x3 conv (groups=1, all cin input channels) -> quant q1; 0-pad |
| p1.L1 | conv2d | 16×540×960→32×540×960 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=16; out_channels=32; act=relu clamp=ReluClampS8 -> clamp(.,0,127) | weights/p01_pw_expand_weight.bin; s=0.00562409; raw=[1, 1, 16, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [32, 1, 1, 16] | weights/p01_pw_expand_bias.bin (float16) | [0.0215163] | 1x1 expand -> ReLU -> q2 |
| p1.L2 | conv2d | 32×540×960→16×540×960 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=32; out_channels=16 | weights/p01_pw_contract_weight.bin; s=0.00561761; raw=[1, 1, 32, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [16, 1, 1, 32] | weights/p01_pw_contract_bias.bin (float16) | [0.0243051] | residual([0, 16]:0.0124752); 1x1 contract + residual -> out quant |
| p2.L0 | conv2d | 16×540×960→16×540×960 | kernel=[3, 3]; stride=[1, 1]; padding=[1, 1]; dilation=[1, 1]; groups=1; in_channels=16; out_channels=16 | weights/p02_dw_weight.bin; s=0.0054813; raw=[3, 3, 16, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [16, 3, 3, 16] | weights/p02_dw_bias.bin (float16) | [0.0394701] | dense 3x3 conv (groups=1, all cin input channels) -> quant q1; 0-pad |
| p2.L1 | conv2d | 16×540×960→32×540×960 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=16; out_channels=32; act=relu clamp=ReluClampS8 -> clamp(.,0,127) | weights/p02_pw_expand_weight.bin; s=0.00553985; raw=[1, 1, 16, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [32, 1, 1, 16] | weights/p02_pw_expand_bias.bin (float16) | [0.0215163] | 1x1 expand -> ReLU -> q2 |
| p2.L2 | conv2d | 32×540×960→16×540×960 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=32; out_channels=16 | weights/p02_pw_contract_weight.bin; s=0.00554704; raw=[1, 1, 32, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [16, 1, 1, 32] | weights/p02_pw_contract_bias.bin (float16) | [0.0214481] | residual([0, 16]:0.0243051); 1x1 contract + residual -> out quant |
| p3.L0 | conv2d | 16×540×960→32×270×480 | kernel=[2, 2]; stride=[2, 2]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=16; out_channels=32 | weights/p03_weights.bin; s=0.00334397; raw=[2, 2, 16, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [32, 2, 2, 16] | weights/p03_bias.bin (float16) | [0.0158696, 0.0164043] | 2x2 stride2 FusedConv2D with quantized (grouped) output |
| p4.L0 | grouped_partial_conv | 32×270×480→16×270×480 | kernel=[3, 3]; stride=[1, 1]; padding=[1, 1]; dilation=[1, 1]; groups=1; group_channels=16; in_channels=32; out_channels=16; input_channels_convolved=16 | weights/p04_partial_conv_weight.bin; s=0.00632144; raw=[3, 3, 16, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] per group [16, 3, 3, 16] | weights/p04_partial_conv_bias.bin (float16) | [0.0164043] | copy=[16, 32]@0.0164043; groups_in=[[0, 16]]; grouped partial conv (FasterNetBlock front) |
| p4.L1 | conv2d | 32×270×480→64×270×480 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=32; out_channels=64; act=relu clamp=ReluClampS8 -> clamp(.,0,127) | weights/p04_pw_expand_weight.bin; s=0.00509568; raw=[1, 1, 32, 64]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [64, 1, 1, 32] | weights/p04_pw_expand_bias.bin (float16) | [0.0150834] | expand_in={'from_partial_conv_output': [0, 16], 'from_raw_input_copy': [16, 32], 'all_at_scale': 0.016404252499341965, 'note': 'expand reads concat(partial_conv_out[0:half] @ q1, raw_input[half:nf] @ q1)'}; 1x1 expand + ReLU -> activationScaleFactor |
| p4.L2 | conv2d | 64×270×480→32×270×480 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=64; out_channels=32 | weights/p04_pw_contract_weight.bin; s=0.00506478; raw=[1, 1, 64, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [32, 1, 1, 64] | weights/p04_pw_contract_bias.bin (float16) | [0.0159745, 0.0196904] | residual([0, 16]:0.0158696,[16, 32]:0.0164043); 1x1 contract + grouped residual -> grouped out quant |
| p5.L0 | grouped_partial_conv | 32×270×480→16×270×480 | kernel=[3, 3]; stride=[1, 1]; padding=[1, 1]; dilation=[1, 1]; groups=1; group_channels=16; in_channels=32; out_channels=16; input_channels_convolved=16 | weights/p05_partial_conv_weight.bin; s=0.00438001; raw=[3, 3, 16, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] per group [16, 3, 3, 16] | weights/p05_partial_conv_bias.bin (float16) | [0.0196904] | copy=[16, 32]@0.0196904; groups_in=[[0, 16]]; grouped partial conv (FasterNetBlock front) |
| p5.L1 | conv2d | 32×270×480→64×270×480 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=32; out_channels=64; act=relu clamp=ReluClampS8 -> clamp(.,0,127) | weights/p05_pw_expand_weight.bin; s=0.00403816; raw=[1, 1, 32, 64]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [64, 1, 1, 32] | weights/p05_pw_expand_bias.bin (float16) | [0.0128691] | expand_in={'from_partial_conv_output': [0, 16], 'from_raw_input_copy': [16, 32], 'all_at_scale': 0.019690383225679398, 'note': 'expand reads concat(partial_conv_out[0:half] @ q1, raw_input[half:nf] @ q1)'}; 1x1 expand + ReLU -> activationScaleFactor |
| p5.L2 | conv2d | 64×270×480→32×270×480 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=64; out_channels=32 | weights/p05_pw_contract_weight.bin; s=0.00403457; raw=[1, 1, 64, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [32, 1, 1, 64] | weights/p05_pw_contract_bias.bin (float16) | [0.0172544] | residual([0, 16]:0.0159745,[16, 32]:0.0196904); 1x1 contract + grouped residual -> grouped out quant |
| p6.L0 | conv2d | 32×270×480→64×135×240 | kernel=[2, 2]; stride=[2, 2]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=32; out_channels=64 | weights/p06_weights.bin; s=0.00334841; raw=[2, 2, 32, 64]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [64, 2, 2, 32] | weights/p06_bias.bin (float16) | [0.0174953, 0.025648] | 2x2 stride2 FusedConv2D with quantized (grouped) output |
| p7.L0 | grouped_partial_conv | 64×135×240→32×135×240 | kernel=[3, 3]; stride=[1, 1]; padding=[1, 1]; dilation=[1, 1]; groups=2; group_channels=16; in_channels=64; out_channels=32; input_channels_convolved=32 | weights/p07_partial_conv_weight.bin; s=0.00417903; raw=[3, 3, 16, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA 2 x tosa.conv2d (groups=2) + concat outputs [CO,KH,KW,CI] per group [16, 3, 3, 16] | weights/p07_partial_conv_bias.bin (float16) | [0.025648] | copy=[32, 64]@0.025648; groups_in=[[0, 16], [16, 32]]; grouped partial conv (FasterNetBlock front) |
| p7.L1 | conv2d | 64×135×240→128×135×240 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=64; out_channels=128; act=relu clamp=ReluClampS8 -> clamp(.,0,127) | weights/p07_pw_expand_weight.bin; s=0.0065139; raw=[1, 1, 64, 128]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [128, 1, 1, 64] | weights/p07_pw_expand_bias.bin (float16) | [0.0207437] | expand_in={'from_partial_conv_output': [0, 32], 'from_raw_input_copy': [32, 64], 'all_at_scale': 0.025647982954978943, 'note': 'expand reads concat(partial_conv_out[0:half] @ q1, raw_input[half:nf] @ q1)'}; 1x1 expand + ReLU -> activationScaleFactor |
| p7.L2 | conv2d | 128×135×240→64×135×240 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=128; out_channels=64 | weights/p07_pw_contract_weight.bin; s=0.00650834; raw=[1, 1, 128, 64]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [64, 1, 1, 128] | weights/p07_pw_contract_bias.bin (float16) | [0.0175865, 0.0318092] | residual([0, 32]:0.0174953,[32, 64]:0.025648); 1x1 contract + grouped residual -> grouped out quant |
| p8.L0 | grouped_partial_conv | 64×135×240→32×135×240 | kernel=[3, 3]; stride=[1, 1]; padding=[1, 1]; dilation=[1, 1]; groups=2; group_channels=16; in_channels=64; out_channels=32; input_channels_convolved=32 | weights/p08_partial_conv_weight.bin; s=0.00309213; raw=[3, 3, 16, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA 2 x tosa.conv2d (groups=2) + concat outputs [CO,KH,KW,CI] per group [16, 3, 3, 16] | weights/p08_partial_conv_bias.bin (float16) | [0.0318092] | copy=[32, 64]@0.0318092; groups_in=[[0, 16], [16, 32]]; grouped partial conv (FasterNetBlock front) |
| p8.L1 | conv2d | 64×135×240→128×135×240 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=64; out_channels=128; act=relu clamp=ReluClampS8 -> clamp(.,0,127) | weights/p08_pw_expand_weight.bin; s=0.00555876; raw=[1, 1, 64, 128]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [128, 1, 1, 64] | weights/p08_pw_expand_bias.bin (float16) | [0.0215701] | expand_in={'from_partial_conv_output': [0, 32], 'from_raw_input_copy': [32, 64], 'all_at_scale': 0.03180921450257301, 'note': 'expand reads concat(partial_conv_out[0:half] @ q1, raw_input[half:nf] @ q1)'}; 1x1 expand + ReLU -> activationScaleFactor |
| p8.L2 | conv2d | 128×135×240→64×135×240 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=128; out_channels=64 | weights/p08_pw_contract_weight.bin; s=0.0055318; raw=[1, 1, 128, 64]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [64, 1, 1, 128] | weights/p08_pw_contract_bias.bin (float16) | [0.0209899, 0.0331357] | residual([0, 32]:0.0175865,[32, 64]:0.0318092); 1x1 contract + grouped residual -> grouped out quant |
| p9.L0 | grouped_partial_conv | 64×135×240→32×135×240 | kernel=[3, 3]; stride=[1, 1]; padding=[1, 1]; dilation=[1, 1]; groups=2; group_channels=16; in_channels=64; out_channels=32; input_channels_convolved=32 | weights/p09_partial_conv_weight.bin; s=0.00361391; raw=[3, 3, 16, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA 2 x tosa.conv2d (groups=2) + concat outputs [CO,KH,KW,CI] per group [16, 3, 3, 16] | weights/p09_partial_conv_bias.bin (float16) | [0.0331357] | copy=[32, 64]@0.0331357; groups_in=[[0, 16], [16, 32]]; grouped partial conv (FNB head) |
| p9.L1 | conv2d | 64×135×240→128×135×240 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=64; out_channels=128; act=relu clamp=ReluClampS8 -> clamp(.,0,127) | weights/p09_pw_expand_weight.bin; s=0.00667625; raw=[1, 1, 64, 128]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [128, 1, 1, 64] | weights/p09_pw_expand_bias.bin (float16) | [0.0249922] | expand_in={'from_partial_conv_output': [0, 32], 'from_raw_input_copy': [32, 64], 'all_at_scale': 0.03313566371798515, 'note': 'expand reads concat(partial_conv_out[0:half] @ q1, raw_input[half:nf] @ q1)'}; 1x1 expand + ReLU -> activationScaleFactor |
| p9.L2 | conv2d | 128×135×240→64×135×240 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=128; out_channels=64 | weights/p09_pw_contract_weight.bin; s=0.00669506; raw=[1, 1, 128, 64]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [64, 1, 1, 128] | weights/p09_pw_contract_bias.bin (float16) | [0.0268553] | residual([0, 32]:0.0209899,[32, 64]:0.0331357); 1x1 contract + residual -> fnbOutputScale |
| p9.L3 | conv2d_transpose | 64×135×240→32×270×480 | kernel=[2, 2]; stride=[2, 2]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=64; out_channels=32 | weights/p09_ct2d_weight.bin; s=0.00280176; raw=[2, 2, 32, 64]; [ky][kx][cout][cin] (verified from byte_strides); TOSA tosa.transpose_conv2d [CO,KH,KW,CI] [32, 2, 2, 64]; reorder [2, 0, 1, 3]; 4-phase 1x1 | weights/p09_ct2d_bias.bin (float16) | [0.0213525, 0.0289553] | skip=p5@0.0172544; weff=fnbOutputScale * ct2d_weight.quantizationScale |
| p10.L0 | grouped_partial_conv | 32×270×480→16×270×480 | kernel=[3, 3]; stride=[1, 1]; padding=[1, 1]; dilation=[1, 1]; groups=1; group_channels=16; in_channels=32; out_channels=16; input_channels_convolved=16 | weights/p10_partial_conv_weight.bin; s=0.00703102; raw=[3, 3, 16, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] per group [16, 3, 3, 16] | weights/p10_partial_conv_bias.bin (float16) | [0.0289553] | copy=[16, 32]@0.0289553; groups_in=[[0, 16]]; grouped partial conv (FasterNetBlock front) |
| p10.L1 | conv2d | 32×270×480→64×270×480 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=32; out_channels=64; act=relu clamp=ReluClampS8 -> clamp(.,0,127) | weights/p10_pw_expand_weight.bin; s=0.00432277; raw=[1, 1, 32, 64]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [64, 1, 1, 32] | weights/p10_pw_expand_bias.bin (float16) | [0.0210744] | expand_in={'from_partial_conv_output': [0, 16], 'from_raw_input_copy': [16, 32], 'all_at_scale': 0.028955304995179176, 'note': 'expand reads concat(partial_conv_out[0:half] @ q1, raw_input[half:nf] @ q1)'}; 1x1 expand + ReLU -> activationScaleFactor |
| p10.L2 | conv2d | 64×270×480→32×270×480 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=64; out_channels=32 | weights/p10_pw_contract_weight.bin; s=0.00428832; raw=[1, 1, 64, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [32, 1, 1, 64] | weights/p10_pw_contract_bias.bin (float16) | [0.0204279, 0.0275748] | residual([0, 16]:0.0213525,[16, 32]:0.0289553); 1x1 contract + grouped residual -> grouped out quant |
| p11.L0 | grouped_partial_conv | 32×270×480→16×270×480 | kernel=[3, 3]; stride=[1, 1]; padding=[1, 1]; dilation=[1, 1]; groups=1; group_channels=16; in_channels=32; out_channels=16; input_channels_convolved=16 | weights/p11_partial_conv_weight.bin; s=0.00571497; raw=[3, 3, 16, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] per group [16, 3, 3, 16] | weights/p11_partial_conv_bias.bin (float16) | [0.0275748] | copy=[16, 32]@0.0275748; groups_in=[[0, 16]]; grouped partial conv (FNB head) |
| p11.L1 | conv2d | 32×270×480→64×270×480 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=32; out_channels=64; act=relu clamp=ReluClampS8 -> clamp(.,0,127) | weights/p11_pw_expand_weight.bin; s=0.00474813; raw=[1, 1, 32, 64]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [64, 1, 1, 32] | weights/p11_pw_expand_bias.bin (float16) | [0.0257886] | expand_in={'from_partial_conv_output': [0, 16], 'from_raw_input_copy': [16, 32], 'all_at_scale': 0.027574772015213966, 'note': 'expand reads concat(partial_conv_out[0:half] @ q1, raw_input[half:nf] @ q1)'}; 1x1 expand + ReLU -> activationScaleFactor |
| p11.L2 | conv2d | 64×270×480→32×270×480 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=64; out_channels=32 | weights/p11_pw_contract_weight.bin; s=0.00477803; raw=[1, 1, 64, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [32, 1, 1, 64] | weights/p11_pw_contract_bias.bin (float16) | [0.0263222] | residual([0, 16]:0.0204279,[16, 32]:0.0275748); 1x1 contract + residual -> fnbOutputScale |
| p11.L3 | conv2d_transpose | 32×270×480→16×540×960 | kernel=[2, 2]; stride=[2, 2]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=32; out_channels=16 | weights/p11_ct2d_weight.bin; s=0.00284823; raw=[2, 2, 16, 32]; [ky][kx][cout][cin] (verified from byte_strides); TOSA tosa.transpose_conv2d [CO,KH,KW,CI] [16, 2, 2, 32]; reorder [2, 0, 1, 3]; 4-phase 1x1 | weights/p11_ct2d_bias.bin (float16) | [0.0243642] | skip=p2@0.0214481; weff=fnbOutputScale * ct2d_weight.quantizationScale |
| p12.L0 | conv2d | 16×540×960→16×540×960 | kernel=[3, 3]; stride=[1, 1]; padding=[1, 1]; dilation=[1, 1]; groups=1; in_channels=16; out_channels=16 | weights/p12_dw_weight.bin; s=0.00524406; raw=[3, 3, 16, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [16, 3, 3, 16] | weights/p12_dw_bias.bin (float16) | [0.028098] | dense 3x3 conv (groups=1, all cin input channels) -> quant q1; 0-pad |
| p12.L1 | conv2d | 16×540×960→32×540×960 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=16; out_channels=32; act=relu clamp=ReluClampS8 -> clamp(.,0,127) | weights/p12_pw_expand_weight.bin; s=0.00518411; raw=[1, 1, 16, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [32, 1, 1, 16] | weights/p12_pw_expand_bias.bin (float16) | [0.0382796] | 1x1 expand -> ReLU -> q2 |
| p12.L2 | conv2d | 32×540×960→16×540×960 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=32; out_channels=16 | weights/p12_pw_contract_weight.bin; s=0.00521049; raw=[1, 1, 32, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [16, 1, 1, 32] | weights/p12_pw_contract_bias.bin (float16) | [0.0331712] | residual([0, 16]:0.0243642); 1x1 contract + residual -> out quant |
| p13.L0 | conv2d | 16×540×960→16×540×960 | kernel=[3, 3]; stride=[1, 1]; padding=[1, 1]; dilation=[1, 1]; groups=1; in_channels=16; out_channels=16 | weights/p13_dw_weight.bin; s=0.00718105; raw=[3, 3, 16, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [16, 3, 3, 16] | weights/p13_dw_bias.bin (float16) | [0.0643052] | CNB dense 3x3 (groups=1) |
| p13.L1 | conv2d | 16×540×960→32×540×960 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=16; out_channels=32; act=relu clamp=ReluClampS8 -> clamp(.,0,127) | weights/p13_pw_expand_weight.bin; s=0.00697381; raw=[1, 1, 16, 32]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [32, 1, 1, 16] | weights/p13_pw_expand_bias.bin (float16) | [0.0534757] | CNB 1x1 expand + ReLU |
| p13.L2 | conv2d | 32×540×960→16×540×960 | kernel=[1, 1]; stride=[1, 1]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=32; out_channels=16 | weights/p13_pw_contract_weight.bin; s=0.0070379; raw=[1, 1, 32, 16]; [cout][ky][kx][cin_storage] (verified from byte_strides); TOSA tosa.conv2d [CO,KH,KW,CI] [16, 1, 1, 32] | weights/p13_pw_contract_bias.bin (float16) | [0.129265] | residual([0, 16]:0.0331712); CNB 1x1 contract + residual -> cnbOutputScale |
| p13.L3 | conv2d_transpose | 16×540×960→8×1080×1920 | kernel=[2, 2]; stride=[2, 2]; padding=[0, 0]; dilation=[1, 1]; groups=1; in_channels=16; out_channels=8 | weights/p13_ct2d_weight.bin; s=0.00706575; raw=[2, 2, 8, 16]; [ky][kx][cout][cin] (verified from byte_strides); TOSA tosa.transpose_conv2d [CO,KH,KW,CI] [8, 2, 2, 16]; reorder [2, 0, 1, 3]; 4-phase 1x1 | weights/p13_ct2d_bias.bin (float16) | [] | weff=cnbOutputScale * ct2d_weight.quantizationScale; CNB -> CT2D 2x upscale -> fp16 8ch |
## 5. 算子语义（与 HLSL 精确对照）

通用规则：
- 无零点（zero point 全为 0），int8 对称权重/激活，per-tensor scale（分组输出=按输出通道前/后半各一个 scale）。
- `round()` = round-half-to-even（TOSA::ROUND、NumPy `np.rint`）；int8 clamp 到 [-128,127]；ReLU 在量化后的 int8 上 clamp 到 [0,127]（先 round 再 clamp，HLSL `ReluClampS8`）。
- 激活/权重/偏置在算出每个输出元素时是 **fp32 累加 + fp32 偏置 + 一次舍入**；`quantScale` 常数在实际 HLSL 里以 `rcprOutputScale=1/scale` 的乘法形式出现（相同值）。
- **p0** `Conv2D_k2s2b`：输入 7ch fp16（存储 8ch，第 7 通道恒 0），权重 fp16 逻辑 (2,2,7,16) 存储 (2,2,8,16)，内存序 `[cout][ky][kx][cin8]`（byte strides 16,32,2,64 bytes）。`acc` 用 `dot2add(half2,half2,float)` 按 `ky=0..1, kx=0..1, 输入通道对 (0,1)(2,3)(4,5)(6,7)` 顺序 fp32 累加（第 8 通道权重为 0）；`round((acc + fp16_bias) * (1/output.quantizationScale))` clamp int8。无 padding、2×2 stride2。
- **ConvNextBlock**（p1/p2/p12，p13 前三层同）：
  1. `conv_dw`：**dense 3×3 卷积，groups=1，16→16**（不是 depthwise；HLSL `ConvNextBlock.hlsli:229-265` 对每个输出 f 遍历全部 16 个输入 c，4×`dot4add_i8packed`）。pad=1（zero padding，`ValidPosition` 检查）。`q1 = clamp(round(acc_int32*(in_scale*w0.scale) + bias0) * rcprOutputScale0))`，其中 `rcprOutputScale0 = 1/q1_scale`，`inputScale1 = q1_scale`（`model.json` 同时存 `rcprOutputScale0` 与 `inputScale1`）。int8。
  2. `conv_pw_expand`：1×1 dense 16→32（p13 同），bias1 + ReLU：`q2 = ReluClampS8(round((acc_int32*(q1_scale*w1.scale) + bias1) * rcprOutputScale1))`；`rcprOutputScale1=1/q2_scale`，`inputScale2=q2_scale`；ReLU 后为 int8 [0,127]。
  3. `conv_pw_contract`：1×1 dense 32→16，bias2 + 残差 `input_int8 * in_scale`（原始 pass 输入，非 q1！），`round((acc*(q2_scale*w2.scale) + bias2 + in_scale*input) * (1/out_scale))` clamp int8。残差加在 contract 的 conv 结果上、同一 fp32 舍入内。
- **FusedConv2D_k2s2b_QuantizedOutput**（p3/p6）：2×2 stride2 dense conv（无 padding），int32 acc，fp32：`round((acc*(in_scale*w.scale) + bias) * (1/quantFactor))`；`quantFactor` = `quantOutputScale0`（输出通道 [0,Cout/2)）或 `quantOutputScale1`（[Cout/2,Cout)）。`weights` 内存序同 p0 `[cout][ky][kx][cin]`，逻辑 (2,2,Cin,Cout)。
- **FasterNetBlock**（p4/p5/p7/p8/p10；5-scalar 或 3-scalar 变体）：输入通道分两半：ch[0,half) 用 `quantScale0`，ch[half,nf) 用 `quantScale1`。
  - `partial_conv`（grouped_partial_conv）：3×3 pad=1，分组：`groups=ng`（32/1: ng=1；64/2: ng=2），每组 16 输入→16 输出，`n_out = ng*16 = half`；只卷积输入通道 [0,half)（64/2 时 = [0,32)，32/1 时 = [0,16)）；组 g 的输入是 ch[16g,16g+16)。输出量化到 `quantScale1`：`clamp(round((acc*(quantScale0*w0.scale) + bias0) * (1/quantScale1)))`。bias0 是 fp16。
  - `mid`（`numFeatures` 通道，全部在 `quantScale1` 下）：ch[0,half) = partial_conv 输出（int8），ch[half,nf) = 原始输入 ch[half,nf) 直接拷贝（int8，scale 同为 quantScale1，无计算）。即 `copy_input_channels=[half,nf]`, `copy_scale=quantScale1`。
  - `pw_expand`：1×1 dense nf→cmid（32→64 或 64→128），输入 scale = quantScale1，bias1 + ReLU：`ReluClampS8(round((acc*(quantScale1*w1.scale) + bias1) * (1/activationScaleFactor)))`，输出 scale = `activationScaleFactor`。
  - `pw_contract`：1×1 dense cmid→nf，输入 scale = activationScaleFactor，bias2 + 残差（fp32）：残差源是**原始 stub 输入** ch：ch[0,half) 用 `quantScale0`，ch[half,nf) 用 `quantScale1`（即 `residual.channel_ranges`）。`round((acc*(activationScaleFactor*w2.scale) + bias2 + residual) * (1/out_scale))`；`out_scale` 对 5-scalar 输出为分组 `[quantOutputScale0, quantOutputScale1]`（ch[0,half) / [half,nf)），对 3-scalar 变体（p5）为单 scale `output.quantizationScale`。
- **FNB_CT2D_ADD**（p9/p11）：FNB 部分与 5-scalar FasterNetBlock 完全相同，但 FNB 输出不直接输出，而是量化到 `fnbOutputScale`（`round((acc_contract*(activationScaleFactor*w2.scale)+bias2+residual) * (1/fnbOutputScale))`，分组/单 scale 同 FNB 逻辑；`fnbOutputScale` 是 FNB 部分的输出量化 scale，与下一层 CT2D 的 `in_scale` 一致）。残差与前面公式的关系：残差在量化到 fnbOutputScale 之前相加（与 FNB 5-scalar 一样）。
  - `CT2D`（conv2d_transpose 2×2 stride2，无 padding、dilate=1）：输出 `out[2y+py, 2x+px, f] = Σ_c q_fnb[y,x,c] * (fnbOutputScale * w3.scale) * W[py,px,f,c] + bias3[f] + skip[2y+py,2x+px,f]*skip_scale`；权重内存序 `[ky][kx][cout][cin]`（HWCN；`raw_shape=[2,2,Cout,Cin]`），TOSA 重排到 `[CO,KH,KW,CI]`（axes [2,0,1,3]）；等价 4 个相位 1×1 卷积（`tosa_phase_decomposition`）。
  - 输出量化：p9 输出 64 通道分组为 `[quantOutputScale0 (ch0..31), quantOutputScale1 (ch32..63)]`，`round(result*(1/out_scale))` clamp int8；p11 输出 32 通道为单 `output.quantizationScale`。skip 源：p9 = p5（32ch@480×270，scale 0.017254404723644257），p11 = p2（16ch@960×540，scale 0.021448098123073578）。
- **CNB_CT2D**（p13）：前 3 层与 ConvNextBlock 相同（dense 3×3→expand+ReLU→contract+残差），但 contract 残差结果的量化 scale 为 `cnbOutputScale`（而非 `out_scale`）；然后 CT2D 2×2 stride2 转置卷积（权重 (2,2,8,16) HWCN）输出 **fp16**：
  `acc_int32`（int8×int8 点积累加）→ `fp32 = acc * (cnbOutputScale * w3.scale)` → **RNE 转 fp16**（`half4(...)`）→ 加 fp16 bias3（fp16 加法）→ 存 fp16。`-enable-16bit-types` 编译（`BuildFSR4UpscalerShaders.bat:24`），所以 half 是真 fp16。
  - 最终输出 8 通道 = 4 个 model filter 参数 + 4 个 recurrent 状态（顺序 ch0..3 / ch4..7）。

### 5.1 量化/反量化语义要点
- 所有权重 `scale` 为 per-tensor 浮点（positive）；HLSL 来源为 `QuantizedTensor4i8_NHWC`/`HWCN` 的 `.quantizationScale`；bias 全是 fp16、在 fp32 中相加（p13 CT2D 除外，为 fp16 加）。
- `model.json` 中 `quant`/`compute` 字段固定记录：`{"acc":"int32", "bias":"fp32", "round":"nearest-even", "clamp":"int8[-128,127]"}` 等，逐层相同。
- 无任何 per-channel 量化（除输出通道前后半分组 scale 外）；因此 TOSA emitter 需为每个 grouped 输出拆成两个独立 scale 的分支/重缩放。

## 6. TOSA 配方（供 emitter 参考）

| 层类型 | TOSA op | 权重布局/形状 | stride/pad/dilation/group | 输出 scale 处理 | 激活/残差 |
|---|---|---|---|---|---|
| p0 conv2d fp16 | `tosa.conv2d` fp16（acc fp32） | [CO,KH,KW,CI]=[16,2,2,7]（从 [cout][ky][kx][cin8] 去 pad 通道 7，重排） | s=2, pad=0, d=1, g=1 | int8：`clamp(round((y+bias)*(1/out_scale)))`（注意 HLSL 是 fp32 累加后一次舍入，见 open question） | 无 |
| CNB conv_dw | `tosa.conv2d` int8 | [16,3,3,16] | s=1, pad=1, d=1, g=1（dense！） | 分组 `RESCALE` 到 q1（bias0 加在 rescale 前 fp32） | 无 |
| CNB expand | `tosa.conv2d` int8 | [32,1,1,16] | s=1, pad=0, g=1 | rescale 到 activationScaleFactor，再 CLAMP [0,127]（int8 网格 ReLU） | ReLU（round 后 clamp） |
| CNB contract | `tosa.conv2d` int8 | [16,1,1,32] | s=1, pad=0, g=1 | rescale 到 out_scale（分组时拆两个分支） | 加残差 `input_int8*in_scale`（fp32 相加后单次舍入）；分两组 scale |
| FusedConv2D k2s2b | `tosa.conv2d` int8 | [CO,KH,KW,CI]，逻辑 (2,2,Cin,Cout) | s=2, pad=0, g=1 | 输出通道分半，两个 RESCALE（quantFactor0/1） | 无 |
| FNB partial_conv | ng 个 `tosa.conv2d` int8（groups=ng 或 ng 个独立 conv，8 位输入切片 [16g:16g+16]） | 每组 [16,3,3,16] | s=1, pad=1, g=1/组；或 `tosa.conv2d group_count=ng` 但输入只取 [0,half) | rescale 到 `quantScale1`（bias0 fp32） | 无 |
| FNB mid 拼接 | `tosa.concat` 或直接切片 | [0,half)=partial conv；[half,nf)=原始输入 int8（scale q1） | — | 无需 rescale（同在 q1） | — |
| FNB expand | `tosa.conv2d` int8 | [cmid,1,1,nf] | s=1,pad=0,g=1 | rescale 到 activationScaleFactor + CLAMP[0,127] | ReLU |
| FNB contract | `tosa.conv2d` int8 | [nf,1,1,cmid] | s=1,pad=0,g=1 | rescale 到 out_scale（分组→拆两支） | 加原始输入残差（ch[0,half)*q0, ch[half,nf)*q1），fp32 加后单次舍入 |
| FNB_CT2D_ADD ct2d | `tosa.transpose_conv2d` int8（或 4 相位 1×1 conv） | [CO,KH,KW,CI] 从 HWCN axes [2,0,1,3] | s=2, pad=0, g=1；或 1×1 per-phase | FNB 输出先量化到 fnbOutputScale 后作为 int8 输入；CT2D 结果加 skip（skip 自带 scale）后 rescale 到 out_scale（p9 分组/p11 单） | skip add（fp32，单次舍入） |
| CNB_CT2D ct2d | `tosa.transpose_conv2d` int8 → fp16 | [8,2,2,16] from HWCN | s=2, pad=0 | int32 acc → fp32 * (cnbOutputScale*w3.scale) → fp16（RNE）→ 加 fp16 bias；TOSA 用 CAST/MUL/CAST/ADD 表达 | 输出 fp16，无最终量化 |

重要提醒（TOSA 语义与 HLSL 的差异，需要 emitter 处理并测试）：
1. HLSL 中 bias（fp16）和残差都是 **fp32 加法参与单次 round**；TOSA int8 conv 的 bias 是 int32（需按 `bias/(in_scale*w_scale)` 折叠，或拆成 `RESCALE` 后再 ADD），折叠会引入最多 ~0.5 LSB 的舍入偏差。建议 emitter 用“RESCALE conv acc 到足够高位数 + int32 ADD bias + 再 RESCALE 到 int8”或直接接受近似并在 GPU 上对比。
2. 分组输出（p3/p4/p7/p8/p9）没有单一 per-tensor 输出 scale；TOSA int8 conv 的 output scale 是 per-tensor，需要把 conv 按输出通道分半拆成两个（或利用 TOSA 的 per-channel 支持，若目标后端支持）后 concat。
3. ReLU 是在 int8 量化网格上 `[0,127]`（round 之后、clamp 之前无其它运算），对应 TOSA `RESCALE` 后 `CLAMP(0,127)`（或 conv+rescale 后 `RELU` + `CAST`）。
4. p13 CT2D 输出的 fp16 舍入点：HLSL 是 `fp32乘→fp16→fp16+bias`，`fsr4_ref.py` 已按此实现（不是“全 fp32 最后转 fp16”）。
5. p0 的 `dot2add(half2,half2,float)` 累加精度按 fp32 处理（D3D dot2add 文档语义）；若 GPU 实际按 half 乘积中间舍入，需在实际设备上对照（见 §9）。

## 7. 与 RE 4.1.0 的对照

- RE 仓库 `artifacts/web/fsr4/fsr4-re-4.1.0/spec/tensor-map.json`（4.1.0，78 tensors，build 2026-03-20 commit abd3160，内部名 `fsr4_model_v07_fp8_no_scale`）与 4.0.2 i8 的**层数/pass 划分/权重名完全同构**：78 = 39 weights + 39 biases（我们 4.0.2 i8_balanced 的 manifest 也正好 39+39）。差异：4.1.0 权重量化为 FP8（uint8，e4m3），bias fp16，并在权重后附 444 个 fp16 的 `extra_fp16` 数据（tensor-map 里 `versions` 标注 4.1.0 与 4.0.2 的差异）；4.0.2 i8 为 int8 权重 + fp16 bias。
- 4.1.0 的 `static-layer-topology.json`：27 entrypoints = prepass + pass1..12 + postpass（每 main+post 一对）；`pipeline_spec.json`：30 passes、27 main loop、6 preset；`blocks` 划分：encoder1[0], encoder2[1,2,3], encoder3[4,5,6], bottleneck[7,8,9], decoder3[10,11], decoder2[12,13] —— 与我们的 pass→ONNX 路径对照一致。
- **4.1.0 文档把 encoder2/decoder2 的 3×3 称为 DepthwiseConv，但 HLSL 4.0.2 实测为 dense（groups=1）16→16**；FasterNet 的 partial conv 也不是 depthwise，而是每 16 通道一组的分组卷积（groups=ng）。原因可能是 RE 只静态读了权重形状/命名（`[3,3,16,16]` 的 ONNX `Conv` with group=16 会是 depthwise，但 HLSL 对 cin 全 16 求和的代码就是 dense 16→16；权重张量的 logicalSize.z=16 是全部输入通道）。以 HLSL/ref 为准；编译到 NPU/GPU 时如果按 RE 的 depthwise 会错。
- 4.1.0 文档的“无 skip”推断有误：实际 p9 加 p5、p11 加 p2（RE 静态分析也列为 `skip_pop_0/Add`，只是可能未计入）。

### 7.1 pass ↔ ONNX 路径 / deviation 对照（权重 source_name 前缀）

| pass | 4.1.0 block | 4.0.2 HLSL 权重前缀（manifest source_name） | 本层数 |
|---|---|---|---|
| 0 | encoder1 | DownscaleStridedConv2x2_downscale_conv_weight; DownscaleStridedConv2x2_downscale_conv_bias | 2 |
| 1 | encoder2 | ResidualBlock_0_body_conv_dw_weight_quant_export_handler_QuantizeLinear_output_0; ResidualBlock_0_body_conv_dw_bias; ResidualBlock_0_body_conv_pw_expand_weight_quant_expo | 6 |
| 2 | encoder2 | ResidualBlock_1_body_conv_dw_weight_quant_export_handler_QuantizeLinear_output_0; ResidualBlock_1_body_conv_dw_bias; ResidualBlock_1_body_conv_pw_expand_weight_quant_expo | 6 |
| 3 | encoder2 | DownscaleStridedConv2x2_downscale_conv_weight_quant_export_handler_QuantizeLinear_output_0; DownscaleStridedConv2x2_downscale_conv_bias | 2 |
| 4 | encoder3 | ResidualBlock_0_body_spatial_mixing_partial_conv_weight_quant_export_handler_QuantizeLinear_output_0; ResidualBlock_0_body_spatial_mixing_partial_conv_bias; ResidualBlock | 6 |
| 5 | encoder3 | ResidualBlock_1_body_spatial_mixing_partial_conv_weight_quant_export_handler_QuantizeLinear_output_0; ResidualBlock_1_body_spatial_mixing_partial_conv_bias; ResidualBlock | 6 |
| 6 | encoder3 | DownscaleStridedConv2x2_downscale_conv_weight_quant_export_handler_QuantizeLinear_output_0; DownscaleStridedConv2x2_downscale_conv_bias | 2 |
| 7 | bottleneck | ResidualBlock_0_body_spatial_mixing_partial_conv_weight_quant_export_handler_QuantizeLinear_output_0; ResidualBlock_0_body_spatial_mixing_partial_conv_bias; ResidualBlock | 6 |
| 8 | bottleneck | ResidualBlock_1_body_spatial_mixing_partial_conv_weight_quant_export_handler_QuantizeLinear_output_0; ResidualBlock_1_body_spatial_mixing_partial_conv_bias; ResidualBlock | 6 |
| 9 | bottleneck | ResidualBlock_2_body_spatial_mixing_partial_conv_weight_quant_export_handler_QuantizeLinear_output_0; ResidualBlock_2_body_spatial_mixing_partial_conv_bias; ResidualBlock | 8 |
| 10 | decoder3 | ResidualBlock_1_body_spatial_mixing_partial_conv_weight_quant_export_handler_QuantizeLinear_output_0; ResidualBlock_1_body_spatial_mixing_partial_conv_bias; ResidualBlock | 6 |
| 11 | decoder3 | ResidualBlock_2_body_spatial_mixing_partial_conv_weight_quant_export_handler_QuantizeLinear_output_0; ResidualBlock_2_body_spatial_mixing_partial_conv_bias; ResidualBlock | 8 |
| 12 | decoder2 | ResidualBlock_1_body_conv_dw_weight_quant_export_handler_QuantizeLinear_output_0; ResidualBlock_1_body_conv_dw_bias; ResidualBlock_1_body_conv_pw_expand_weight_quant_expo | 6 |
| 13 | decoder2 | ResidualBlock_2_body_conv_dw_weight_quant_export_handler_QuantizeLinear_output_0; ResidualBlock_2_body_conv_dw_bias; ResidualBlock_2_body_conv_pw_expand_weight_quant_expo | 8 |

## 8. 验证记录

- 解析：`python tools/fsr4/parse_hlsl.py --quiet` → 14 passes / 106 tensors / 78 weights → `fsr4_model.json`（403521 bytes）；`extract_weights.py --verify` 校验 78 个权重 126992 bytes 的 sha256/bytes/scale/shape 与 manifest 一致。
- 权重布局：p0 512 个 fp16 值（2*2*8*16），cin7 全零，布局 `[cout][ky][kx][cin8]`；其余 int8 权重为 `[cout][ky][kx][cin]`；CT2D 为 `[ky][kx][cout][cin]`。
- 参考前向 `tools/fsr4/fsr4_ref.py`（NumPy，`tools/mlvenv/bin/python`）：14 pass shape/dtype 断言全部通过；64×40 seed0（0.02s）→ `tools/fsr4/tests/fsr4_ref_64x40_seed0.npz`；320×240 seed7 → `fsr4_ref_320x240_seed7.npz`（5.68MB）；1920×1080 seed0 15.4s → `/tmp/fsr4_ref_1080p_seed0.npz`（153MB，未放入仓库）。
- 全链 scale 审计（独立脚本遍历 model.json）：`scale wiring issues: NONE`（所有 pass 的输入/输出、分组、残差、skip、FNB 中间 scale 相互一致）。
- 确定性检查通过；零输入下前向稳定（输出非常数：p0 边界零填充 + dense 卷积导致空间变化，非 bug）。
- 限制：没有真实 HLSL/DXIL/GPU 数值 ground truth；参考前向验证的是形状、scale 接线与算子公式的人类转写；尚需与在 RX 7900（RDNA3，非 WMMA）或其它可执行环境上的 FSRS4 4.0.2 INT8 shader 输出对比。

## 9. 遗留不确定点

1. **p0 fp16 计算精度**：`dot2add(half2,half2,float)` 在 D3D/DXC 的精确语义（是否 half 乘法或 fp32 乘积）未在设备上验证；ref 按 fp32 累加。偏差可能性低（fp16 权重/输入 ≤ 11 bit 尾数，乘积 fp32 精确），但 bias/round 前的累加顺序需实测。
2. **TOSA int8 bias/residual 折叠**：HLSL 用 fp32 bias 加法后单次 round；TOSA 的 int32 bias 折叠或 int32 ADD + RESCALE 可能造成边界 ±1 LSB 差异；需要 emitter 选定方案并在目标上打点对比（建议用 `tests/*.npz` 的 int8 输出做逐层比对）。
3. **winograd / partial conv 逻辑结果**：HLSL 4.0.2 中我们所见算子都是直接卷积循环（dense/grouped），未见 winograd 变换；但 HLSL 源中其它未用到的算子文件（如 `Conv2D.hlsli`、`Fused/FusedConv2D...`）可能含 winograd 路径，本模型 pass 未调用，故不影响逻辑结果。4.1.0 的 FP8 版本可能使用额外算子/不同低层实现，尚不适用。
4. **pass 输出 scale 的表示**：`model.json` 中 grouped 输出的 `scale` 为 null（由 next pass 的 `scale_grouped` 携带）；如 emitter 只读 `output.scale` 会漏掉分组 scale，应读 `passes[i].layers[].out_scale_grouped` 或 `inputs[].scale_grouped`。
5. **post 阶段**：`post_common.hlsli` 的 `apply_model_filter`（exposure、mu-law、temporal 混合、`model_color` 等）与最终 RGB 合成未包含在本 ML 前端，若要端到端验证 FSR4 输出需要另做（GPU/NPU 阶段目前先对齐 8ch fp16 网络输出即可）。
6. **RE 4.1.0 文档的 depthwise 标签/step 3 skip 断言**与 4.0.2 HLSL 不符，已按 HLSL 修正；若后续拿 4.1.0 fp8 模型做对照，需要重新从 4.1.0 的 DXIL/HLSL 抽取确认。
7. **scatter/*_post 与 scratch 布局**：逻辑图不需要；若目标是逐 dispatch 复现 GPU（同一 scratch 字节布局），需参考 `passes_1080.hlsl` 中 `*_post` 的 scatter 与 `model.json` 的 `scratch_map`；Notes 建议 GPU 预研只在最后集成时处理。
8. **p13 的 fp16 语义**已改为两段舍入（乘→fp16，加→fp16）；但 `Pack4h` 与 `-enable-16bit-types` 组合下 `f32tof16` 是精确转换，若实际设备/驱动以不同的 f16 舍入模式（RZ 等）表示，需要设备对照。

## 10. 文件清单

- `tools/fsr4/parse_hlsl.py`：解析 HLSL → `fsr4_model.json`（含 TOSA 注解）与权重。
- `tools/fsr4/fsr4_model.json` / `model.json`：逻辑图 + 张量表 + 层参数（403521 bytes）。
- `tools/fsr4/extract_weights.py`：从 HLSL 重新提取 78 个权重到 `weights/` 并校验 `manifest.json`。
- `tools/fsr4/fsr4_ref.py`：NumPy 参考前向 + NPZ 读写 + `--compare`。
- `tools/fsr4/tests/fsr4_ref_64x40_seed0.npz`、`fsr4_ref_320x240_seed7.npz`：参考输出（输入、每 pass int8/fp16 张量、scale、meta）。
- `notes/fsr4-frontend.md`：本文件。


## 11. WGSL 计算着色器路径（wgpu-py / lavapipe 验证，2026-12-16）

- 文件：`tools/fsr4/wgsl_plan.py`（model.json + weights → `wgsl_plan.json`、`wgsl_weights.bin` 31232 u32 = 122 KiB、`wgsl_bias.bin` 1544 u32）、`tools/fsr4/fsr4_wgsl.wgsl`（5 个 entry：`p0_fp16`、`conv2d_i8`、`fnb_partial`、`ct2d_i8`、`ct2d_fp16`；uniform `Cfg` + 权重/偏置/IN/AUX/OUT 五个 storage binding）、`tools/fsr4/wgsl_run.py`（wgpu-py 0.33.0；本 NAS 只有 Vulkan/lavapipe llvmpipe CPU 适配器，Mesa 26.1.6；无真实 GPU）、`tools/fsr4/compare_wgsl.py`。
- 运行：`tools/mlvenv/bin/python tools/fsr4/wgsl_run.py --w 64 --h 40 --seed 0` → `tools/fsr4/tests/fsr4_wgsl_64x40.npz`（197 KB）。
- 验证结果：64×40 seed0 与 NumPy 参考 **14 个 pass 全部逐字节一致**（pass00..pass12 int8 mismatches=0；pass13 fp16 0/20480）。320×240 seed7：pass00 仅 1/307200 个元素差 1 LSB（该点 q=-112.50001，恰在 round 边界，属浮点累加/FMA 结合律差异）；pass01 起级联，pass13 fp16 max|d| 0.81、mean|d| 0.0052。
- 结论：算子/权重/scale 转写在 GPU（WGSL）上复现了参考实现；p0 的 `dot2add` 累加顺序问题在 GPU 参考测试上只表现为极少数 round 边界 tie 的 ±1 LSB（非结构性错误），真实 RDNA/DXIL 的精确 tie 行为仍需在 AMD 硬件（或 DXIL 模拟器）上最终确认。
- 驱动实现要点（已修正）：WGSL `select(falseVal, trueVal, cond)` 的 true/false 参数顺序（分组 scale 曾因写反导致 p3 全错）；`fnb_partial` 输出张量是完整 `cin` 通道（conv 半 + 原样复制半），绑定缓冲须按 `cin//4` words/像素分配；`ct2d_i8_skip` 节点映射到 WGSL entry `ct2d_i8`。
