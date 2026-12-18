# FSR4 4.0.2 pre/post 移植笔记（fsr402-prepost）

- 日期：2026-12-18；任务：task-24（kc-fsr402-prepost，树 tree-ac58dd6671a9e29b）
- 目标：把 `fsr4_model_v07_i8_balanced` 的 `pre.hlsl / pre_common.hlsli` 与 `post.hlsl / post_common.hlsli`
  （及被包含的 `mlsr_optimized_includes.hlsli`、`ffx_fsr4_gpu_colorspace_common.h`、`ffx_fsr4_upscale_resources.h`）
  逐函数移植为 NumPy 参考：真实 RGB/深度/速度/历史/recurrent/曝光 → 7ch 模型输入特征；模型 8ch 输出 → 最终 RGB。
  阶段 A（NumPy）已完成并有 33 个单元测试 + 端到端小图冒烟；阶段 B（GLSL/Vulkan + host lavapipe + 真机 Mali）也已完成（见 §10）。
- 源码根（下文相对路径基于它）：
  `artifacts/web/fsr4/fsr4-sdk-2.0.0/Kits/FidelityFX/upscalers/fsr4/`
  - 着色器：`internal/shaders/fsr4_model_v07_i8_balanced/{pre,post}.hlsl`（pre.hlsl L73 `#include "pre_common.hlsli"`（尾部）、
    post.hlsl L1 `#include "post_common.hlsli"`（顶部）；pre.hlsl 内嵌 p0 `encoder1.DownscaleStridedConv2x2` 权重/偏置/scale；
    post.hlsl 内嵌 p13 CT2D 权重/偏置，L438 调用 FusedConv2D 模板）
  - 公共头：`include/gpu/fsr4/{pre_common.hlsli,post_common.hlsli,mlsr_optimized_includes.hlsli,ffx_fsr4_upscale_resources.h,ffx_fsr4_gpu_colorspace_common.h}`
  - 宿主 cbuffer 填充：`dx12/ffx_provider_fsr4_dx12.cpp`（~L1751-1786）
- 注意：模型本身（p0..p13 卷积）不属于 pre/post，`fsr4_ref.run_model` 覆盖；本模块只做 pre/post 的胶水与后处理，
  但测试/冒烟会调 `fsr4_ref.run_model` 做 7ch→8ch。

## 1. 交付物

| 文件 | 说明 |
|---|---|
| `tools/fsr4/fx_prepost_ref.py` | 阶段 A NumPy 参考（1583 行）：所有 pre/post 函数 + `FSR4PrePost` 状态机 + `demo/pre/post` CLI |
| `tools/fsr4/test_prepost_ref.py` | 33 个 unittest：标量转写逐像素比对、常量/颜色空间/表 LUT 字节级比对、端到端（含 `fsr4_ref.run_model`） |
| `notes/fsr402-prepost.md` | 本笔记（函数映射、语义、默认值、精度、验证、frontend 笔记修正、阶段 B 计划） |
| `artifacts/npu/prepost/` | 端到端 demo 产物（PNG/NPZ/JSON），见 §8 |
| `tools/fsr4/prepost_glsl/` | 阶段 B：`pre.glsl`、`post.glsl`（GLSL compute，编译为 `pre.spv`/`post.spv`）、`vk_harness.cpp`（最小 Vulkan compute host） |
| `tools/fsr4/prepost_gl.py` | 阶段 B 驱动：编译 spv/harness、参数与张量打包、HostRunner(lavapipe)/DeviceRunner(adb+flock)、`build/selftest/demo/bench`、与 `fx_prepost_ref` 对拍 |

运行：`tools/mlvenv/bin/python tools/fsr4/test_prepost_ref.py`（约 1.7 s 全部通过）；
`tools/mlvenv/bin/python tools/fsr4/fx_prepost_ref.py {demo,pre,post} --help`；
阶段 B：`tools/mlvenv/bin/python tools/fsr4/prepost_gl.py {build,selftest,demo,bench} [--device]`。

## 2. HLSL 调用图与函数映射

### pre 阶段（`pre.hlsl` 尾包含 `pre_common.hlsli`；入口 `main`）
```
main (pre_common.hlsli:133)
 ├─ Swizzle1DthreadgroupForQuad (pre_common.hlsli:120)   // 仅重排 threadgroup 调度，不改变 dtid 集合 → Python 忽略
 ├─ LoadExposureValue (ffx_fsr4_upscale_resources.h:186) // 线性: auto? auto_exposure_tex[0,0].r : (input_exp==0?1:input_exp) 再 / PreExposure()；其余颜色空间 1.0
 ├─ optimized_input_upscale_user (mlsr_optimized_includes.hlsli:75)
 │   ├─ LoadInputColor (mlsr_optimized_includes.hlsli:57)   // int2 索引 clamp 到 [0,w_lr-1]x[0,h_lr-1]，Texture2D<float3>
 │   ├─ ApplyMuLaw (ffx_fsr4_gpu_colorspace_common.h:128)  // linear: 0.1174*log(1+150*x)；srgb: RemoveSRGB 后；pq: RemovePQ 后；nonlinear: 原样
 │   └─ FilterWeightGaussian (mlsr_optimized_includes.hlsli:66) // exp(x*x*(-0.5/(0.47*0.47)))，x = scale*dist
 ├─ dilate_mv (mlsr_optimized_includes.hlsli:115)          // low_res_mv: 3x3 邻域(8 邻居)在深度图取最近（或 depth_inverted 时最远）位置；high_res_mv: 返回 tid
 ├─ LoadInputVelocity (mlsr_optimized_includes.hlsli:32)   // r_velocity[pos].xy * mv_scale；jittered_mv 时减 fMotionVectorJitterCancellation
 ├─ local_disocclusion_user (mlsr_optimized_includes.hlsli:171) // isnan/isinf/>1e6 → velocity=0 且返回 disocclusion=true（simd 版本可用任意通道）
 ├─ SampleTextureCatmullRom (pre_common.hlsli:67)          // 9-tap Catmull-Rom，用 g_history_sampler 采样（经 bilinear_clamp 模拟）
 │   └─ 权重: FilterWeightCubic (pre_common.hlsli:26)      // B=0,C=0.5
 ├─ RGBtoYCbCr (mlsr_optimized_includes.hlsli:16)          // Ka=.2126 Kb=.7152 Kc=.0722 Kd=1.8556 Ke=1.5748
 ├─ MODEL_COLOR_NORMALIZE / MODEL_RFM_NORMALIZE (ffx_fsr4_upscale_resources.h:46/50) // (2x-1)，作用于 NETWORK_DATA_TYPE (fp16)
 └─ 之后直接接 p0 的 DownscaleStridedConv2x2（pre.hlsl 内联；模型部分）
```
未用/死代码：`Reproject`（`pre_common.hlsli:30`，历史采样已改用 Catmull-Rom，被注释掉）、
`SampleInputVelocity`、`WriteFinalUpscaledColor`、`raw_sr_mv_dilated`（pre_common 只写特征/reprojected；
`rw_sr_mv_dilated` 在 wmma 变体里写）——Python 中 `reproject_bicubic` 仅作为 `Reproject` 的参考实现保留，不参与主流程。

### post 阶段（`post.hlsl` 尾包含 `post_common.hlsli`；入口 `main`）
```
FusedConv2D_..._ConvTranspose2D 模板 (post_common.hlsli:124；epilogue L289-319)
 ├─ ct2d_iteration_4 (post_common.hlsli:60)   // p13 CT2D 卷积（模型部分，fsr4_ref 已覆盖）
 ├─ recurrent = 1/(1+exp(-(ct2d(4ch)+bias.zw)))  → rw_recurrent_0 (DATA_TYPE_VECTOR = float16_t4)
 ├─ model_color = apply_model_filter (post_common.hlsli:7)
 │   ├─ correlation_factor = tanh(filter[0])   [字面 exp 形式]
 │   ├─ scale_factor_x = 2/(1+exp(-filter[1]))，scale_factor_y = 2/(1+exp(-filter[2]))
 │   ├─ lr_pos_f = (-0.5 + inv_scale/2 + float2(x,y)*inv_scale) + jitter；lr_pos_i = round(lr_pos_f)  (3x3 kernel, radius 1)
 │   ├─ 9 taps: x_in = lr_pos_i.x + dx - 1 (uint 语义), y_in 同理；x_dist = ((float)x_in - lr_pos_f.x)*scale.x
 │   ├─ gauss = exp((-0.5/(0.47*0.47)) * (x_dist2*sx2 + 2*corr*(x_dist*y_dist)*sxy + y_dist2*sy2))
 │   ├─ upscaled_color += ApplyMuLaw(LoadInputColor(x_in,y_in)*exposure)*gauss; total_weight += gauss
 │   └─ res = (upscaled_color/total_weight)*(1-b) + r_reprojected_color[x,y]*b, b=1/(1+exp(-filter[3]))
 ├─ rw_history_color[tid] = model_color        (DATA_TYPE3 = float16_t3)
 ├─ final_color = model_color
 ├─ if (!rcas_enabled) final_color = RemoveMuLaw(final_color)/exposureValue   // RemoveMuLaw: (exp(8.51788*x)-1)/150，srgb 再 ApplySRGB，pq 再 ApplyPQ
 └─ final_color = clamp(final_color, 0, 64000); rw_mlsr_output_color[tid] = final_color  (float3；64000 上限是为 fp16 存储不溢出)
```
`apply_model_filter` 里 `kernelSize%2==0` 分支为常量假（kernelSize=3）；`shouldConvertColorspace = !rcas_enabled`。
post_common 里其它函数（`FusedConv2D_DW_Conv2D_...` 等）是模型 pass 的 CT2D epilogue，不属于本模块。

### NumPy 模块映射（`tools/fsr4/fx_prepost_ref.py`）
| HLSL | NumPy |
|---|---|
| `FilterWeightCubic` | `filter_weight_cubic(x, b, c)` |
| `FilterWeightGaussian` | `filter_weight_gaussian(dist, upscale_factor)` |
| `SampleTextureCatmullRom` | `sample_texture_catmull_rom(tex, u, v, tex_size, round_samples)`（内部 9× `bilinear_clamp`） |
| `Reproject`（未用） | `reproject_bicubic` |
| `RGBtoYCbCr` | `rgb_to_ycbcr` |
| `ApplyMuLaw` / `RemoveMuLaw` | `apply_mulaw(rgb, colorspace)` / `remove_mulaw(rgb, colorspace)`（含 `apply_srgb/remove_srgb/apply_pq/remove_pq`） |
| `LoadExposureValue` | `load_exposure_value(params, input_exposure, auto_exposure_value)` |
| `LoadInputColor`（内联） | `gather_clamped(tex, ix, iy)` |
| `optimized_input_upscale_user` | `optimized_input_upscale_user(tid_x, tid_y, origin_offset, exposure_value, color_lr, params)` |
| `dilate_mv` | `dilate_mv(tid_x, tid_y, origin_offset, depth, params)` |
| `LoadInputVelocity` | pre_process 内联（`gather_zero` + `mv_scale` + jitter cancellation） |
| `local_disocclusion_user` | pre_process 内联（NaN/Inf/>1e6 → vel=0 且 disocclusion） |
| `main` (pre) | `pre_process(...)` → `PreResult` |
| `apply_model_filter` | `apply_model_filter(color_lr, reprojected_color, filter, params, exposure_value)` |
| `main` (post) | `post_process(model_output, color_lr, reprojected_color, params, ...)` → `PostResult` |
| 宿主状态（history/recurrent/jitter/pre_exposure/reset） | `FSR4PrePost`（`step(...)` 管理跨帧状态；首帧默认 reset=True） |
| cbuffer `MLSR_Optimized_Constants` | `MLSRParams`（字段名一一对应，推导见 §3） |

## 3. cbuffer / 参数推导（宿主 `ffx_provider_fsr4_dx12.cpp` ~L1751-1786）

`MLSR_Optimized_Constants` 字段顺序（HLSL，供阶段 B 打包参考）：
`float2 inv_size; float2 scale; float2 inv_scale; float2 jitter; float2 mv_scale; float2 tex_size;
float2 max_renderSize; float2 fMotionVectorJitterCancellation; uint width,height,reset,width_lr;
uint height_lr; float preExposure; float previous_preExposure; uint rcas_enabled; float rcas_sharpness; float pad;`

宿主推导（`MLSRParams.__init__` 完全复刻）：
- `inv_size = 1/upscaleSize`（输出尺寸）
- `scale = upscaleSize / renderSize`（LR 输入尺寸），`inv_scale = 1/scale`
- `jitter = desc->jitterOffset`
- `mvSize = lowResMv ? renderSize : upscaleSize`；`mv_scale = motionVectorScale / mvSize`
- `fMotionVectorJitterCancellation = (previousJitter - jitter)/mvSize`（仅 `motionVectorJitterCancellation` 开启时）
- `tex_size = maxUpscaleSize`（历史/reprojected 纹理尺寸；默认=当前输出尺寸，可 `MLSRParams(tex_size=...)` 覆盖）
- `width/height = upscaleSize`；`width_lr/height_lr = renderSize`；`reset = desc->reset || forceReset`
- `preExposure/previous_preExposure`；`rcas_enabled = enableSharpening`；`rcas_sharpness = sharpness`
- `max_renderSize` 在 pre/post 主流程未使用（仅信息字段）
- `origin_offset = 0.5*inv_scale - 0.5`（`pre_common.hlsli:146`）

颜色空间宏（编译期 `FFX_MLSR_COLORSPACE`）：`LINEAR=0, NON_LINEAR=1, SRGB=2, PQ=3`。
`MLSRParams(colorspace=...)` 接受 `"linear"|"non_linear"|"srgb"|"pq"` 或整数。
- `LOAD_EXPOSURE`: 仅 LINEAR 下生效（auto_exposure → auto_tex[0,0].r / PreExposure()；否则 (input_exposure==0?1:input_exposure)/PreExposure()）；其它颜色空间恒 1.0。
- `ApplyMuLaw`: NON_LINEAR 原样；SRGB 先 RemoveSRGB；PQ 先 RemovePQ；然后 `0.1174*log(1+150*x)`（linear 也是这个 log 曲线）。
- `RemoveMuLaw`: NON_LINEAR 原样；其它 `(exp(8.51788*x)-1)/150`（再 SRGB→ApplySRGB，PQ→ApplyPQ）。

## 4. 语义要点

### 4.1 7ch 特征构造（pre）
1. `upscale_input = optimized_input_upscale_user(dtid, origin_offset, exposureValue)`：LR 图 4-tap 双线性
   （texel 采样 `LoadInputColor` 带 clamp）、权重为高斯（`FilterWeightGaussian(abs(sample - input_pos_f), scale)`）、
   像素取 `ApplyMuLaw(color * exposure)`；`w = center_weight = max(max3(TL,TR,BL),BR)`。
2. `temporal_sample_weight = upscale_input.a * 0.1`（`history_rect_alpha = 0.1`，范围 [0,0.1]，**不是 1**）。
3. `mv_dilated_pos = dilate_mv(dtid, origin_offset, r_depth)`；`velocity = LoadInputVelocity(pos)`（+mv_scale，可选 jitter cancel）。
4. `disocclusion = local_disocclusion_user(velocity)`（无效速度→vel=0 且 disocclusion=true）。
5. 历史块仅在 `disocclusion==0 && reset==0` 时执行；`reset!=0` 时 `history = upscale_input.rgb`、`recurrent = 0`；
   否则 `history=0, recurrent=0`；块内：`history_xy = dtid + velocity*dstSize`；`onscreen = 0<=xy<=width-1/height-1`；
   onscreen 时 `history = CatmullRom(history_tex, (xy+0.5)/tex_size)`（失败=offscreen→0），
   `recurrent = bilinearSample(recurrent_tex, uv)`；然后 `history = max(history,0)`；
   `history = tsw*upscale_input.rgb + (1-tsw)*history`。**注意**：disocclusion 或 offscreen 时 history、recurrent 都保持 0，
   且 blend **也会跳过**（`history=0` 进特征/RGBtoYCbCr）。
6. `rw_reprojected_color = DATA_TYPE3(history)`（fp16 存储）。
7. 特征（downscaleInputs[0] = (x,y,z,w), [1]=(x,y,z,w) → 7 通道，ch7 填充 0）：
   - ch0 = `2*Y(upscale_input.rgb) - 1`
   - ch1 = `2*Y(history) - 1`
   - ch2 = `sqrt((Cb_cur-Cb_hist)^2 + (Cr_cur-Cr_hist)^2 + 1e-6)`（fp32 计算后转 half）
   - ch3..ch6 = `2*recurrent[k] - 1`

### 4.2 8ch 输出 → 最终 RGB（post）
- ch0..3 = `model_parameters`（apply_model_filter 的 filter：corr, sx, sy, blend 的 logits 形态）
- ch4..7 = recurrent logits → `sigmoid` 后写 `rw_recurrent_0`（fp16；`recurrent_dtype="u8"` 时量化到 uint8/255）
- `model_color = apply_model_filter(...)`（3x3 高斯反卷积 + 历史 blend，见 §2），写 `rw_history_color`（fp16，模型空间/PQ 空间）
- `final_color = rcas_enabled ? model_color : RemoveMuLaw(model_color) / exposure`；再 `clamp(0, 64000)`
  （输出纹理 `rw_mlsr_output_color` 是 float3，但 64000 上限用于 fp16 存储不溢出）。

### 4.3 单帧 reset vs 连续帧 temporal
- **reset（单帧）**：`history = upscale_input.rgb`，`recurrent = 0`，不采样历史/recurrent 纹理，不依赖 velocity/depth；
  特征 ch1 与 ch0 相同（`2*Y(upscale_input)-1`），ch3..6 = -1。适合静态图/首帧。
- **temporal（连续帧）**：需要上一帧的 `rw_history_color`（fp16 RGBA）、`rw_recurrent_0`（fp16 RGBA）、
  可选 depth + velocity；不传时模块按 zero 纹理/zero 速度处理（见 §5）。
  `FSR4PrePost.step(rgb_lr, reset=..., jitter=..., depth=..., velocity=..., ...)` 自动保存/复用上一帧
  history/recurrent 与 previous_jitter/previous_pre_exposure。

## 5. 不可得输入的默认值与影响

| 输入 | 默认 | 影响 |
|---|---|---|
| `depth` | `None` → 全 0 | `dilate_mv`（low_res_mv=True）在 3x3 邻域找最小深度；全 0 相等 → 永远选中心（首次进入循环时 `depth<closest` 不成立，保留 center）。等于"不做 MV dilation"。若真实深度缺失但速度会跨边缘扩散，可能轻微拖影；可设 `low_res_mv=False` 直接跳过（等价且更快） |
| `velocity` | `None` → 全 0 | 历史采样位置=当前像素（纯时间混合，无运动补偿）；运动场景会拖影（模型靠 blending_factor 自适应抵消）。若有速度（render 像素单位），`motion_vector_scale` 默认 (1,1) 对应 `mv_scale = 1/renderSize` |
| `history_color` | `None` → 全 0（非 reset 首帧建议 reset=True 或用 `FSR4PrePost` 自动状态） | history 采样为 0 → 特征 ch1=-1，历史混合被稀释（(1-tsw)*0），类似冷启动 |
| `recurrent` | `None` → 全 0 | ch3..6 = -1；前几帧模型质量略降 |
| `input_exposure` / `auto_exposure_value` | 1.0 | 仅 linear 颜色空间生效；影响 pre 的 mulaw 前缩放和 post 的 /exposure；非 linear 恒 1 |
| `jitter` / `jittered_motion_vectors` | (0,0) / False | jitter 用于 `optimized_input_upscale_user` 采样偏移和 post 的 lr_pos；jitter cancellation 需要 previous_jitter |
| `rcas_enabled` | False | True 时 post 跳过 RemoveMuLaw/exposure（由后续 RCAS pass 转换）；仅影响最终输出，不影响 history/recurrent 写入 |

## 6. 精度选项（fp16 / f32）

- HLSL 中 `NETWORK_DATA_TYPE = DATA_TYPE = float16_t`（`ffx_fsr4_upscale_resources.h:2-18`），
  `rw_history_color/rw_reprojected_color` 为 `float16_t3`，`rw_recurrent_0` 为 `float16_t4`（fp16 纹理）。
  `MODEL_COLOR_NORMALIZE(x)=(2*(x)-1)` 作用于 `NETWORK_DATA_TYPE(...)` → 按 half 语义计算。
- NumPy 模块参数：
  - `fp16_math=True`（默认）：`_norm_half` 按半精度舍入中间值以匹配 HLSL half 语义；实测 64x64 测试图上
    `fp16_math` on/off 与特征/输出 **0 差异**（half 的 2x-1 在 fp16 可表示范围内与 float 再舍入一致；
    极端值/非规格化数才可能不同）。保留选项供 GPU 路径对齐。
  - `fp16_storage=True`（默认）：history/recurrent 纹理以 fp16 存储/采样（重投影 color 存储 fp16；
    bilinear/catmull 采样先按 fp16 量化样本再算）。与 `False`（全 f32）对比：特征 max abs diff 4.88e-4、
    reprojected RGB max abs diff 2.44e-4（64x64 随机图，单帧 reset 场景），约半个 fp16 ULP。
  - `recurrent_dtype="fp16"|"u8"`：post 写 recurrent 的格式（HLSL `DATA_TYPE_VECTOR` 默认 fp16；u8 为 R8G8B8A8_UNORM 变体）。
- 说明：pre/post 主流程本身不要求尺寸整除；但 `fsr4_ref.run_model`（p0/p3/p6 三次 stride-2 下采样，
  CT2D 2x 上采样）要求 H、W 均为 8 的倍数（错误信息 `H and W must be divisible by 8`）。

## 7. 验证（`tools/mlvenv/bin/python tools/fsr4/test_prepost_ref.py`，33 tests OK，~1.7 s）

测试组织（详见文件）：测试文件内用 Python 标量逐像素转写 `_s_*` helper（`_s_catmull`、`_s_bilinear`、
`_s_dilate`、`_s_pre_pixel`、`_s_model_filter`、`_s_post_pixel`），与向量化模块在随机输入上 `assert_array_equal`
（float32 精确一致），覆盖：
- `TestTexturePrimitives`：bilinear_clamp、catmull-rom（9-tap）、gather OOB=0/clamped、hround ties-away-from-zero。
- `TestConstantsAndColorspace`：cubic/gaussian 权重；HLSL 标量常量精确复现（0.1174/150/8.51788/0.1/-0.5/0.47²…）；
  mu-law 往返、RGB→YCbCr 已知值；**HLSL 内嵌常量表字节级比对**：
  `pre.hlsl` 的 p0 权重 256 dwords / bias 8 dwords / `downscale_quantizationScale` == `weights/p00_*.bin` 与 `model.json`；
  `post.hlsl` 的 p13 表 == `weights/p13_*.bin` 与 `model.json`（两者均通过，未 skip）。
  （pre/post 中唯一的内嵌常量表就是 p0/p13 模型权重；高斯/三次权重均为运行时公式计算，无其它 LUT。）
- `TestUpscaleDilatePre`：`optimized_input_upscale_user` 逐像素；`dilate_mv`（low/high res、depth_inverted）；
  reset/非 reset/offscreen/disocclusion/jitter cancellation/high_res_mv/无 velocity 默认值；参数校验错误；
  `exposure` 各颜色空间与 auto_exposure；与标量逐像素一致。
- `TestModelFilterPost`：`apply_model_filter` 与标量一致（含 3x3 边界 clamp、uint 环绕语义、各通道 filter 极值）；
  `post_process` 与标量一致（fp16/u8 recurrent、rcas_enabled 两分支、clamp 64000、输入形状校验）。
- `TestPipelineEndToEnd`：`FSR4PrePost` 多帧状态；fp16 存储/数学开关；**`fsr4_ref.run_model` 真实模型**冒烟
  64x40 reset 与 320x240 reset（输出 shape/dtype/无 NaN/PSNR 与双线性基线），320x240 连续帧 temporal。
- `TestCLI`：`demo` 子命令小图（16x12→32x24）产物（summary/PNG/NPZ）完整性。

端到端冒烟（真实模型 `run_model`，`artifacts/npu/prepost/`，已用最终代码重跑）：
- `64x40_reset`：LR 32x20 → 64x40，0.11 s，final PSNR vs 双线性 23.10 dB，min 0.0051 / max 1.0，无 NaN/Inf。
- `320x240_reset`：LR 160x120 → 320x240，0.71 s（单帧 step 0.465 s），PSNR 23.909 dB，min 3.5e-5 / max 1.0。
- `320x240_temporal`（3 帧，内容每帧 shift (2,1) LR 像素并合成对应速度场）：2.34 s；f0 reset PSNR 23.909 dB，
  f1 non-reset 24.316 dB，f2 non-reset 22.947 dB；全部有限、无 NaN/Inf。

（注：PSNR 是相对"PIL 双线性上采样"的差异度量，并非质量指标；FSR 输出与双线性差异大属正常。合成测试图
`make_pattern_lr` 含色条/棋盘/渐变/斜线/圆盘，用于观察锐度与色偏。）

## 8. `artifacts/npu/prepost/` 产物

- `64x40_reset_{input_lr,final,features,history_rgb,recurrent}.png`、`64x40_reset_raw.npz`、`64x40_reset_summary.json`
- `320x240_reset_{input_lr,final,features,history_rgb,recurrent}.png`、`320x240_reset_bilinear.png`、
  `320x240_reset_compare.png`（左双线性/右 final，2px 黑缝，PSNR 23.909 dB）、`320x240_reset_raw.npz`、`320x240_reset_summary.json`
- `320x240_temporal_f{0,1,2}_{input_lr,final,features,history_rgb,recurrent}.png` + `_raw.npz`、`320x240_temporal_summary.json`
- `raw.npz` 字段：`input_lr`(LR float32 RGB)、`features`(H,W,7 fp16)、`model_output`(H,W,8 fp16)、`final_color`(f32)、
  `history_color`(fp16)、`recurrent`(fp16)、`reprojected_color`(fp16)、`exposure_value`。
- 复现命令：
  `tools/mlvenv/bin/python tools/fsr4/fx_prepost_ref.py demo --width-lr 32 --height-lr 20 --out-dir artifacts/npu/prepost --tag 64x40_reset`
  `... demo --width-lr 160 --height-lr 120 --out-dir artifacts/npu/prepost --tag 320x240_reset`
  `... demo --width-lr 160 --height-lr 120 --frames 3 --shift 2 1 --out-dir artifacts/npu/prepost --tag 320x240_temporal`
- 阶段 B GPU 产物（`prepost_gl.py demo --save-dir ...`，PNG 每帧 `_gpu/_ref/_gpu_oracle/_lr_bilinear/_absdiff` + `gpu_demo.json`）：
  - `artifacts/npu/prepost/host/`：lavapipe 结果
  - `artifacts/npu/prepost/device/`：真机 Mali 结果 + `bench_mali.json`（见 §10）

## 9. 对 `notes/fsr4-frontend.md` §1 的修正/澄清（原文总体正确，以下为补充）

1. **输出 ch4..7 不是直接的新 recurrent 状态**：模型输出的 ch4..7 是 logits，`post_common.hlsli` 做
   `recurrent = 1/(1+exp(-(ct2d_4ch + bias.zw)))` 后才写 `rw_recurrent_0`（fp16，或 u8 量化变体）。
   同样 ch0..3 也不是直接 RGB：先经 `apply_model_filter`（3x3 高斯反卷积 + 历史 blend）得到 `model_color`，
   写 `rw_history_color`（fp16，模型/PQ 空间），再 `RemoveMuLaw/exposure` 得到最终 RGB。
2. §1 "默认 tsw=1" 不准确：`temporal_sample_weight = center_weight * 0.1`（`history_rect_alpha=0.1`），范围 [0, 0.1]。
   且 reset 时 `history = upscale_input.rgb`（不走 blend）；disocclusion/offscreen 时 history 与 recurrent 保持 0
   且整个重投影+blend 块被跳过。
3. 最终 RGB 公式补齐：`final = clamp(RemoveMuLaw(model_color)/exposure, 0, 64000)`（`rcas_enabled==0`）；
   `rcas_enabled` 时 `final = clamp(model_color, 0, 64000)`（颜色空间转换交给后续 RCAS pass）。
   `exposure` 仅对 linear 颜色空间生效（srgb/pq/nonlinear 时 `LoadExposureValue()` 恒 1.0）。
4. 类型补充：`rw_history_color`/`rw_reprojected_color`=`float16_t3`，`rw_recurrent_0`=`float16_t4`，
   `rw_mlsr_output_color`=`float3`（上限 64000 是为了 fp16 存储）；7ch 输入缓冲在 HLSL 中以 2 个 half4
   （`downscaleInputs[0/1]`）拼接，ch7=0。
5. `RGBtoYCbCr` 来自 `mlsr_optimized_includes.hlsli`（非仅在 `ffx_fsr4_upscale_resources.h`）；归一化宏
   `(2*(x)-1)` 作用于 fp16 输入（half 算术）。
6. §1 提到 "模型 8 通道 fp16 输出（1920×1080×8，p13 的 buffer_fused_quantized_NHWC_output）" 正确；
   本模块 `default_model_fn` 直接调用 `fsr4_ref.run_model(...)[0][13].astype(fp16)` 得到该 8ch 输出。

## 10. 阶段 B：GLSL/Vulkan compute 版 + host(lavapipe) / 真机(Mali) 验证（已完成）

### 10.1 交付文件与绑定表
- `tools/fsr4/prepost_glsl/pre.glsl`（entry `main`，1 thread = 1 输出像素，dispatch `(ceil(W/16), ceil(H/16))`，
  local_size 16x16）。std140 `Params` UBO（128B，字段/偏移与 §3 推导一致；`pack_params()` 逐字段拼 128B：
  inv_size, scale, inv_scale, jitter, mv_scale, tex_size, max_render_size(2f 未用), jitter_cancellation,
  width, height, reset, width_lr, height_lr, pre_exposure, previous_pre_exposure, rcas_enabled, rcas_sharpness,
  pad, colorspace, low_res_mv, depth_inverted, auto_exposure, jittered_motion_vectors, pad）。
  binding 1 `input_color`(rgba16f)、2 `depth`(r32f)、3 `velocity`(rg16f)、4 `history`(rgba16f)、
  5 `recurrent`(rgba16f)、6 `exposure`(r32f)、7 `reprojected`(writeonly rgba16f)、8 `features`(writeonly f32 buffer,
  8 float/px，前 7 个是 f16 数值、ch7=0)。
- `tools/fsr4/prepost_glsl/post.glsl`：binding 1 `input_color`、2 `reprojected`、3 `model_output`(readonly f32 buffer 8ch)、
  4 `exposure`、5 `final`/6 `history`/7 `recurrent`（writeonly rgba16f）。sigmoid→recurrent、3x3 `apply_model_filter`、
  RemoveMuLaw/exposure（`rcas_enabled==0`）或直通、clamp 64000。
- `tools/fsr4/prepost_glsl/vk_harness.cpp`：最小 Vulkan compute host（load spv + 原始张量 + `params.bin`，
  `--repeat` 计时打印 `TIMING` 行；sampler/image/buffer 布局按上面绑定表）。host 用 `g++ -O2` + lavapipe
  （`libvulkan.so.1`），Android 用 NDK r27c `aarch64-linux-android35-clang++ -O2 -fPIE -pie -lvulkan`。
- `tools/fsr4/prepost_gl.py`：`build`（glslangValidator -V --target-env vulkan1.2 -S comp + spirv-val 校验 +
  编译 host/Android harness 到 `/tmp/fsr4_prepost_vk_harness_{host,arm64}`）、`selftest [--device]`、`demo [--device]`、
  `bench [--device]`；HostRunner(lavapipe) / DeviceRunner(adb push/pull 到 `/data/local/tmp/fsr4_npu/prepost`，
  共享锁 `/data/local/tmp/fsr4_npu/.devlock`，toybox flock 走 `sh -c '...' 0< lock`）。
- `prepost_glsl/pre.spv`、`post.spv`：由 `build` 生成（`glslangValidator` + `spirv-val` 通过）。

### 10.2 与 NumPy 参考对齐时的驱动差异与修复（均经真机/宿主实测）
1. **FMA 收缩（Mali）**：`pre.glsl` 中 `hx = float(gid.x) + vel.x * float(width)` 被合成 FMA。因
   `mv_scale = 1/lr_size` 不可精确表示，hx 本该 0.0 却得到 -5.96e-8，导致首行/首列（x=4 或 y=2 等，共 552 px）
   落到 offscreen 分支（temporal f1 reproj max 0.57）。加 `precise float hx/hy` 修复。
   `rgb_to_ycbcr` 的 `r*0.2126+g*0.7152+b*0.0722` 和 `sqrt(dcb*dcb+dcr*dcr+1e-6)` 同样加 `precise`：
   numpy 参考是分开 fmul/fadd（左右结合顺序），Mali FMA 造成 1-ulp Y 漂移 → ~30% 像素的 f16 舍入翻转
   （320x240 reset 特征 141662 个 f16 位不一致）；加 precise 后降到 4 个。
2. **fp16 舍入不依赖驱动**：llvmpipe 的 RGBA16F imageStore 是截断（RTZ），numpy `astype(float16)` 是 RTNE
   → shader 内先显式 RTNE 再 `imageStore`。但 Mali 驱动会把 `unpackHalf2x16(packHalf2x16(x))` 往返
   折叠回 x（实测 features.f32 保持 f32 未舍入，ch0/ch1/ch2 100% 不匹配），所以 `round_f16` 改为纯整数
   位运算（f32→f16 RTNE→f32，含 subnormal/overflow/inf；2M 随机值 + 边界值与 numpy `float16` 位级 0 差异，
   由 `pre.glsl`/`post.glsl` 共用）。修复后 64x40 reset 特征 mism=0、320x240 reset mism=4。
3. 其余残余差异：Mali vs x86 的 `log/exp`（mu-law / 高斯权重）有 1e-7 量级不同，只翻转极少数 f16 舍入边界
   （见 10.3 的 feats mism 数量）。

### 10.3 验证结果（`prepost_gl.py selftest [--device]`；设备 `Mali-G2-Ultra-NX MC16`，Vulkan 1.4.345）
验收标准：shader 级（喂参考状态/参考模型输出的 oracle 路径）各项 max_abs ≤ 2e-3（=1 f16 ulp 带 @0.5）。
独立链 e2e（GPU pre → NumPy 模型 → GPU post，含状态传递）只报告不 gate：1-ulp 特征差异会翻 int8 模型 LSB
（模型 LSB 翻转是合法的量化噪声）。

| 环境 | case | feats f16 mism (of 537600) | feats max | 模型输出 mism | e2e max | e2e mean | e2e frac>1e-2 | 结果 |
|---|---|---|---|---|---|---|---|---|
| lavapipe | 64x40 reset | 0 | 0 | 0 | 0.000488 | 3.2e-7 | 0 | PASS |
| lavapipe | 320x240 reset | 6 | 0.000977 | 0 | 0.000488 | 1.6e-7 | 0 | PASS |
| lavapipe | 320x240 temporal f1 | 217 | 0.000977 | 82277 (max 1.1) | 0.113 | 2.1e-4 | 0.39% | PASS |
| lavapipe | 320x240 temporal f2 | 492 | 0.000977 | 125165 (max 1.33) | 0.2 | 5.0e-4 | 0.91% | PASS |
| **Mali** | 64x40 reset | **0** | 0 | 0 | 0.000488 | 1.6e-7 | 0 | PASS |
| **Mali** | 320x240 reset | **4** | 0.000977 | 0 | 0.000488 | 1.7e-7 | 0 | PASS |
| **Mali** | 320x240 temporal f1 | **694** | 0.000977 | 140035 (max 1.65) | 0.15 | 4.7e-4 | 1.01% | PASS |
| **Mali** | 320x240 temporal f2 | **1418** | 0.000977 | 258040 (max 2.62) | 0.196 | 9.3e-4 | 1.94% | PASS |

- shader 级 oracle 输出（features/reprojected/final/history/recurrent）全程 ≤ 1 f16 ulp；64x40/320x240 reset 上
  Mali 模型输出与参考完全一致（mism 0），只有 temporal 帧因 1-ulp 特征产生 int8 LSB 翻转。
- 修复前对照：Mali 320x240 reset feats mism 141662、temporal f1 reproj max 0.57（hx/hy FMA + round_f16 identity），
  修复后即上表。
- 耗时（Mali，`bench --device --repeat 50`，320x240，dispatch 20x15x1）：**pre 0.202 ms / post 0.128 ms**
  每次 dispatch（`artifacts/npu/prepost/device/bench_mali.json`）；selftest 单次冷启动 pre 0.43-0.50 ms、
  post 0.30-0.76 ms。lavapipe：pre ~1.4-2.1 ms / post ~1.6-2.3 ms。

### 10.4 产物与复现
- 命令：`tools/mlvenv/bin/python tools/fsr4/prepost_gl.py build`；
  `... selftest [--device]`；`... demo --device --save-dir artifacts/npu/prepost/device`；
  `... bench --device --repeat 50`。
- 真机产物 `artifacts/npu/prepost/device/`：3 个 case 每帧 `_gpu.png`（GPU 独立链）`_ref.png`（NumPy 参考）
  `_gpu_oracle.png`（GPU oracle 路径）`_lr_bilinear.png` `_absdiff.png`（×16 增益）+ `gpu_demo.json` +
  `bench_mali.json`。host(lavapipe) 同名产物在 `artifacts/npu/prepost/host/`。
- 设备约束：只写 `/data/local/tmp/fsr4_npu/prepost`（push/pull/清理）与 `/tmp`；通过
  `flock /data/local/tmp/fsr4_npu/.devlock` 与其他 agent 串行；未动系统分区。

### 10.5 待办 / 限制
- 真机 demo 的 GPU 只跑 pre/post：模型 int8 仍由 NumPy `fsr4_ref.run_model` 在 host 跑（特征/模型输出经
  host 往返）。把 pre 输出接 NPU 图（p00/p13 等 kernel，见 kc-conv/kc-elem/kc-asm）并在设备上全在端侧跑是后续集成工作。
- 只测了 64x40 / 320x240；未测 1080p 与 bf16/fp16 中间精度（shader 内为 fp32 数学 + fp16 存储，与 NumPy
  `fp16_storage=True, fp16_math=True` 一致）。
- `precise` 依赖驱动遵守 `NoContraction`（llvmpipe/Mali 已验证）；若某驱动忽略 precise，特征会有 ~30% 像素
  1-ulp 偏移（误差仍 ≤1 ulp，视觉无差）。
