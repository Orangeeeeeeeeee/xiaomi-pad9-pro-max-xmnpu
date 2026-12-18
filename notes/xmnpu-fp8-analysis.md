# FSR 4.1.0 / 4.0.2 FP8 格式与权重分析（task-23）

> 任务：team task-23 `kc-fp8-analysis`（kc-asm，2026-12-18）。
> 范围：只读分析 `artifacts/web/fsr4/` 下的 FSR 4.1.0 静态 RE 仓库与 FidelityFX SDK 2.0.0；
> 不碰设备（本任务也无需真机）、不改图编译器/他人文件。
> 交付：`tools/xmnpu_fp8_decode.py`、`tools/test_xmnpu_fp8_decode.py`、本笔记；
> 并回写 `notes/xmnpu-fsr410-feasibility.md` §3.4/§3.2 的量化结论。
> 证据等级：字节统计与解码表为本笔记脚本可复算事实；4.1.0 的运行时绑定、scale 语义
> 均**没有** runtime capture，仍属未证。

## 0. TL;DR

1. **4.0.2 SDK fp8 变体（`fsr4_model_v07_fp8_no_scale`）就是标准 OCP FP8 E4M3FN。**
   `initializers.bin` 的 122,880B 权重区（7208..130088，与 4.1.0 假设布局相同）按 E4M3FN
   解码：122 个唯一码、0 个 NaN/Inf、absmax=1.625、std=0.1263，值全部在典型权重范围；
   且全部 6 个 fp8 preset 的 `initializers.bin` 与 4.1.0 仓库 `extracted/v402_initializers/`
   对应文件逐字节一致（md5 相同）。SDK HLSL 也直接使用
   `AmdExtD3DShaderIntrinsicsWaveMatrixDataFormat_FP8`（RDNA4 WMMA FP8，即 E4M3FN）。
2. **4.1.0 权重区不能用「4.0.2 偏移 + 标准 E4M3FN」直接解释。**
   在 7208..130088 上按 E4M3FN 解码：unique=255（缺 0xd2）、**8 个 NaN**（0x7f×3、0xff×5）、
   absmax=448、std=8.75；DRS 更出现全部 256 码、9 个 NaN。权重不应是 NaN，且很多
   (H,W,C) 张量组幅值异常。两种替代解释仍未定：
   (a) 4.1.0 使用**无 NaN 的 E4M3 变体**（exp=15 视为有限值，最大 480）——则 8 个“NaN”
   码变成 ±480，仍有幅值异常；
   (b) 4.1.0 权重区**不是从 7208 开始**，或 weight 由运行时 CBV 提供 per-tensor scale
   （仓库 `docs/offset-mapping.md` 明确说 4.1.0 偏移是“假设同 4.0.2”，且偏移由 cbuffer
   运行时传入；`reports/v410_independent_offsets.json` 里 pass2 第一个 weight 偏移是
   7296 而非 7208）。
3. **直接字节证据：`quality.bin[7208:7296]` 的 88 字节是 22 个 f32（6 个非零 + 16 个零）**，
   值在 [-0.0504, 0.0352]——不像 FP8 权重，更像一段 f32 参数/头；从 7296 起才是高熵字节。
   这强烈说明 4.0.2 的 7208 权重起点在 4.1.0 中可能有 88B 插入或张量重排。
   同样，4.1.0 的 888B 新增区实测为 **364×f16 + 24×f32 + 64B 零 = 888B**（不是 222×f32，
   也修正可行性笔记初稿的“396 f16”笔误）。
4. **4.1.0 与 4.0.2 权重不是同一套值**：前缀 130,088B 中 128,387B 不同（98.69%），
   FP8 区 121,370/122,880 不同（98.77%）；两者任何整体平移（0/88/1792/2264B）逐字节
   一致率都只有 ~1.2%（随机基线 1/256≈0.39% 的 3 倍，来自两套分布都集中在少数码值）。
5. **对 O3 NPU 的含义**：
   - 对 4.0.2 fp8：可以**离线无损解码 FP8(E4M3FN)→f16/f32**（E4M3FN 所有有限值的
     指数/尾数均可被 f16 精确表示），沿用现有 exactconv/tile/stock conv 路径，不需要
     O3 有 FP8 指令。
   - 对 4.1.0：**在拿到 FP8 解码公式或 D3D12 运行时 capture 之前，不能声称解码正确**；
     否则 PSNR 比较无意义。需要按 §5 的优先级补证据。

## 1. 材料与复算

输入（只读）：

- 4.1.0 静态仓库：`artifacts/web/fsr4/fsr4-re-4.1.0/`
  - `extracted/v410_initializers/{quality,balanced,performance,ultraperf,native,drs}.bin`
  - `extracted/v402_initializers/*.bin`（含 `i8_quality.bin`）
  - `extracted/fp8_initializers/v402_*.bin`、`v410_candidate_*.bin`
  - `spec/{blob-format,tensor-map,pipeline_spec,dxil-entrypoint-inventory}.json`
  - `reports/{v410_independent_offsets,tensor-offset-verification,architecture-map-v410,static-re-closure,ml2code-runtime-diff,extra-params-analysis,...}.json/md`
  - `docs/{IMPLEMENTATION_GUIDE,activation-lut-analysis,offset-mapping,architecture,...}.md`
- SDK：`artifacts/web/fsr4/fsr4-sdk-2.0.0/Kits/FidelityFX/upscalers/fsr4/`
  - `internal/shaders/fsr4_model_v07_fp8_no_scale_{quality,balanced,performance,ultraperf,native,drs}/initializers.bin`
  - `internal/shaders/fsr4_model_v07_fp8_no_scale_passes_1080.hlsl`（md5 `79e99a6f…`，27 个函数）
  - `dx12/ml2code_runtime/operators/float8_NHWC/**`、`tensor_float8.hlsli`

复算命令：

```bash
python3 tools/xmnpu_fp8_decode.py selftest
python3 tools/xmnpu_fp8_decode.py stats artifacts/web/fsr4/fsr4-sdk-2.0.0/Kits/FidelityFX/upscalers/fsr4/internal/shaders/fsr4_model_v07_fp8_no_scale_quality/initializers.bin --fmt e4m3fn
python3 tools/xmnpu_fp8_decode.py stats artifacts/web/fsr4/fsr4-re-4.1.0/extracted/v410_initializers/quality.bin --fmt e4m3fn
python3 tools/test_xmnpu_fp8_decode.py
```

`tools/xmnpu_fp8_decode.py` 实现 4 种表：`e4m3fn`（OCP，bias 7，0x7f/0xff=NaN，max 448）、
`e5m2`（OCP，bias 15，exp=31→Inf/NaN）、`e4m3_ext`（仅分析假设：exp=15 有限，max 480）、
`e4m3fnuz`（OCP FNUZ，bias 8，0x80=NaN，max 240）。提供 `fp8_table/fp8_decode/
fp8_encode/fp8_stats/fp8_zone` 与 CLI `selftest|table|stats`。
`tools/test_xmnpu_fp8_decode.py` 10 项测试全过（已知值、符号对称、全部有限码 encode/decode
roundtrip、饱和、SDK/4.1.0 统计、88B 头、v402 与 SDK 的 md5 对齐）。

md5（`quality.bin` 等）：

| 文件 | md5 |
|------|-----|
| SDK fp8 quality/balanced/performance/ultraperf/native/drs initializers | `4b92adb2e4634b5020733e30d5a16c90` / `1081dc28d95e77a9290edc014f9b9f18` / `e4505cb68c82c1c0b76ad341ea155a3c` / `9ade0ed0125d245105eb773086189480` / `d0b5dbcddfcd5a7b7ec2f28ffe0a3c8c` / `8034ea6e6aaa1c5de57643d70093ddb2` |
| 4.1.0 v410 initializers（5 preset 共用 / drs） | `6ccdb68fc828e0bef93fa32fd144c4f6` / `8e5c042e0c14cca83d56ed13df5f02dd` |
| 4.0.2 v402 fp8 quality / i8_quality | `4b92adb2e4634b5020733e30d5a16c90` / `4a857c03ca8ec25288efc61e900074ad` |

> v402 `extracted/v402_initializers/*.bin` 与 SDK fp8 6 个变体逐字节一致；4.1.0 仓库里的
> `extracted/v402_*` 是从 4.0.2 SDK/旧版提取的对照，不是 4.1.0。

## 2. 4.0.2 SDK fp8 变体：E4M3FN 直接可用

数据（`quality/initializers.bin`，7208..130088，122,880B，E4M3FN 表）：

| 指标 | 值 |
|------|-----|
| unique codes | 122（缺 0x3b/0x3e..0x7f/0xba/0xbe..0xff 等，全部高指数码不出现） |
| NaN / Inf | 0 / 0 |
| min / max / absmax | -1.625 / 1.625 / 1.625 |
| std | 0.12629345296423353 |
| zero codes | 984（0x00 + 0x80） |
| top codes | 0x19=+0.0703125 (2768), 0x99=-0.0703125 (2662), 0x21=+0.140625 (2574) … |

结论：

- 字节分布、无 NaN、±1.625 的幅值、与 HLSL `AmdExtD3DShaderIntrinsicsWaveMatrixDataFormat_FP8`
  的使用都支持 **E4M3FN**。高指数/NaN 码不出现也解释了 122 个 unique 值。
- SDK fp8 pass 的 `quantizationScale`/scale 参数在 HLSL 中实际全为 1.0
  （`fsr4_model_v07_fp8_no_scale_passes_1080.hlsl` 中 `1.0`），权重已按 E4M3FN 预缩放。
- 因此 **4.0.2 fp8 权重可离线无损解码为 f16**：E4M3FN 有限值指数范围 2^-9..448、
  尾数 3 位，而 f16 的指数/尾数更宽，所有有限码精确可表示；再走 i8 量化/现有 exactconv
  链路是可行的（是否保持逐位一致仍需对衡量化重建误差）。
- 4.0.2 fp8 与 4.0.2 i8 的权重不是同一字节集（i8 `i8_quality.bin` md5 不同、
  126,992B），但本任务核心是 fp8。

## 3. 4.1.0 权重 blob 分析（`extracted/v410_initializers/quality.bin`）

### 3.1 容器布局（仓库假设 + 实测）

- 文件 131,072B = 4.0.2 fp8 核心区 130,088B + 888B 新增区 + 96B 零填充
  （`spec/blob-format.json`：bias 0..7208，fp8_weights 7208..130088，
  extra 130088..130976，padding 130976..131072）。
- 6 个 preset 中 5 个为同一 blob（`6ccdb68f…`），DRS 单独（`8e5c042e…`）。
- 4.0.2→4.1.0 差异：130,088B 中 128,387B 不同（98.69%）；bias 1,546 个 f32 全部不同；
  FP8 区 121,370/122,880（98.77%）不同；unique 122→255（0x00 计数 761→2684）。
  （注：`docs/architecture.md:158` 报 98.7%；本笔记用 Python 复算一致。）

### 3.2 按 4.0.2 偏移 + 标准 E4M3FN 的统计（实测）

`tools/xmnpu_fp8_decode.py stats .../quality.bin --fmt e4m3fn`：

| 指标 | 4.1.0 quality e4m3fn | 4.1.0 quality e5m2 | 4.1.0 quality e4m3_ext | 4.1.0 drs e4m3fn |
|------|----------------------|--------------------|------------------------|------------------|
| unique | 255（缺 0xd2） | 255 | 255 | 256 |
| NaN / Inf | **8** / 0 | 19 / 8 | 0 / 0 | **9** / 0 |
| min / max | -448 / 448 | -57344 / 57344 | -480 / 480 | -448 / 448 |
| std | 8.75417 | 822.09 | 9.57237 | 7.84762 |
| zero codes | 3258（0x00=2684, 0x80=574） | 3258 | 3258 | 3289 |
| top | 0x00 2684, 0x21 2551, 0xa1 2455, 0x20 2332, 0x19 2314 | 同左 | 同左 | 0x00 2661 … |

出现 NaN 的码：0x7f×3、0xff×5（quality）；drs 还含 0x7f/0xff 等共 9 个。标准 E4M3FN
下这些不能当普通权重；e4m3_ext 把它们释为 ±480，仍属极端离群值；E5M2 下最大 57344 更不合
权重量级。DRS 达到全部 256 码，说明分布几乎铺满 uint8——不像简单“换一种 FP8 表”就能
自洽，更像存在**运行时 scale/编码**或**非 4.0.2 偏移**。

逐 (assumed) tensor 检查也不一致：按 4.0.2 tensor-map 的区间滑窗，一部分张量（如 pass1
pw_expand 512B、pass10 RB1 等）E4M3FN 下 max≈0.25–0.375、std≈0.07–0.09，看似正常；
另一部分（pass1 dw 2304B max 352/std 10.5、pass2 expand max 240、pass13 expand max 384）
幅值离谱。因为同一表下有的正常有的离谱，不能简单归因于“4.1.0 权重就是更大”，
**偏移错位或 per-tensor scale 是更可能解释**。

### 3.3 两个直接异常

1. **88 字节 f32 头**：`quality.bin[7208:7296]` = 22 个小端 f32：
   `[0.03524780, -0.02763367, -0.05041504, 0.00511169, 0.00335693, 0.02600098] + 16×0.0`；
   drs 同区间不同或含零。若把 7208 起当 FP8，则前 6 个 4 字节组的低字节全为 0，
   概率约 (1/256)^6 —— 几乎不可能是巧合。从 7296 起字节变为高熵
   （如 `8f a6 aa 28 93 1c 25 30 …`）。仓库 `reports/v410_independent_offsets.json` 也把
   pass2 第一个 weight 记为 **7296**。这与 4.0.2 的 7208 起点不一致，说明至少有一个
   88B 元数据/参数区插入，或张量偏移整体改写。
2. **权重区与 4.0.2 无对齐关系**：4.1.0 quality 与 4.0.2 fp8 quality 的 7208..130088
   区逐字节相同 1,568B（1.28%）；平移 0/88/1792/2264B 一致率 1.24–1.28%，接近
   “两套独立分布”的期望值。也就是说不是简单重排/shift 能找回 4.0.2 布局。

### 3.4 4.1.0 888B 新增区（实测，修正文档与初稿）

`quality.bin[130088:130976]`（drs 同结构、值不同），按字节宽度解码：

| 相对文件偏移 | 大小 | 解释 | 实测 |
|--------------|------|------|------|
| 130088..130303 | 216B | 108×f16 | 全部有限；quality -0.2223..0.4128；drs -0.518..0.354 |
| 130304..130367 | 64B | 16×f32 | quality `[0.04754639, 0.03961182, 0.02958679, -0.15844727, 0.30029297, 0.03952026, 0.05609131, -0.02116394, 0.03848267, -0.06689453, -0.0748291, 0.04608154, -0.10900879, -0.00292206, -0.15783691, -0.08435059]` |
| 130368..130431 | 64B | 32×f16 零 | 全 0 |
| 130432..130943 | 512B | 256×f16 | 全部非零有限；quality -0.4495..0.525；drs -0.416..0.5176 |
| 130944..130975 | 32B | 8×f32 | quality `[0.11090088, -0.40600586, -0.19165039, 0.02244568, -0.00767136, 0.03753662, -0.11724854, -0.13183594]`；drs 不同 |
| 130976..131071 | 96B | 零填充 | — |

合计 **364×f16 + 24×f32 + 64B 零 = 888B**（`docs` 里“222×f32”是宽度误判；
`notes/xmnpu-fsr410-feasibility.md` §3.3 初稿“396 f16”为笔误，已改为 364）。
`reports/extra-params-analysis.md` 报 postpass 读 130304、130944、130960（正好在第 1 个
64B 区首 f32 与第 5 个 32B 区第 1/3 个 f32），说明这些混合宽度 f32 确被消费；
但各字段语义（输出合成/曝光/色彩系数？）仍未有定时证明。DRS 与 standard 不同，
说明至少含 preset 相关参数。

### 3.5 4.1.0 解码路径的文档说法（未证实）

- `docs/activation-lut-analysis.md:173-200`：无 dequant LUT，FP8→f32 由整数移位/掩码
  构造 IEEE-754 位型再 `bitcast`，ReLU 为 `FMax(float,0)`（DXIL 206+ atomicCompareExchange
  用于共享 buffer I/O）。这是 SPIR-V/DXIL 的静态结论，但**没有给出具体 FP8 位型到 f32
  的完整公式**，无法据此断定 e4m3fn/e5m2/自定义。
- `docs/IMPLEMENTATION_GUIDE.md:208-230` 又称“每字节是 codebook index、整数乘法累加
  后 bitcast 为 f32”——与“FP8 位型直接解码”矛盾，且仓库 `claims.json` 自身把运行时顺序/
  cbuffer 值标为 `runtime_not_observed`（confidence 0.0）。**文档互相矛盾，只能以字节
  统计和后续 IR 解析为准。**
- 4.0.2 SDK fp8 HLSL 则明确是硬件 WMMA FP8（`AmdWaveMatrixA/B<...DataFormat_FP8>` +
  F32 累加 + `CopySat` 回 FP8），与 4.1.0 静态“需 WMMA_ENABLED”不同——4.1.0 的
  DXIL 无 WMMA，改为整数路径。

## 4. 与可行性评估的衔接

- 对 **4.0.2 fp8**：解码表已确定（E4M3FN），`tools/xmnpu_fp8_decode.py` 可直接批量
  解码为 f16 权重；O3 没有 FP8 类型不妨碍路线 A（离线解码为 f16/f32/i8）。
  f16 是精确载体（无损），再量化到 i8/走 exactconv 会引入额外舍入，需要按 pass 对拍
  精度预算。
- 对 **4.1.0**：在未确证编码/偏移前，**不建议直接拿 4.1.0 blob 解码跑推理**。
  若只用 E4M3FN 直接解码，quality 会出现 8 个 NaN 且大量幅值异常，结果不可用。
  必须先补：
  1. `reports/v410_independent_offsets.json` 的 88B 异常解释（是 f32 元数据、张量重排，
     还是解析器把 4.0.2 偏移套到 4.1.0 的误读）；
  2. 4.1.0 DXIL 中 FP8→f32 的完整整数公式（是否按 exp=15 有限、是否有每 tensor/通道
     scale 常量从 CBV 传入）；
  3. D3D12 capture 或已知输入输出对照，验证解码 + scale 语义。

## 5. 后续任务拆分建议

1. **T1（静态，低成本）**：用 `reports/v410_independent_offsets.json` 与 88B 头重新核对
   4.1.0 的真实权重起点/张量边界；对比 pass2 weight=7296 与 4.0.2 7208。产出新的
   `spec/v410_offsets_verified.md`。
2. **T2（静态，中成本）**：从 blob_0079 等 DXIL/SPIR-V 提取 FP8 decode 的整数指令序列
   （移位位宽、bias、exp 处理、scale 乘数），用 `tools/xmnpu_fp8_decode.py` 新增
   `custom` 编码并做字节统计自洽检验。
3. **T3（运行时，若设备/主机允许）**：D3D12 capture 4.1.0 的 CBV 权重偏移与 first-pass
   输出；或 Windows 上跑 4.1.0 upscaler 用已知 pattern 对照。
4. **T4（内核/移植）**：4.0.2 fp8→f16 权重解码 + 复用现有 exactconv/stock conv 做单 pass
   对拍；4.1.0 待 T1/T2 完成后再并入。
5. **T5（文档）**：把本笔记结论同步回 `notes/xmnpu-fsr410-feasibility.md` §3.2/§3.4
   （已完成，见该文件勘误）。

## 6. 未决问题

- 4.1.0 `quality.bin` 7208..7295 的 22×f32 是什么？为何 `v410_independent_offsets` 的
  pass2 起点是 7296？
- 4.1.0 到底用 E4M3（有/无 NaN、bias 7 还是 8）还是 e5m2？8 个 0x7f/0xff 是真实位型、
    特殊饱和码还是 scale 元数据？
- 4.1.0 权重是否需要 per-tensor/per-channel scale？若是，scale 在哪里（888B 新增区未
  发现每张量 38 组 scale；`spec/tensor-map.json` 无 scale 条目；可能是 CBV）？
- 4.1.0 的 27 入口与 4.0.2 27 函数的逐项对应（`prepass≈pass0`、`postpass≈pass13`）已有
  强结构证据但无 runtime 顺序证明。
- 4.0.2 fp8 E4M3FN→f16→i8 链路对最终输出的 PSNR/bit 差异尚未评估（task-19/20 范围）。
