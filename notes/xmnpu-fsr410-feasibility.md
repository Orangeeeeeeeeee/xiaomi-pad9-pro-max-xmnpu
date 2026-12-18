# FSR 4.1.0 静态模型结构与 O3 NPU（xmnpu）适配性评估

> 任务：team task-21 `kc-fsr410-study`（kc-asm，2026-12-18）。
> 写范围：仅本文件。所有 4.1.0 结论来自静态逆向仓库 `artifacts/web/fsr4/fsr4-re-4.1.0/`
> 与 FidelityFX SDK 2.0.0 文件；**没有 4.1.0 运行期捕获或参考实现**。
> 仓库 `claims.json` 自身把 `runtime_pass_order` / `runtime_cbv_values` 标为
> `runtime_not_observed`（confidence 0.0），其余多为 `static_inferred`。
> 本笔记把「原始字节/JSON 可复算的事实」与「仓库文档的推断（且多处互相矛盾）」分开标注。

## 0. 结论摘要（TL;DR）

1. **4.1.0 不是在 4.0.2 之上新增 13 层的新网络。** 静态证据（张量表 78 项、权重布局
   130,088B 核心区逐字节对齐、14 个 pass 的 tensor 分组、DXIL 入口命名）都表明：
   4.1.0 的内部模型名是 `fsr4_model_v07_fp8_no_scale`，拓扑仍是
   `7→16→32→64→128→64→32→16→8` 的 14 stage / 39 层 U-Net（与 4.0.2 相同）；
   `27` 是 **13 个 (main, post) 对 + 1 个独立 postpass** 的 shader 入口/派发数，
   不是网络层数。4.1.0 的 `prepass`/`postpass` 即 4.0.2 SDK 的 `pass0`/`pass13`
   重命名并扩展了前/后处理（4.0.2 fp8 SDK 也恰好有 27 个函数：`pass0`、
   `pass0_post`…`pass12`、`pass12_post`、`pass13`）。
2. **精度格式改为 FP8（无 per-tensor scale 张量，`no_scale`），权重从 4.0.2 i8 的
   122 个唯一字节值变为 255 个**；权重 blob 131,072B = 4.0.2 fp8 SDK 的 130,088B
   核心区（同样偏移）+ **888B 新增区** + 96B 零填充。4.1.0 的 888B 新增区并非
   仓库文档所说的「222 FP32」：按字节实测是 **396 个 FP16 + 24 个 FP32 + 64B 零**
   （见 §3.3）。这 888B 是 4.1.0 相对 4.0.2 唯一的新模型数据，由 `postpass` 使用。
3. **权重值与 4.0.2 完全不同**（prefix 128,387/130,088 字节不同，98.69%；
   FP8 区 121,370/122,880 = 98.77%；1,546 个 f32 bias 全部不同），且 preset 从
   6 个独立 blob 收敛为 2 个（5 个 preset 共用 standard，DRS 单独）。
4. **O3 NPU（xmnpu）与 xnnl 目前均无任何 FP8 数据类型/指令/内核**：xmnpu tile
   dtype 只有 u8/f16/f32（`notes/xmnpu-isa-tile-smem.md:177-188`），TMA fmt 1/2/3，
   ALU 只有 f32/f16/int32；xnnl dtype 枚举 0–10 无 FP8（`notes/xnnl-graph-api.md:19`）。
   4.1.0 的权重 FP8 解码 + 网络卷积必须在软件层解决。
5. **可行路线**：
   - **路线 A（推荐先做，风险中）**：查明 FP8 编码（很可能是 E4M3 变体/自定义
     codebook，见 §3.4），**host 离线把 FP8 权重精确解码为 f16 或 f32**，复用
     现有/在研 exactconv、stock conv、dense cvt、elem 内核；先做单 pass 对齐
     （p0/p1/p3）再拼全链。权重静态，离线解码无运行时成本，且 E4M3→f16 无损。
   - **路线 B（bit-exact 目标，风险高）**：若要求与 4.1.0 逐位一致，必须复刻
     4.1.0 内部的 FP8 量化/解码/整数累加/位转换语义（仓库文档称用整数算术构造
     float32 位型、`atomicCompareExchange` 做共享缓冲 I/O），目前没有 4.1.0
     参考输出或运行捕获，无法验证；且 xmnpu 没有 FP8 转换指令，需要自研
     fp8→f16/i8 转换、可能的 256 项 LUT 查表内核与位运算 ALU 链。
   - **离线 FP8→i8 重编码（路线 A′）**：技术上简单，但 4.1.0 无 scale 元数据，
     只能按 per-tensor 统计重新量化，会引入额外精度损失；不建议作为 bit-exact
     路线，仅在追求复用 stock int8 吞吐时作为近似方案评估。
6. **算力/内存**：4.1.0 单帧 1080p 约 **15.46 GMAC = 30.92 GFLOPs**（60fps 时
   1.86 TOPS，纯卷积乘加）；权重 128KB 可常驻；4.1.0 文档给出的 scratch 约
   21MB@1080p、84MB@4K，pass context 984KB；这些在 O3 上需要实测确认。
7. **最大不确定性**：4.1.0 仓库文档多处自相矛盾且是静态推断（例如把 3×3 稠密卷积
   标成 depthwise、声称无 skip、888B 新增区格式两种说法都错）。**必须有
   D3D12/AmdGalaxy 运行期 capture（或在真机 Windows 驱动下抓常量/绑定/输出）
   才能确认 pass 顺序、CBV 常量、FP8 解码语义与输出合成公式。** 在拿到运行期
   证据前，路线 A 的功能性/近似质量评估可行，逐位一致结论不可下。

---

## 1. 材料与证据等级

### 1.1 输入文件（精确路径）

- 静态 RE 仓库：`artifacts/web/fsr4/fsr4-re-4.1.0/`
  - `README.md`、`CURRENT_STATUS.md`、`VALIDATION_STATUS.md`、`claims.json`
  - `spec/`：`pipeline_spec.json`、`blob-format.json`、`tensor-map.json`、
    `dxil-entrypoint-inventory.json`、`pass-static-summaries.json`、
    `pass_structure.json`（以 `pipeline_spec.json` 内嵌为准）、
    `resource-bindings.json`、`analysis/*.json` 等
  - `reports/`：`architecture-map-v410.json`、`00-final-re-report.md` 等
  - `docs/`：`architecture.md`、`shader-internals.md`、`weight-extraction.md`、
    `IMPLEMENTATION_GUIDE.md`、`extra-params-analysis.md`、
    `activation-lut-analysis.md`、`offset-mapping.md`、`static-re-closure.md`
  - `extracted/fp8_weights/`、`extracted/v410_initializers/`、`extracted/v402_initializers/`
  - `extracted/dll/`（DLL 15,605,520B，`fsr_data.dll` 等）
- FidelityFX SDK 2.0.0（含 4.0.2 的 `fsr4_model_v07_fp8_no_scale` 与
  `fsr4_model_v07_i8_*` HLSL 源码）：
  `artifacts/web/fsr4/fsr4-sdk-2.0.0/Kits/FidelityFX/upscalers/fsr4/internal/shaders/`
- 4.0.2 参考与量化结果：`tools/fsr4/model.json`、
  `tools/fsr4/weights/`（78 文件、126,992B、i8_balanced）、
  `tools/fsr4/fsr4_ref.py`、`tools/fsr4/tests/*.npz`
- 现有 O3 移植评估：`notes/xmnpu-fsr402-port.md` 及其引用的
  `notes/xmnpu-stride2-ct2d-design.md`、`notes/xnnl-*`、`notes/xmnpu-isa-*`

### 1.2 证据等级速查

| 结论 | 等级 | 依据 |
|------|------|------|
| 6 个 blob 131,072B、2 个唯一（5+DRS）、md5 | 可复算事实 | `README.md:74-77`、`extracted/v410_initializers/` |
| 78 项 tensor-map、39 f32 bias + 38 FP8 权重 + 1 f16 权重 = 130,088B | 可复算事实 | `spec/tensor-map.json`（与 4.0.2 fp8 SDK 偏移一致） |
| 888B 新增区混合格式（396 f16 + 24 f32 + 64B 零） | 可复算事实（本笔记） | 字节解码，见 §3.3 |
| 27 个 DXIL 入口分类（prepass 1、main 12、post 13、postpass 1） | 可复算事实 | `spec/dxil-entrypoint-inventory.json` |
| 27 派发顺序、pair 结构、30 slot | 仓库静态推断 | `spec/pipeline_spec.json`（`runtime_not_observed`） |
| 4.1.0 = 4.0.2 14 stage 拓扑、prepass≈pass0、postpass≈pass13 | 强静态推断 | 张量表、权重偏移、入口命名对齐 SDK；**未运行验证** |
| FP8 编码为 E4M3/E5M2/自定义、解码用 LUT/位运算 | 推断且文档冲突 | §3.4；无运行期证实 |
| 888B 全部 FP32（extra-params 文档） | **错误** | 字节解码否证 |
| activation 为 ReLU、共享缓冲 I/O 用 atomicCompareExchange | 静态分析较可信 | `docs/activation-lut-analysis.md`（与旧 LUT 说法冲突） |
| pass 顺序、CBV 值、分辨率/preset 选择、输出公式 | **未观测** | `claims.json` runtime_* confidence 0.0 |

### 1.3 仓库文档矛盾清单（引用时需谨慎）

| 文档说法 | 冲突证据 |
|----------|----------|
| `IMPLEMENTATION_GUIDE.md:20`「27-dispatch」含 1 预+24(12×2)+1 后+1 SPD，但 `architecture.md` 计数为 27 循环+RCAS+SPD | `pipeline_spec.json`：main_loop 27、total 30（27 + rcas + spd_auto_exposure + debug_view），条件项另计 |
| `architecture.md` 把 3×3 卷积标为 depthwise、`shader-internals.md` 说 12 个核心 pass | `tensor-map.json`：pass1 3×3 权重 3×3×16×16=2304B（dense）；`tools/fsr4/model.json` 为 14 pass、39 层、有 residual/CT2D；4.0.2 SDK HLSL 实测 groups=1 |
| `README.md` / `weight-extraction.md`：7208B = FP16 biases | 4.1.0 tensor-map 39 个 bias 全为 `Tensor1f`（f32），共 6,184B；另有 1024B pass0 f16 权重 |
| `extra-params-analysis.md`：888B = 222 FP32 | 字节实测 396 f16 + 24 f32 + 64B 零（§3.3） |
| `shader-internals.md`：FP8 LUT + activation 折进 LUT；`activation-lut-analysis.md` 内部曾称 192 项 LUT | 更新后的 `activation-lut-analysis.md`:25-75 推翻：ReLU=FMax、无 LUT、atomicCompareExchange 是相干缓冲 I/O |
| 4.1.0 静态实现说「无 skip connection」 | 4.0.2 model.json 的 p9/p11 有 skip add；4.1.0 tensor-map 保留相同层；`IMPLEMENTATION_GUIDE.md` 自身也提到 temporal/history |

---

## 2. FSR 4.1.0 静态管线拓扑

### 2.1 模型身份与张量

- 内部模型名：`fsr4_model_v07_fp8_no_scale`（所有 DXIL 入口前缀），构建日期
  2026-03-20，git `abd3160`（`docs/architecture.md`）。
- **14 个 stage（pass 0–13）、39 层、78 个权重/偏置 tensor**，与 4.0.2
  `tools/fsr4/model.json` 的 14 pass、39 layer 一一对应：
  `pass0` 1 层；`pass1/2` 各 3 层；`pass3` 1 层；`pass4/5` 各 3 层；`pass6` 1 层；
  `pass7/8` 各 3 层；`pass9` 4 层；`pass10` 3 层；`pass11` 4 层；`pass12` 3 层；`pass13` 4 层。
- 通道/分辨率：`7 → 16 → 32 → 64 → 128 → 64 → 32 → 16 → 8`；
  1080p 下分辨率 `1920×1080 → 960×540 → 480×270 → 240×135 → 480×270 → 960×540 → 1920×1080`。
- 张量格式：`QuantizedTensor4f8_HWNC`（35 个权重）、`QuantizedTensor4f8_HWCN`
  （3 个 transpose 权重）、`Tensor4h_HNWC`（pass0 权重 2×2×7×16，存储 2×2×8×16，1024B）、
  `Tensor1f`（39 个 bias，f32，6,184B）。
- 4.1.0 张量名保留 4.0.2 命名（如 `encoder2_ResidualBlock_0_body_conv_dw_*`，
  但形状 `3,3,16,16` = 稠密 3×3；`bottleneck_ResidualBlock_2_body_spatial_mixing_partial_conv`，
  形状 `3,3,16,32`）。

### 2.2 27 个入口与派发结构

`spec/dxil-entrypoint-inventory.json` 的 27 个唯一入口（可复算）：

- `prepass`：1 个入口 `fsr4_model_v07_fp8_no_scale_prepass`（对应 4.0.2 SDK 的
  `pass0`；SDK `pass0` 为 `Conv2D_k2s2b` 7→16，4.1.0 prepass 还含输入预处理，
  见 §2.4）。
- `main`：12 个入口 `pass1`…`pass12`。
- `post`：13 个入口 `pass0_post`…`pass12_post`（`pass0_post` 紧跟在 prepass 后）。
- `final_postpass`：1 个入口 `postpass`（对应 4.0.2 SDK 的 `pass13`，4.0.2 中为
  `CNB_CT2D` 16→8 输出；4.1.0 额外做输出合成）。
- 观察记录（同 JSON `observations`）：4.1.0 语料中 **没有 `pass13` 主入口**；
  **没有独立 `pass0` 主入口**（`pass0` 只以 `pass0_post` 出现）；`prepass`/`postpass`
  在多个 blob 变体中出现。

`spec/pipeline_spec.json`（仓库静态推断，`runtime_not_observed`）：

- `total_passes = 30`，`main_loop_passes = 27`；另外 3 个条件 pass：
  `27: rcas`、`28: spd_auto_exposure`、`29: debug_view`。
- `thread_group = [32,1,1]`；`quality_presets = 6`；`shared_weights = true`；
  `weight_presets = 2`；`pass_structure.pairs = 13`；`cbv_registers` 每 pass 5–6 个。
- 27 个循环 pass 的 JSON 索引与 pair（按 `index:type`）：
  `0:main pair_0`、`1:post pair_0`、`2:main pair_1`、`3:post pair_1` ……
  `24:main pair_12`、`25:post pair_12`、`26:main pair_13`。
- 与 SDK 函数名对照：`0≈pass0(prepass)`、`1≈pass0_post`、`2≈pass1`、`3≈pass1_post` …
  `24≈pass12`、`25≈pass12_post`、`26≈pass13(postpass)`。这也解释了为什么 `pair_13`
  只有单个 main、没有 post，以及为什么 13 个“对”+1 个单独 pass = 27。
- 每条 main/post 对共用同一 `pair_N`；`pass0_post`/`pass1` 的 cbv 列表在 JSON
  中交替 6/5/6/5…（偶/奇不同）。

### 2.3 权重/初始化容器

- 6 个 preset blob 各 **131,072B**，位于 DLL 内 data 段；`weight-extraction.md`
  给出的 RVA/文件偏移：
  | preset | RVA | 文件偏移 | 唯一性 |
  |--------|-----|----------|--------|
  | quality | 0x91db50 | 0x91c950 | standard（5 preset 共用） |
  | balanced | 0x943cc0 | 0x942ac0 | standard |
  | performance | 0x963d20 | 0x962b20 | standard |
  | ultraperf | 0x8d7570 | 0x8d6370 | standard |
  | native | 0x8fb700 | 0x8fa500 | standard |
  | drs | 0x8b5120 | 0x8b3f20 | DRS 单独（与 standard 96.1% 字节不同） |
- 布局（`docs/weight-extraction.md:47-106`、`spec/blob-format.json`、本笔记字节核验）：
  | 区段 | 偏移 | 长度 | 实际内容 |
  |------|------|------|----------|
  | 核心偏置/首层权重区 | 0..7207 | 7,208 | 1024B f16（pass0 2×2×8×16 权重）+ 6,184B f32（39 个 bias，起于偏移 1024） |
  | FP8 权重区 | 7,208..130,087 | 122,880 | 38 个权重，35 HWNC + 3 HWCN |
  | 4.1.0 新增区 | 130,088..130,975 | 888 | 396 f16 + 24 f32 + 64B 零（见 §3.3） |
  | 零填充 | 130,976..131,071 | 96 | 全 0 |
  - 精确算式：f16 权重 1024 + 39×f32 bias 6184 = 7208；
    7208 + 122880 = 130088；130088 + 888 + 96 = 131072。
  - `extracted/v410_initializers/quality.bin` md5 `6ccdb68fc828e0bef93fa32fd144c4f6`；
    `drs.bin` md5 `8e5c042e0c14cca83d56ed13df5f02dd`。
- **4.0.2 fp8 SDK 对照**：`fsr4_model_v07_fp8_no_scale_quality/initializers.bin`
  （130,088B）md5 `4b92adb2e4634b5020733e30d5a16c90`，与 4.1.0 仓库
  `extracted/v402_initializers/quality.bin` 完全相同。其布局与 4.1.0 前 130,088B
  的 tensor-map 偏移逐项一致（SDK HLSL 中 pass0 weight@0、bias@1024、pass1 weight@7208、
  bias@1088…、decoder2 upscale weight@129576、bias@7168）。这是 4.1.0 与 4.0.2
  fp8 同构的最强证据。
- 注意：4.0.2 i8 权重（`tools/fsr4/weights/`）是另一套 126,992B 容器
  （40×f16 4,112B + 38×i8 122,880B），**不能**与 4.1.0 的 131,072B blob 直接互换。
- 4.1.0 `extracted/fp8_weights/` 的 78 个按 tensor 切分文件不可靠：
  `extracted/extract_weights.py` 对 4.1.0 使用 `fp8_data_offset = 0x46c = 1132`
  （相对 4.0.2 fp8 的 0x0 起点偏移），导致 77/78 个文件与 blob 切片存在 +1132B
  系统偏移、bias 文件格式也不对。做适配应以 **原始 blob + `spec/tensor-map.json`**
  为准，不要用 `fp8_weights/`。4.0.2 的 78 个文件（126,992B）是正确切分的，但那是 i8 权重。

### 2.4 prepass / postpass 的作用（静态文档推断）

- `prepass`（4.1.0 对 4.0.2 pass0 的扩展；`IMPLEMENTATION_GUIDE.md:266-328`、
  `architecture.md:119-134`）：
  - 输入 5 个 SRV：color、motion、depth、history、prev output；CBV slot 1 给坐标
    scale/offset；2D dispatch；每线程处理 2 像素；2×2 双线性采色；8 个运动样本、
    1 个深度样本。
  - PQ（HDR）EOTF 常量：`m1=0.1593017578125`、`m2=78.84375`、`c1=0.8359375`、
    `c2=18.8515625`、`c3=18.6875`、最终缩放 `0.081375`；输出 half4 特征。
  - 推断：在 4.0.2 pass0 的 2×2 stride2 7→16 卷积之外，还融合了色彩/运动/深度
    特征提取（数字来自静态常量扫描，未运行验证）。
- `postpass`（4.1.0 对 4.0.2 pass13 的扩展）：
  - 4 个 SRV、7 个 UAV，137 次 `rawBufferLoad`、1,580 次 `atomicCompareExchange`、
    146 fmul、100 fadd、37 FMax、3 FMin；读额外参数偏移 130304/130944/130960
    （见 §3.3），并读取 temporal history、输出 UVD/色彩合成（`architecture.md`、
    `extra-params-analysis.md`）。
  - 4.0.2 SDK `pass13` 只是 `CNB_CT2D`（16→8, 输出 f16 8ch）；4.1.0 postpass
    显然还包含输出合成（锐化/混合等），但具体数学公式静态文档未完全证实。
- `*_post` 子 pass（`pass0_post`…`pass12_post`）：`IMPLEMENTATION_GUIDE.md:134-140`
    称每个约 124 行、0 数学运算、2 次 `rawBufferStore`，是纯数据重排/散射；4.1.0
    静态 JSON 却给出不同 pass 的函数规模，二者需以原始 DXIL 为准，不能仅信文档。
- 条件 pass：`rcas`（锐化）、`spd_auto_exposure`、`debug_view` 不在 27 主循环内；
  由 quality preset/选项决定是否派发（`pipeline_spec.json`、`architecture.md`）。

### 2.5 数据类型与 FP8 解码（仓库结论及冲突）

- 4.0.2 fp8 SDK 的 HLSL（`Conv2D_k2s2b`、`ConvNextBlock.hlsli` 等，以及
  4.1.0 仓库 `docs/IMPLEMENTATION_GUIDE.md:208-237` 的对照）：
  - 4.0.2 fp8 走硬件 WMMA：权重/输入以 `AmdExtD3DShaderIntrinsicsWaveMatrixDataFormat_FP8`
    做 FP8×FP8→F32，累加后 `CopySat` 回 FP8；`no_scale` 表示无 scale 张量，
    HLSL 里 `quantizationScale` 常量全为 `1.0`（`fsr4_model_v07_fp8_no_scale_passes_1080.hlsl`）。
  - 4.1.0 的入口操作为纯整数/位运算（`docs/shader-internals.md:110-126`：
    "Integer-only computation"；`IMPLEMENTATION_GUIDE.md:217-227`）：
    加载 4 个 packed uint8 → 整数 MAC → 累加值位转（bitcast）为 float32 →
    `FMax(x,0)` → 再 bitcast 回 i32 写缓冲；**没有 WMMA/float 矩阵乘指令**。
  - 更新版 `docs/activation-lut-analysis.md`（2026 静态复核）：
    - 激活是 ReLU：`FMax(x,0)`（DXIL opcode 35）；10/12 核心 pass 有，pass3/6 无；
      pass9 8 处、pass11 4 处（按输入通道循环展开）。
    - `atomicCompareExchange`（DXIL opcode 79）是**相干缓冲 I/O**（共享缓冲的
      无锁读写），不是激活 LUT；region 前缀 0x50/0x51/0x52 对应缓冲。
    - FP8 解码通过整数位运算构造 float32 位型，而非查表；文档明确否定了早期
      “LUT/atomic 查表” 推断。
  - 仓库 `claims.json` 仍有旧条目 `quantization_scheme`（confidence 0.7，称 LUT），
    与 `activation-lut-analysis.md` 冲突；应以更新的静态复核为准并保留不确定性。
- **FP8 格式本身未定论**：`blob-format.json` 只写 `QuantizedTensor4f8`，没有
  E4M3/E5M2 定义；`IMPLEMENTATION_GUIDE.md` 称“codebook index / 256 项”，而
  `activation-lut-analysis.md` 称无 LUT、用整数构造 f32；本文 §3.4 的字节统计
  对 E4M3FN/E5M2 的 NaN 编码提出反证。需要运行期/反汇编确定解码公式。

---

## 3. 与 FSR 4.0.2 的差异（逐项）

### 3.1 拓扑与入口

| 项目 | 4.0.2 i8_balanced（当前可运行 port 目标） | 4.0.2 fp8 SDK | 4.1.0（静态） |
|------|------------------------------------------|---------------|---------------|
| 模型名 | `fsr4_model_v07_i8` | `fsr4_model_v07_fp8_no_scale` | `fsr4_model_v07_fp8_no_scale` |
| 网络 | 14 pass / 39 层 | 14 pass / 39 层 | 14 stage / 39 层（张量表与权重对照） |
| 入口/派发 | 27 函数（pass0..13 + 13 posts） | 27 函数（pass0..13 + 13 posts） | 27 入口：prepass + pass1..12 + 13 posts + postpass |
| 入口命名差异 | pass0, pass13 | pass0, pass13 | pass0→prepass、pass13→postpass；其余不变 |
| 长宽/通道 | 7→16→32→64→128→64→32→16→8 | 同左 | 同左；tensor-map 保留相同 tensor 名 |
| 新拓扑 | — | — | **无**（27 不是层数；prepass/postpass 融合前/后处理） |

### 3.2 权重容器/布局

| 项目 | 4.0.2 i8 | 4.0.2 fp8 | 4.1.0 |
|------|----------|-----------|-------|
| 权重文件总大小 | 126,992B（40 f16 + 38 i8） | 130,088B（1 f16 + 39 f32 + 38 f8） | 131,072B（上述 130,088 + 888 + 96 pad） |
| 权重数据量 | 122,880B i8 | 122,880B fp8 | 122,880B fp8 |
| bias 格式/大小 | 39×f16（另 pass0 权重 f16） | 39×f32 = 6,184B | 39×f32 = 6,184B（tensor-map 证实） |
| 唯一字节值（FP8/i8 区） | 122 | 122（4.0.2 fp8 与 i8 权重字节是否相同未直接核验） | **255**（全部非零值都有） |
| 新增区 | 无 | 无 | 888B（364 f16 + 24 f32 + 64B 零；见 §3.3） |
| 权重布局 | 38 文件，HWNC/HWCN | 与 4.1.0 前 130,088B 同偏移 | tensor-map 偏移与 SDK fp8 HLSL 一致 |
| preset | 6 个独立 | 6 个（quality 等） | 2 个唯一（5 共用 + DRS） |

- 4.1.0 与 4.0.2 fp8 的 quality 权重**并非微调**：质量字节差异 128,387/130,088
  （98.69%）；FP8 区 121,370/122,880（98.77%）；bias 1,546/1,546（100% 不同）；
  零字节从 798 增至 2,684；唯一值 122→255。DRS 与 standard 间差异 96.1%（仓库文档）。
- 含义：不能把 4.0.2 已提取的 i8/fp8 权重直接用于 4.1.0，必须从 4.1.0 的
  `quality.bin`/`drs.bin` 重新提取并解码。

### 3.3 888B 新增区（本笔记字节核验，纠正仓库两处说法）

`extracted/v410_initializers/quality.bin[130088:130976]`（drs 同结构、值不同）按字节解码：

| 偏移（相对文件） | 大小 | 解释 | quality 示例/统计 |
|------------------|------|------|-------------------|
| 130088..130303 | 216B | 108×f16 | 全部有限，quality 范围 -0.2223..0.4128；drs -0.518..0.354 |
| 130304..130367 | 64B | 16×f32 | quality: `[0.04754639, 0.03961182, 0.02958679, -0.15844727, 0.30029297, 0.03952026, 0.05609131, -0.02116394, 0.03848267, -0.06689453, -0.0748291, 0.04608154, -0.10900879, -0.00292206, -0.15783691, -0.08435059]`；drs 不同 |
| 130368..130431 | 64B | 32×f16 零 | 全 0 |
| 130432..130943 | 512B | 256×f16 | 全部非零有限；quality -0.4495..0.525；drs -0.416..0.5176 |
| 130944..130975 | 32B | 8×f32 | quality: `[0.11090088, -0.40600586, -0.19165039, 0.02244568, -0.00767136, 0.03753662, -0.11724854, -0.13183594]`；drs 不同 |
| 130976..131071 | 96B | 零填充 | — |

- 合计 **364 个 f16（728B）+ 24 个 f32（96B）+ 64B 零 = 888B**（非 222 f32，也非 444 f16）；
  v410 区非零字节 798/888。DRS 至少 f32 行不同（130304、130944 等），说明
  这部分承担 preset 相关参数（很可能输出合成/曝光/色调）。
- `extra-params-analysis.md` 称 postpass 读 130304、130944、130960（恰为本表
  第 2 个 64B 区的第一个 f32、第 5 个 32B 区的第 1/第 3 个 f32），与混合格式
  相容；文档把整段当 222 f32 属于宽度误判。其作用（输出色彩/曝光/混合系数）
  尚未静态证实。

### 3.4 FP8 字节统计与格式线索

> **task-23 复核更新（2026-12-18）**：完整分析见 `notes/xmnpu-fp8-analysis.md`，
> 工具 `tools/xmnpu_fp8_decode.py` / `tools/test_xmnpu_fp8_decode.py`（selftest+10 测试 PASS）。
> 关键修正见下方「FP8 解码结论」。

对 4.1.0 quality FP8 区（122,880B）的独立统计：

- 唯一值 255（0x00–0xFF 中仅缺 0xd2）；零字节 2,684；最高频值：
  `0x00`(2684)、`0x21`(2551)、`0xa1`(2455)、`0x20`(2332)、`0x19`(2314)、
  `0x99`(2268)、`0xa0`(2264)、`0x9a`(2179)、`0x22`(2149)、`0x1a`(2095)、
  `0xa2`(2094)、`0x9b`(2008)。
- 出现 `0x7f`(3)、`0xff`(5)、`0xfe`(1)、`0x7e`(4)；若按标准 E4M3FN（`0x7f/0xff`
  为 NaN）或 E5M2（`0x7d..0x7f/0xfd..0xff` 为 NaN）解码，权重中不应出现 NaN；
  因此要么使用无 NaN 的自定义 FP8/E4M3 变体（如把 0x7f 当 240 等），要么这些
  值是 FP8 位型在特殊处理下不参与乘法。**4.0.2 fp8 SDK 用硬件 WMMA FP8 格式**
  （`AmdExtD3DShaderIntrinsicsWaveMatrixDataFormat_FP8`），但该格式具体 NaN/饱和
  定义未在文档中给出。
- 符号位比例约 0.493，符合有符号对称分布；4.1.0 权重 blob 内没有独立的
  per-channel/per-tensor scale 张量（`weight-extraction.md:130` 猜测 255 个
  唯一值可能暗示 per-channel scale，但 78 个 tensor 的清单没有 scale 项；需
  确认 scale 是否由 888B 新增区/运行时 CBV 提供）。要确认编码，需要：读 4.1.0
  解码整数运算的完整公式，或 D3D12 capture
  对照已知输入输出。

**FP8 解码结论（task-23，按标准表复算）**：

- **4.0.2 SDK fp8（`fsr4_model_v07_fp8_no_scale`）= OCP E4M3FN**：权重区 122,880B
  E4M3FN 解码 unique=122、NaN/Inf=0、absmax=1.625、std=0.126293、zero=984，
  分布合理；SDK HLSL 直接用 `AmdExtD3DShaderIntrinsicsWaveMatrixDataFormat_FP8`
  （RDNA4 WMMA FP8，即 E4M3FN）；6 个 fp8 preset 与 `v402_initializers` 对应
  md5 逐字节一致。E4M3FN 有限值可无损由 f16 表示，故 4.0.2 fp8 权重可离线
  FP8→f16/f32 复用现有内核。
- **4.1.0 不能按「4.0.2 偏移 + 标准 E4M3FN」直接解码**：同区域 E4M3FN 得到
  unique=255（缺 0xd2）、**NaN=8**（0x7f×3、0xff×5）、absmax=448、std=8.754；
  DRS 为 unique=256、NaN=9；e5m2 下另有 8 Inf/19 NaN；e4m3_ext（exp=15 有限，
  max 480）则无 NaN 但 std=9.57。按 4.0.2 tensor-map 分块时，部分张量正常
  （max≈0.25–0.375）而部分离谱（max 240–384），说明偏移错位或运行时 per-tensor
  scale 未知，不能直接当 E4M3FN 权重用。
- **88B 头异常**：`quality.bin[7208:7296]` 按 f32 恰为 6 个非零
  `[0.0352478,-0.0276337,-0.0504150,0.0051117,0.0033569,0.0260010]` + 16 个 0，
  概率上不可能是 FP8 巧合；且 `reports/v410_independent_offsets.json` 记 pass2
  首个 weight 偏移为 **7296**（非 7208）。进一步支持 4.1.0 权重起点/布局与
  4.0.2 不同（`docs/offset-mapping.md` 自己也声明 4.1.0 偏移来自未验证假设）。
- 4.1.0 与 4.0.2 fp8 权重逐字节相同仅 1.28%（任意平移仍 ~1.24–1.28%），无简单
  重排/循环移位关系。
- 4.1.0 仓库文档冲突：`docs/IMPLEMENTATION_GUIDE.md:208-230` 称为「最接近的解释，
  需 dedicated proof」，且仓库 `claims.json` 将运行时顺序/CBV 值标为
  `runtime_not_observed`（confidence 0.0）；因此 4.1.0 编码（E4M3 变体 vs 自定义
  codebook vs scale）仍属**未决**，需要读 DXIL 完整解码公式或 D3D12 capture。

### 3.5 其他差异

- 4.1.0 多了 prepass 的颜色空间/运动/深度输入与 postpass 的输出合成、temporal
  history；4.0.2 fp8 SDK 的 pre/post 主要在 HLSL wrapper/RCAS/SPD 中。
- 4.1.0 无 WMMA 指令（静态），改为整数/位运算；4.0.2 fp8 用硬件 WMMA；4.0.2 i8
  用 `dot4add_i8`/整数 MAC（与 4.1.0 的核心整数 MAC 更多相似）。
- 精度基准：现有 4.0.2 参考是 `tools/fsr4/fsr4_ref.py` + `tools/fsr4/tests/*.npz`；
  4.1.0 **没有**对应的 fp32/f16/int8 参考模型或测试图输出。要用 PSNR/SNR 评估
  4.1.0 移植，需要先补 4.1.0 的可信参考（例如基于权重解码 + 静态确定公式实现，
  或 Windows 驱动捕获）。

---

## 4. O3 NPU（xmnpu）/ xnnl 的 FP8 支持现状

核查范围：`notes/xmnpu-isa*.md`、`notes/xnnl*.md`、`tools/xmnpu_kernels*.py`、
`tools/xmnpu_asm.py`、`tools/xnnl*`、`notes/xmnpu-exact-conv.md` 等。

### 4.1 指令集/内核层（xmnpu）

- **无 FP8 dtype 码**：tile/load-store dtype 表（`notes/xmnpu-isa-tile-smem.md:177-188`）
  与 `notes/xmnpu-isa-draft.md` 只有：
  | dtype | 702/02 b4? code | a00/a20 b4/b3 | TMA fmt |
  |-------|-----------------|---------------|---------|
  | u8 | 0 | b4=0x30 / b3=1 | 1 |
  | f16 | 1 | b4=0x50 / b3=2 | 2 |
  | f32 | 2 | b4=0x00 / b3=4 | 3 |
  - 8B（b4=0x10/b3=8）与 16B（b4=0x20/b3=0x10）宽度类在 ISA 表里存在但未在
    kernels 中验证，且也无 FP8 语义。
- ALU 系列只有 f32（0x602/0x700/0x756/0x758 等）、f16（0x600/0x700/0x744 等）、
  int32（0x602 的 0e–11/14–19 等）和位运算子集（0x602/30 AND、31 OR；其余未证实）；
  没有 `f32→fp8`/`fp8→f32` CVT 指令，也没有 FP8 类型说明。`grep -rniE "fp8|e4m3|e5m2|float8"`
  在 `notes/xmnpu-isa*.md`、`tools/xmnpu_kernels*.py`、`tools/xmnpu_asm.py` 中 0 命中。
- 现有内核资产：
  - self-built assembler/kernels：`tools/xmnpu_asm.py`、`tools/xmnpu_kernels.py`
    （copy/fill/ALU 23 kernels）、`tools/xmnpu_kernels_dense.py`（f16/f32/s8/u8
    dense 转换 5 内核）、`tools/xmnpu_kernels_phase.py`（f16 2×2 相位拆/交错）、
    `tools/xmnpu_kernels_exactconv.py`（f16/f32 输入、s8/f16 权重、CT2D 支持）、
    `tools/xmnpu_kernels_elem.py`、`tools/xmnpu_kernels_param.py`。
  - stock 二进制：`artifacts/xmnpu/quantraw/quant.elf`（16 个量化内核）、
    `artifacts/xmnpu/kernels/exact_ct2d.elf` 等；`notes/xmnpu-fsr402-port.md`
    的能力表是 4.0.2 i8 移植的主依据。
- 结论：**xmnpu 无法直接执行 FP8 张量**；若 FP8 仅作为权重存储，可离线/
  host 侧转成 f16/f32（f16 可精确表示所有 3-bit 尾数的 FP8 值）；若中间激活也
  是 FP8，则需要新增 fp8↔f16/f32 转换内核，或在软件里用整数位运算重建。

### 4.2 xnnl / 图编译器层

- **无 FP8 dtype**：`notes/xnnl-graph-api.md:19` 的枚举为
  `0 FLOAT, 1 HALF, 2 INT4, 3 UINT4, 4 INT8, 5 UINT8, 6 INT16, 7 UINT16, 8 INT32,
  9 UINT32, 10 INT64`；没有任何 FP8 类型或算子。
- 定点/浮点算子支持（`notes/xnnl-ops-probe2.md:20-27`、graph API 笔记）：
  - conv：fp16/int8 可用（`convSplitHW`）；depthwise conv 仅 FLOAT 且探针中有
    不可用情况；分组 i8 通过 QLinearConv 展开已验证 5 例真机 PASS。
  - pad：FLOAT/HALF（WRAP 等）；concat：仅 FLOAT；activation：FLOAT/HALF；
    quantize：FLOAT/HALF→INT8/UINT8/INT16/UINT16（round_half_away + clamp，scale
    为除数）；gather（含 i8/float）；scatterNd 支持 i8/uint8；transpose 图接口
    当前不通（rc=3，底层 kernel 存在）；matmul 支持 HALF/INT8/UINT8/INT16/UINT16，
    M≤32768。
  - 无 FP8 转换、无 FP8 conv/matmul、无 FP8 量化算子。
- 现有 FSR4.0.2 GPU 端参考（`tools/fsr4/fsr4_ref.py`、`model.json`）是 i8 域，
  4.1.0 重新量化到 i8 时只能另写参考与指标。

---

## 5. 1080p 资源与算力估算

### 5.1 卷积 MAC 数（按 4.0.2/4.1.0 同构张量形状，1080p）

| pass | 卷积/块 | 输入→输出（ch, res） | MAC 数 |
|------|---------|----------------------|--------|
| p0 | encoder1 2×2 stride2 conv 7→16 | 7,1920×1080→16,960×540 | 232,243,200 |
| p1 | convnext 3×3 16→16 + 1×1 16→32 + 1×1 32→16 | 960×540 | 1,725,235,200 |
| p2 | 同上 | 960×540 | 1,725,235,200 |
| p3 | 2×2 stride2 16→32 | 960×540→480×270 | 265,420,800 |
| p4 | partial 3×3 32→16(g=1 dense) + 1×1 32→64 + 1×1 64→32 | 480×270 | 1,128,038,400 |
| p5 | 同上 | 480×270 | 1,128,038,400 |
| p6 | 2×2 stride2 32→64 | 480×270→240×135 | 265,420,800 |
| p7 | partial 3×3 64→32(g=2) + 1×1 64→128 + 1×1 128→64 | 240×135 | 829,440,000 |
| p8 | 同上 | 240×135 | 829,440,000 |
| p9 | FNB 64→128→64 + partial 3×3 + CT2D 64→32 | 240×135→480×270 | 1,094,860,800 |
| p10 | partial 3×3 32→16 + 1×1 32→64 + 1×1 64→32 | 480×270 | 1,128,038,400 |
| p11 | CT2D 32→16 (+FNB) | 480×270→960×540 | 1,393,459,200 |
| p12 | convnext 16→16→32→16 | 960×540 | 1,725,235,200 |
| p13 | convnext + CT2D 16→8 | 960×540→1920×1080 | 1,990,656,000 |
| **合计** | **14 pass / 39 层** | | **15,460,761,600 MAC ≈ 15.46 GMAC = 30.92 GFLOPs** |

- 60fps 时纯卷积需求 ≈ 0.9276 TMAC/s = **1.855 TOPS**（乘加按 2 FLOP 计）；
  prepass/postpass/元素算子/转换算子未计入。
- 上述与 4.0.2/4.1.0 同构；4.1.0 的 tensor-map 形状一致，故数值可复用。

### 5.2 内存/带宽（4.1.0 文档与本笔记估算）

- 权重：131,072B（128KB）/preset，可常驻片上/固定缓冲。
- 主特征图（f16 计，1080p）：`1920×1080×8×2B = 33.18MB`（输入/输出各）；
  `960×540×16×2B = 16.59MB`；`480×270×32×2B = 8.29MB`；
  `240×135×64×2B = 4.15MB`；若内部 FP8（1B）则各减半。
- 4.0.2 `model.json` 的 `scratch_bytes = 20,736,000`；4.0.2 fp8 SDK `Scratch memory`
  20,880,256B（19.9MiB）；4.1.0 `architecture-map-v410.json` 估约 **21MB@1080p、
  84MB@4K**（随分辨率线性），pass context 36,456B×27=984KB，InitializerBuffer
  131,072B（`architecture.md:146-160`）。这些是 D3D12 端布局，O3 上需重新规划。
- O3（xmnpu）实测限制：TMA load/store 窗口 8KB/arg、block=512 通道、vreg 上限、
  无 stride2/CT2D 硬件、gather K≤64；4K 下必须分块/多次派发，软件调度开销
  可能远高于 1.86 TOPS 卷积本身。

### 5.3 1080p 下所需新内核/能力清单（相对现有资产）

| 能力 | 4.1.0 中位置 | 现有可复用 | 缺口/风险 |
|------|--------------|------------|-----------|
| FP8 权重解码 | 全部卷积 | 无 FP8 指令/CVT | host 离线 decode 到 f16/f32（推荐）；若要片上解码需新 kernel/位运算链 |
| FP8 激活量化/解码（若内部激活 FP8） | 每个 pass 输出/输入 | dense cvt 只有 f16/f32/s8/u8；quant 只有 f16/f32→i8 | **最大缺口**：f32→fp8（含舍入/saturate）、fp8→f32 或 fp8→f16 内核；先确证 4.1.0 激活存储格式 |
| 1×1 / 3×3 稠密卷积（i8/f16/f32） | p1/p2/p4/p5/p7/p8/p10/p12 | stock conv i8/f16（SDP 支持 i8），自研 exactconv（f16/f32 输入、s8/f16 权重） | 4.1.0 若走 f16 路线：exactconv 已能精确做 f32 累加，但 27MB 级中间张量/通道 128 需要分块；stock f16 忽略 SDP 需链 elem/quant |
| 分组/partial 3×3（g=2 等） | p4/5/7/8/10 的 partial conv | stock i8 group 已验证 | exactconv 无 groups；需扩展或拆分；pass7/8 64→32 g=2 |
| 2×2 stride2 卷积（4 相位） | p0/p3/p6 | `notes/xmnpu-stride2-ct2d-design.md`：4 相位 1×1 分解已离线精确；p0 真机 f16 129/10240 1-LSB；p3/p6 direct 需 f32/int32 自研 | 需自研 f32/int32 相位累加 conv（exactconv 仅 1×1/无 stride）；相位抽取 phase_deint 目前仅 f16 且 W*C≤2048，1080p 需分块/新内核 |
| ConvTranspose2x2 stride2 | p9/p11/p13 | CT2D exactconv（4 相位 OC=4*cout + gather 交错，W2≤32 真机 exact）；全分辨率 K≤64 需列分块 | 全宽 1080p 需要分块拼接/新写回内核；p9/p11 skip+量化、p13 epilogue 已有 4.0.2 方案可借鉴 |
| 残差 Add / skip / 量化链 | p9/p11、各块残差 | 图节点 tile_add_f32、elem_affine/mul_f32、stock_quant、dense cvt | i8/f16 混合域的舍入需精确建模；4.1.0 若 FP8 域则需 fp8 量化语义 |
| ReLU | 10/12 核心 pass | elem/stock quant 可带 ReLU？图接口 activation 仅 f32/f16；stock i8 SDP 的激活支持有限 | 需确认 4.1.0 ReLU 在哪个域执行（FMax on f32）；像素级融合到卷积 epilogue 可省带宽 |
| 前处理 prepass（PQ/运动/深度/双线性/特征提取） | prepass | 无；xmnpu 可做 f32/f16 逐像素 kernel，但 bilinear 采样/多个 SRV 需要 gather/TMA 技巧 | 需要新增输入布局/多张量方案；语义需静态/运行确认 |
| 后处理 postpass（输出合成/888B 参数/temporal history） | postpass | 无 | 需先解码 888B 混合格式语义 + 输出公式；4.1.0 新内容的主要不确定性 |
| 27 派发调度 | 全链 | 图编译器已有 phase/exactconv/CT2D 节点；单 pass 1280×720 等 | 27+ 节点图、每 pass 中间缓冲（1080p 需 ~21MB）、多次 kernel launch 开销；需帧时间预算与 fusion |
| 输出 8ch fp16 | p13/postpass | dense f32→f16、elem | 若 4.1.0 最终输出含 temporal/RCAS，需按文档补流程 |

---

## 6. 可行路线、风险与建议

### 6.1 路线 A：FP8 权重离线解码 → f16/f32 复用现有/在研内核（推荐起步）

- 步骤：
  1. **确定 FP8 编码**：用 4.1.0 blob 字节 + 4.0.2 fp8 HLSL/4.1.0 静态公式对照，
     枚举候选编码（E4M3FN/E4M3 无 NaN 变体/E5M2/自定义 256 codebook），验证
     4.0.2 fp8（已知 SDK 格式）与 4.1.0 的唯一值集合/分布；或通过 D3D12 capture 校准。
  2. Host 离线把 `quality.bin`/`drs.bin` 的 122,880B FP8 权重解码成 f16（无损）
     或 f32，偏置 39×f32 直接使用；保留 888B 解析结果供 postpass。
  3. 按 4.0.2 `tools/fsr4/model.json` 的 14 pass 结构，写 4.1.0 参考实现
     （先 fp32 权重/激活，输出与 4.0.2 参考仅用于质量基线；4.1.0 无参考，需
     自建/捕获）；建立 PSNR/SNR 指标。
  4. 单 pass 先跑通：p0（prepass 核心 2×2 stride2 conv 7→16）、p1/p2（3×3+1×1
     residual block）、p3（stride2 16→32），复用 exactconv/stock/dense cvt/phase，
     与自建 fp32 参考对比，量化 f16/f32 近似误差（参考 4.0.2 经验：f32sum 除 p6
     0/3 与 p13 ≤1ulp 外 exact；f16 路径 PSNR 88–90dB 单 pass）。
  5. 全链编排（27 pass + prepass/postpass 的简化版），评估 1080p 端到端帧时间与
     内存；再决定是否投入路线 B。
- 风险：
  - 4.1.0 内部激活可能也是 FP8，跳过 FP8 量化（用 f16 激活）会累积误差；
    需要先明确激活数据类型，必要时新增 fp8 转换内核（路线 B 的一部分）。
  - 4.1.0 prepass/postpass 的语义未知，先用 4.0.2 相同边界（直接 7ch 输入→
    网络→8ch 输出 + 简单上采样）做功能验证，不代表最终画质。
  - 权重 FP8 解码公式若错（尤其 0x7f/0xff 等异常码），会全链偏差；必须有验证手段。
- 工作量：中等；可直接复用 kc-asm 已有的 exactconv/phase/dense/elem/quant 与
  kc-conv 的 stock conv、ct2d、gather 基础。

### 6.2 路线 B：在 O3 上复刻 4.1.0 FP8 语义（bit-exact）

- 需求：FP8→f32/f16 解码（权重 + 激活）、f32→FP8 量化/舍入、整数/位运算
  复现、按 FMax 的 ReLU、共享缓冲/atomic 等价（xmnpu 无共享内存原子，需重构
  数据流）、prepass/postpass 完整数学。
- 风险/成本：高；无 4.1.0 运行时参考，无法验证 bit-exact；xmnpu 无 FP8 指令、
  无直接 f32→FP8、无 FPU 融合 FMA；整数位运算链（构造 f32、饱和）每条通道需
  多个 ALU，性能可能远低于 1.86 TOPS 目标；不推荐作为第一阶段。
- 若业务要求逐位 4.1.0，应先做运行期 capture 与反汇编/DXIL 比对（见 §7）。

### 6.3 路线 A′：离线 FP8→i8 重编码，复用 stock int8 conv

- 优点：复用已跑通的 i8 stock conv / SDP / 分组卷积，硬件效率高。
- 缺点：4.1.0 无 scale 元数据，per-tensor 重新量化必引入额外误差；i8 范围
  [-127,127]/[-128,127] 与 FP8 动态范围不同，需 clipping；与 4.0.2 的参考
  对齐机制（per-pass scale）无 4.1.0 对应值；除非只追求视觉近似且接受与
  4.1.0 差距，否则不建议作为首次移植方案。可作为性能上限探针。

### 6.4 关键风险清单

1. **无运行期证据**：所有拓扑/派发/常量/输出公式均为静态推断，仓库自身
   多处矛盾（§1.3）；27 派发顺序、CBV、preset/分辨率分支未观测。
2. **FP8 格式未定论**：E4M3/E5M2/自定义未知，0x7f/0xff 出现；解码与饱和
   规则直接决定权重值。
3. **激活域未知**：4.1.0 文档只在权重/整数算术层面给线索；若激活为 FP8，
   xmnpu 缺转换内核；若激活为 f16/f32，则路线 A 大幅简化。
4. **prepass/postpass 新逻辑**：5 SRV、PQ、运动/深度/history、888B 混合参数、
   输出合成，均无可用参考；1080p/4K、6 preset 差异未验证。
5. **O3 硬件缺口**：无 FP8；无 stride2/CT2D；TMA 8KB 窗口；gather K≤64；
   无共享内存原子/复杂背包；软件调度 27 pass 的开销可能吞掉算力估算优势。
6. **无 4.1.0 参考输出**：需要自建参考或 Windows capture 才能建立 PSNR/SNR
   与回归测试；4.0.2 的 `tools/fsr4/tests/*.npz` 不能当作 4.1.0 参考。
7. **许可/来源**：DLL/权重是闭源逆向材料；笔记只做技术评估，不外分发权重
   或反编译产物。

---

## 7. 明确未解问题（需要后续验证）

1. 4.1.0 内部激活/中间特征到底存为 FP8（1B）还是 f16/f32？来自哪个静态证据
   或 capture？（文档未明确；4.0.2 fp8 SDK 为 FP8 激活）
2. FP8 的确切编码与解码公式（E4M3/E5M2/自定义，0x7f/0xff/0xfe/0x7e 的语义，
   是否 per-channel/per-tensor 隐式 scale，是否存在饱和舍入）。
3. prepass 与 4.0.2 pass0 的关系：是否确实包含 2×2×7→16 卷积；输入特征布局
   （5 SRV、half4、2 像素/线程）与输出缓冲格式。
4. postpass 的完整数学：888B 各区（108+16+256+8 数值）的用途、temporal history
   如何混合、是否等价 4.0.2 pass13 + RCAS/输出转换。
5. 27 派发的真实执行顺序（pipeline_spec 静态推断 vs 运行时绑定），以及
   resolved quality preset/分辨率如何选择 pre/post/native/DRS 权重。
6. 4.1.0 quality/drs 两个权重 blob 与 6 preset 的映射（哪些 preset 用 drs）。
7. 4.1.0 是否有与 4.0.2 相同的 residual skip（4.1.0 文档称无，但张量层保留
   FNB/CT2D 结构）；需要 DXIL 数据流或运行验证。
8. O3 自研 B 路线是否可行：xmnpu 能否用现有 ALU 高效实现 fp8 解码/量化、
   位运算、FMax；需要微基准。
9. 1080p/4K 下 21MB/84MB scratch 与 O3 可用内存/带宽是否匹配；27 pass 全链
   最坏帧时间未知。
10. 4.1.0 权重提取脚本偏移 bug（extract_weights.py 的 +1132B）是否影响仓库
    reports 中的量化结果（本文已用原始 blob 独立复核，但仓库报告数字需重算）。

---

## 8. 后续任务拆分建议

- **T1（小，先做）FP8 编码鉴定与权重解码器**：输入
  `artifacts/web/fsr4/fsr4-re-4.1.0/extracted/v410_initializers/*.bin` +
  `spec/tensor-map.json`；输出离线解码验证脚本与 f16/f32 权重表；
  用 4.0.2 fp8（已确认硬件格式的 SDK 权重）作对照集；检查 0x7f/0xff 行为、
  量化误差、per-channel scale 假设。交付 `notes/` 附属摘录即可，不动 tools/
  （本任务写范围之外）。
- **T2（中）4.1.0 参考实现与质量基线**：在自建参考中实现 14 pass 的 fp32/f16
  解码权重版本（+ 888B 解析试验），生成 1080p 单帧测试（输入可用 4.0.2 测试图
  或自制）；建立 PSNR/SNR 与每 pass 差异表；若拿到运行期 capture 则替换为
  真实参考。输出 4.1.0 权重/tensor 流程说明与误差预算。
- **T3（中）O3 内核缺口补齐**：
  - 若激活为 FP8：新增 fp8→f16/f32 与 f32→fp8 转换 kernel（可先近似/查表）；
  - 若无 FP8 激活：验证 f16/f32 exactconv 对 4.1.0 权重的精度；
  - 复用/扩展 stride2 4 相位 conv（p0/p3/p6）、CT2D（p9/p11/p13）、
    分组 conv（p4/5/7/8/10）、prepass/postpass 简化版。
- **T4（中）全链 1080p 编排与性能**：用 4.0.2 已有图编译器/计划框架跑
  4.1.0 结构（占位 pre/post），测帧时间、内存峰值、内核 launch 次数；
  评估 4.1.0 add-on（pre/post）成本；决定是否值得 B 路线。
- **T5（依赖外部）D3D12 / AmdGalaxy 运行期 capture**：确证 pass 顺序、CBV
  常量、FP8 解码、prepass/postpass 公式与输出；在此之前 T2–T4 只能给出
  近似/功能性结论。
- **T6（文档修复）**：修正 4.1.0 静态仓库的明显错误（tensor-map bias f32、
  888B 混合格式、27 入口≠27 层、depthwise 标注、无 skip 说法），并在集成前
  建立“以原始 JSON/字节为准”的校验脚本。

---

## 9. 引用索引（按主题）

- 4.1.0 资产与能力声明：`artifacts/web/fsr4/fsr4-re-4.1.0/README.md:74-85`、
  `CURRENT_STATUS.md:15-22`、`claims.json`
- 派发/入口：`artifacts/web/fsr4/fsr4-re-4.1.0/spec/pipeline_spec.json`、
  `spec/dxil-entrypoint-inventory.json`、`docs/architecture.md:119-134`
- 权重布局：`spec/tensor-map.json`、`spec/blob-format.json`、
  `docs/weight-extraction.md`、`docs/offset-mapping.md`、
  `extracted/v410_initializers/{quality,drs}.bin`、
  `artifacts/web/fsr4/fsr4-sdk-2.0.0/.../fsr4_model_v07_fp8_no_scale_quality/initializers.bin`
- 888B 新增区：`docs/extra-params-analysis.md:1-118`（与本文字节表对比）、
  `docs/IMPLEMENTATION_GUIDE.md:266-328`
- FP8/激活语义：`docs/activation-lut-analysis.md:25-75,117-140`、
  `docs/shader-internals.md:80-126`、`docs/IMPLEMENTATION_GUIDE.md:208-237`
- 4.0.2 对照：`tools/fsr4/model.json`、`tools/fsr4/fsr4_ref.py`、
  `tools/fsr4/weights/`、`notes/xmnpu-fsr402-port.md:43-56`
- O3 ISA/xnnl：`notes/xmnpu-isa-tile-smem.md:123,177-188`、
  `notes/xmnpu-isa-draft.md`、`notes/xnnl-graph-api.md:19`、
  `notes/xnnl-ops-probe2.md:20-27`

---

*本文所有 4.1.0 静态数字均可用 `tools/mlvenv/bin/python` 对
`artifacts/web/fsr4/fsr4-re-4.1.0/` 下原始 JSON/二进制复算；对仓库文档
推断的标注见 §1.2–§1.3。*
