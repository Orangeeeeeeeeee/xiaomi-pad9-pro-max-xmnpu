# FSR4 INT8 → TOSA → VGF 管线验证记录

日期：2026-12-16（Asia/Shanghai）｜负责人：lead（task fsr4-tosa / fsr4-ref）

## 1. 产物与用法

| 文件 | 作用 |
|---|---|
| `tools/fsr4/model.json` + `weights/` | web-intel 从 SDK 4.0.2 FSR4 INT8 HLSL 提取的 14-pass IR、78 个权重文件（356 KB）、逐层 scale/bias/残差/跳连元数据 |
| `tools/fsr4/fsr4_ref.py` | 黄金参考（与 HLSL 语义对齐的 NumPy 实现；已通过 `--verify` 与 GLSL/Vulkan 参考逐位一致） |
| `tools/fsr4/lower_tosa.py` | FSR4 14-pass → 单模块 TOSA MLIR 降级器；`--h --w --out` 导出任意分辨率 |
| `tools/fsr4/nxhost.py` | Model Converter → VGF → Scenario Runner（Lavapipe + Arm ML 仿真层）host 运行封装 |
| `tools/fsr4/validate_tosa.py` | 逐 pass 验证 + 链式验证（对照 `fsr4_ref` NPZ） |
| `tools/fsr4/run_full.py` | 单模块整模型验证，可同时导出 `.tosa.mlir` / `.vgf` / 验证 JSON |
| `tools/fsr4/tests/fsr4_ref_64x40_seed0.npz`、`fsr4_ref_320x240_seed7.npz` | 64×40、320×240 参考输入/各 pass 输出 |
| `out/fsr4_yingtian/` | 交付：1080p / 320×240 的 TOSA MLIR、VGF、验证 JSON、manifest |

复现命令：

```bash
# 1080p：生成 TOSA MLIR、编译 VGF，并跑整链 host 验证
tools/mlvenv/bin/python tools/fsr4/run_full.py \
  --ref /tmp/fsr4_ref_1080p_seed0.npz --workdir /tmp/tosaval/full_1080p \
  --emit-mlir out/fsr4_yingtian/fsr4_1080p.tosa.mlir \
  --emit-vgf  out/fsr4_yingtian/fsr4_1080p.vgf \
  --report    out/fsr4_yingtian/validation_1080p.json

# 逐 pass 验证（40x64）
tools/mlvenv/bin/python tools/fsr4/validate_tosa.py \
  --ref tools/fsr4/tests/fsr4_ref_64x40_seed0.npz --h 40 --w 64 \
  --passes 0,1,2,3,4,5,6,7,8,9,10,11,12,13 --workdir /tmp/tosaval --chain
```

工具链（宿主机 x86_64）：`tools/model-converter`（Arm ML for Vulkan 0.10.0 / 离线包，TOSA 1.0+1.1.draft → VGF b21091b）、`nx/hostrun.sh`（Lavapipe + `libVkLayer_ML_Graph_Emulation`/`Tensor_Emulation`）、`tools/sr10`、`tools/emul10`、`tools/mlvenv`（numpy/onnx 等）。详见 `notes/nx-sdk-setup.md`。

## 2. 降级设计（`lower_tosa.py`）

- **INT8 profile**：每层 int8 卷积 → `tosa.conv2d`（i8×i8→i32，acc_type=i32，bias i32）；1×1 为 kernel=1；3×3 dense 直接 `conv2d`（p2/p12 CNB 的 3×3 dense、FNB partial conv 用 `slice` 取前 16 通道各分组后 conv2d）；CT2D → `tosa.transpose_conv2d`（i8 权重布局 [CO,KH,KW,CI]）。
- **scale/bias/残差/跳连**：统一到每个输出通道的定点域 `K` 位小数（`y_fixed = round(y · 2^K)`）。
  - 卷积后 `tosa.rescale`（per-channel 32-bit multiplier m∈[2^30,2^31)，shift=30−⌊log2 s⌋），得到 `acc·s·2^K`；
  - bias（fp16 精确值）→ `round(bias/out_scale·2^K)` 的 int32 常量，`add`；
  - 残差/跳连：`rescale`（i8→i32，per-channel 乘 `res_scale/out_scale·2^K`）后 `add`；
  - ReLU：`maximum(t, 0)`（i32）；分组输出（`out_scale_grouped`）用 per-channel rescale；
  - 最终 `rescale`（i32→i8，`rounding_mode=SINGLE_ROUND`，multiplier 2^−K）并饱和到 [-128,127]。
- **p13 fp16 输出**：最后一层 CT2D 的定点 acc → `cast f32` → `mul 2^-K`（f32）→ `cast f16`（f16 仅出现在图输出边界；bias 已折入定点域）。`p0` 输入：fp16 → 与 fp16 去量化权重做 fp32 卷积（TOSA f16 conv2d，acc f32）→ `mul (1/0.012475206516683102)`（f32）→ `cast i8`。
- **K 选择**：`K = clamp(floor(log2(2^30 / B)), 8, 24)`，`B` 为该层输出 LSB 单位的最坏上界（权重/输入/偏置 L1 范数）；实测 K 分布 12–19，p9 L1 K=12、p13 L3 K=19。
- **尺寸/性能**：整模型 MLIR 约 667 KB（与分辨率基本无关：40×64 666 KB、1080p 668 KB）；Model Converter 编译 0.04–0.19 s → VGF 约 175 KB（1080p 175008 B，320×240 175024 B）。不含权重文件，权重以常量内联在 MLIR/VGF 中。

## 3. 验证结果

### 3.1 逐 pass（40×64，输入=参考上游张量；`validate_tosa.py --chain`）

| pass | 差异 | 说明 |
|---|---|---|
| 0,1,3,5,6,7,8,10,11,12 | 0 / 0 | 与参考完全一致 |
| 2 | 4/10240（±1 LSB，0.039%） | 全在像素 (10,6)，4 通道 |
| 4 | 1/5120（±1 LSB，0.020%） | 像素 (1,9,20) |
| 9 | 13/5120（±1 LSB，0.254%） | 集中在 rows 4–5, cols 6–7 |
| 13 | 5145/20480（±1 fp16 ULP，max 0.015625，mean 0.0002） | 25.1% 元素差 1 ULP |

链式（前一 pass 用自身输出）：p0/p1 完全一致；p2 起 4 个 ±1 LSB 被网络放大（p8 30.8% 元素、max 4 LSB；p12 49.4%、max 5 LSB）；p13 96.5% 元素不同（mean 0.0395，max 0.8125）。JSON：`/tmp/tosaval/report_small.json`。

### 3.2 单模块整链（14 pass 合一 MLIR，`run_full.py`）

| 分辨率 | 参考 | mlir | vgf | host 运行 | 逐位相同 | mean abs | max abs | MSE | SNR |
|---|---|---|---|---|---|---|---|---|---|
| 1080×1920 | `/tmp/fsr4_ref_1080p_seed0.npz` | 667581 B | 175008 B | 14.4 s | 3.4% 元素 | 0.03954 | 1.634 | 0.004268 | 28.96 dB |
| 320×240 | `tests/fsr4_ref_320x240_seed7.npz` | 666845 B | 175024 B | 4.1 s | 3.5% 元素 | 0.03950 | 1.224 | 0.004270 | 28.98 dB |
| 64×40 | `tests/fsr4_ref_64x40_seed0.npz` | 666185 B | — | 3.3 s | 3.5% 元素 | 0.03953 | 0.813 | — | — |

输出范围约 [-25.3, 37.0]，参考 std≈1.83。注意 max≤1.63、mean≈0.0395 在所有分辨率上一致（数值误差与尺寸无关）。

### 3.3 误差归因与结论

- 逐 pass 最大差 ≤1 LSB（0.04–0.25% 元素）、最终 ≤1 fp16 ULP 级别的基础差，来源是 **int8 定点（K 受 30 位乘子/最坏上界 B 限制，12–19 位）与 HLSL fp32 的单次/双舍入边界差**（web-intel 参考本身对 HLSL 残差/偏置有 fp32 单次舍入近似，见 `notes/fsr4-frontend.md`），不是图构造错误：0-diff pass 占 9/14，非零 pass 差异元素集中在少数像素、幅度 ±1。
- 链式被放大是因为 FSR4 每层都重新量化到 int8，量化边界对微小扰动敏感（混沌放大），任何与 float 参考不同舍入顺序的实现都会出现此现象；但逐层误差始终 ≤1 LSB，输出 SNR ≈ 29 dB。
- 对外声明口径：**本实现与参考“逐层 ≤1 LSB 等价”，非逐位一致**；用于实机画质对比时需以视觉/PSNR（相对 GPU HLSL 渲染）为准。若后续需要更高精度，可选：K 提升需避免 30 位乘子下溢（改用双 rescale/分块），或对 fp32 边界层（p0、残差、p13 bias）采用更高精度定点。
- 图正确性证据：单模块 14-pass 图（全部 12 个 int8 层 + p13 fp16 + p0 fp16 + 2 处 skip 分支）在 Model Converter 中一次编译通过并成功生成 VGF，host 仿真运行结果与链式一致，且 9 个 pass 逐位一致。

## 4. 现场状态

- 已完成：TOSA MLIR 生成、VGF 编译（1080p/320×240）、host 验证（1080p/320×240/64×40）、逐 pass 验证、文档。
- 未完成/受限于设备：上机运行（平板不可连）、Mali 驱动上真正设备端时间与画质对比、Android 加载器/应用封包（`nx/build-android/scenario-runner` 已交叉编译待上机）。
