# FSR4 4.0.2 经 xmnpu 通用编译器移植评估（2026-12-17 21:55）

目标：用自研 xmnpu 内核/图编译器（stock convSplitHW + 自研 tile/cvt/quant + ONNX 前端）复现
FSR4 4.0.2 INT8 balanced 全 14 pass，替代 QNN/NBG 与 xnnl 固定管线。

**进度更新（23:30）**：Gather（图原语 8/8、ONNX 前端 12/12）与 Slice（ONNX 前端 8/8，多轴/负步长）
已接入；stride2/CT2D 相位拆解与 stock 能力边界见 `notes/xmnpu-stride2-ct2d-design.md`
（离线 6 pass 拆解 exact；stock conv/TMA 无 stride，gather K≤64 真机上限；全分辨率 CT2D 写回与
p3/p6 int32 精确求和需自研融合内核）。稠密 cvt/quant 内核由 kc-asm 开发中（task-1）；
MVS 自研探针由 kc-conv 进行中（task-3）。

**免 Concat 思路（23:40）**：FasterNet 的 `partial 3x3 输出(16ch) ‖ 输入前 16ch(1x1 expand→64)` 的拼接可用
`Slice` 拆出输入前 16ch，再把 expand(64×32 1x1) 按输入通道拆成两个 64×16 1x1 conv，各自输出后相加+ReLU，
数学等价、无需 Concat；代价是两次 conv + 中间量化/求和误差（需对 npz 评估 scale 与 1-LSB）。p7/p8 的
C=64/OC=32/group=4 partial conv 同样可按此拆为 4×(C16→OC8)+Slice/求和。

**MVS/SDP 探针更新（00:27，notes/xmnpu-mvs-probe.md）**：convSplitHW SDP（s4）字段级已解——头 64B
`[xs,xb,ewS,ewB,actS,cs,cb,0×9]`，per-OC 数组按 32 通道 chunk/槽宽 32 float 排列，公式
`d=acc*xs+xb; q=d*cs+cb; y=clamp(RNE(q),-128,127)`；p17/p18∈1..8 选择 scale/bias 的标量/数组组合；
header[2..4] 实测无效（无 act/residual，p9/p11 skip-add 需另节点）。**i8→i8 SDP 有效**（p3/p6/p9/p11 的
bias/per-channel scale 可由 SDP 承担）；**f16 路径忽略 SDP，f16→i8 / i8→f16 混合不支持**（p0/p13 需
dense cvt 或自研）；s4 TMA box ≤256 floats（OC=64 四数组装不下；两数组/单数组可行）。
**gather K 硬上限 64**（K=65 FAIL）：CT2D 全宽需按 W2 分 32 像素块多次 gather（1920 宽末块真机 exact）；
TMA 无零 stride 广播；MVS 自研 conv 粗估 5–30ms（缺 FMA/广播），短期以 stock+SDP+dense cvt 为主。

**近似路线离线评估与 pass manifest（01:40，notes/xmnpu-fsr402-approx.md）**：
`tools/xmnpu_fsr402_manifest.py` 生成 14 pass 清单（权重/scale/等价分解/10 gaps/分阶段计划，
`artifacts/xmnpu/fsr402_manifest/fsr402_manifest.json`）；`tools/xmnpu_fsr402_approx.py` 在两个 npz 上
（fsr4_ref 全 14 pass bit-exact 校验通过）量化了 stock f16 相位近似误差：
- isolated：p0/p3/p6/p9/p11 的 primary mismatch 0.47–1.74%（均 1 LSB，f16acc 约 2 倍，f16epi 同量级）；
  p13 f16 41.9% 值不同但 max 0.015625（PSNR 88.5–90.5 dB）；f32sum 理想相位分解除 p6(0/3) 与 p13(≤1 ulp) 外 exact；
  逐相位独立量化 wrong route 42–44% → 必须求和后量化。
- 整链（8 body pass 精确 i8 + 6 special 近似）：primary 最终值 mismatch 99.0/99.1%，maxabs 1.28/1.68，
  PSNR 47.58/49.46 dB（f16acc 47.18/49.18，f16epi 47.42/49.43，f32sum 121.9/61.9 dB）；p0 是最大单 pass 贡献
  （LOO 精确 p0 可 +1.8 dB），误差经 ReLU/quant 级联被放大到 99% 像素；只精确一个 pass 不足以 bit-exact。
- 建议：若 47–49 dB 可接受可走 stock f16 近似（stage 1 先 p0 端到端，只差 dense quant）；否则优先自研
  f32/int32 相位累加 stride2/CT2D 内核（stage 4）。完整表/归因/wrong-route 数字见该 note。

## 1. 模型资产现状（已有）
- `tools/fsr4/model.json` + `tools/fsr4/weights/`（78 文件，14 pass，1080p i8_balanced；
  来源 AMD FidelityFX SDK 2.0.0 `passes_1080.hlsl`，MIT）；`notes/fsr4-frontend.md`、
  `notes/fsr4-structure.md`、`tools/fsr4/fsr4_ref.py`（NumPy 参考）。
- 14 pass 结构（NHWC int8 域，fp16 输入 7ch / 输出 8ch）：
  p0/p3/p6 = 2x2 Conv stride2；p1/p2/p12 = ConvNextBlock（16→16 dense 3x3，非
  depthwise——HLSL 4.0.2 实测 groups=1，RE 4.1.0 的 depthwise 标注有误）；p4/p5/p7/p8/p10 =
  FasterNetBlock（partial 3x3 group conv 16/32→16/32 + 1x1 expand/contract + i8/pw 量化链）；
  p9/p11 = CT2D 2x 上采样 + skip Add + 残差；p13 = CT2D 2x → fp16 8ch。

## 2. 与当前 xmnpu 编译器能力的差距矩阵

| 需求 | 现状 | 缺口/方案 |
|---|---|---|
| 1x1 / 3x3 i8 conv（C=16/32，OC=16/32/64/128） | stock convSplitHW 图节点已通 | 满足（C=16/32 3x3 PASS；1x1 任意 C；OC%16==0） |
| 分组/partial conv（group 16/32） | ONNX QLinearConv group 展开代码已实现（f16 8/8 验证） | **i8 group 已验证 5 例真机 10/10 PASS**（g2 C16、g2 C32→OC16、g4 C32→OC32、dw C16 pc、g2 1x1）；p7/p8 的 C=64/OC=32/group=4 不能稠密展开，需拆 4×（C16→OC8）+ Slice/Concat |
| **2x2 stride2 Conv**（p0/p3/p6） | stock conv/TMA 无 stride 字段；Gather+Slice 已可 4 相位采样；p0 真机 f16 拆解 129/10240 1-LSB（需 f32 累加才 bit-exact） | 4 相位 1x1 拆解已验证：p0 需 f32 累加/单次量化；p3/p6 精确 int32 求和需自研融合卷积（依赖稠密 cvt/quant 或自研 tile conv） |
| **ConvTranspose2x2 stride2**（p9/p11/p13） | 不支持；单 conv OC=4*cout + 单 gather 交错在 W2≤32 真机 exact（64×40 全过）；gather K≤64 限制全分辨率 | 全分辨率 W2=240/480/960 写回需自研交错/分块（kc-conv task-3 探针）；p9/p11 skip+分组量化与 p13 epilogue 依赖稠密 cvt/quant |
| 残差 Add（i8 域，含跨 pass skip） | 图编译器有 tile_add_f32/u8；ONNX 前端 Add 仅 f32/f16 域 | i8 residual 需 dequant→add→requant 复合或用 epilogue（SDP 字段 kc-conv task-3 核实中）；整数精确等价需验证舍入 |
| ReLU / Quantize / Per-tensor & Per-channel rescale | 有 quant/cvt/relu 自研内核 + QLinearConv | 基本满足；融合块多 scale 常数与 zero-point 语义需逐块核对 |
| NHWC 中间张量与 pad/concat | 图编译器 buffer 为平面 NHWC；ONNX 前端无 Concat/Reshape/Transpose | p4/p5 拼接、上采样/相位交错需 tile 布局或自研 kernel |
| fp16 输入/pass0 前处理量化 | ONNX QLinearConv 要求 i8 输入；图编译器有 cvt f16→f32→quant | 可组合自研 quant 内核（quant_u8/i8）实现 |
| 最终 8ch fp16 输出（p13 后） | 自研 cvt 支持 f32→f16 等 | p13 输出量化与 fp16 舍入需按 HLSL 核对 |

## 3. 结论与优先级
- **可行但非直接套用**：stock conv 覆盖所有 1x1 与 16/32ch 3x3 i8 点（即 p1/p2/p4/p5/p7/p8/p10/p12
  的主计算）；**两大硬缺口是 stride2 conv（3 个 pass）与 ConvTranspose2x2（3 个 pass）**，
  以及 i8 残差 Add/Concat 的数据编排。
- 建议顺序：
  1. ~~验证 i8 group QLinearConv~~（已完成 10/10）；~~Gather/Slice~~（已完成）；补 C=64 分 group 拆分/通道拼接；
  2. ~~stride2/CT2D 相位拆解与能力评估~~（已完成，设计 note）；推进稠密 cvt/quant（kc-asm）与 SDP/自研 MVS 探针（kc-conv task-3）→ 打通 p0/p3/p6；
  3. ~~CT2D 小尺寸真机 exact~~（64×40 全过）；全分辨率交错写回与 p9/p11/p13 epilogue；
  4. i8 residual/quant 复合链与 pass 融合；先做单 pass（p0、p1、p3）与 `tools/fsr4/fsr4_ref.py`
     对拍，再逐 pass 推进到整图。
- 精度基准：`tools/fsr4/tests/*.npz`（fp32/fp16 参考）与之前 xnnl/TOSA 结果可作回归；
  i8 域应与 HLSL 语义一致（不要求与 fp32 参考逐位相同，按 SNR/PSNR 指标评估）。

## 4. 关联任务
- `kc-fsr402-port`（本评估）；依赖 `kc-conv-general`（自研 stride/dilation/非方核内核）。
- 未改动任何系统分区；此文件仅评估记录。
