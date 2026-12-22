# xmnpu 通用 AI 编译器 v1.0 规格（冻结稿）

日期：2026-12-21（P0 启动）。依据：`notes/xmnpu-general-compiler-roadmap.md`、`AGENTS.md`。
本文件为 v1.0 的范围/精度/验收/模型库口径；变更须在本文件末尾“变更记录”中登记。

## 1. 范围

- **输入**：ONNX 模型（opset 13–17 子集）；**静态 shape**（batch/H/W 编译期固定；允许模型含动态符号维，通过
  `--shape` 或默认静态输入绑定；不能在编译期确定的维度直接报诊断错误）。
- **精度**：推理；f32 / f16 / i8 / u8 / fp8(e4m3fn)。量化支持 per-tensor 与 per-axis 对称量化（zp=0 的 QLinear*，
  以及 QDQ 形式）；非对称/零点在 P1 后再评估，未支持须显式报错。
- **算子族（P0–P1 目标）**：
  - Conv 族：1x1/3x3/NxN、stride≥1、dilation≥1、非对称 pad、group/depthwise、ConvTranspose、bias/激活；
  - GEMM/MatMul（含转置、bias/激活融合）；
  - 布局搬移：Reshape/Flatten/Transpose/Squeeze/Unsqueeze/Concat/Split/Pad/Slice/Gather/Scatter；
  - 逐点：Add/Sub/Mul/Div/Min/Max/Pow/Relu/Relu6/LeakyRelu/Sigmoid/Tanh/Exp/Log/Sqrt/Neg/Abs/Clip/Where；
  - 归约/归一化：Reduce(Sum/Mean/Max)、GlobalAveragePool/GlobalMaxPool/AdaptiveAvgPool、Softmax、LayerNormalization/BatchNormalization；
  - 池化/采样：MaxPool/AveragePool（含 ceil_mode/pads）、Resize（nearst/linear 可选）、DepthToSpace/SpaceToDepth；
  - 量化/类型：QuantizeLinear/DequantizeLinear、Cast、f16↔f32↔i8/u8/fp8。
- **非目标（v1.0）**：训练/反向、动态 shape 执行、控制流（If/Loop/Scan）、多 NPU 并行、4K 实时性能；
  ONNX 算子库未覆盖的新 op 只需给出明确诊断（不允许静默错误）。
- **交付**：`tools/xmnpu_compile.py` CLI（`xmnpu_compile model.onnx --shape ... --precision ... [--verify]`）与
  Python API；Graph IR v2、ONNX importer v2；生成 `.xkg`/ELF + runner 调用；错误诊断；测试、笔记、SDK、CI。

## 2. 精度与参考约定

1. **参考实现**：默认使用 ONNX Runtime CPU (`onnxruntime.InferenceSession`, providers=CPU) 作为语义参考；
   对 ORT 未覆盖/量化细节另以项目内独立 NumPy 参考为补充（必须在报告中说明用哪个）。
2. **浮点路线**：
   - f32 路线 vs ORT f32：`max_abs <= 1e-4` 且相对误差容差 `1e-4`（逐元素 `abs(a-b) <= atol + rtol*abs(ref)`，
     逐模型可放宽但需在模型清单声明；目标默认 atol=rtol=1e-4）。
   - f16 路线（输入/权重/激活 f16 计算）vs ORT f32：默认 `atol=2e-2, rtol=2e-2`（约 f16 1–2 ULP 量级），
     另外报告 max ULP（按 f16 输出量化后的 ULP 差值，目标 ≤2 ULP）；大值累加/concat 等可声明放宽。
     **M1 起验收门禁口径（2026-12-21 裁定）**：默认以逐元素 `abs(a-b) <= atol + rtol*abs(ref)` 为 PASS 门禁；
     ULP 作为报告指标（全元素 max ULP + `|ref|>=1e-3` 域 max ULP 与 >2ULP 元素数 + 近零/subnormal 说明），
     不再要求全元素 max ULP<=2；`--strict-ulp` 保留用于合成/可控用例（非零域 max ULP<=2）。
     每个模型的容差与门禁需在 `models/models.json` 与 M1 报告 `models/reports/m1_*.json` 的 `tolerance` 字段声明；
     任何 atol/rtol 失败视为真实失败，不得通过放宽口径掩盖。
     已声明放宽（2026-12-21）：`mobilenetv2` `atol=0.05, rtol=0.02`，其余 4 个 M1 目标保持 `atol=rtol=2e-2`；
     依据为 100 节点深图 f16 逐层舍入 + device conv f16 输出经 `tile_add_f16` 加 bias 的噪声底约 0.04，
     kc-ir 的 ORT f16-storage 模拟 max_abs=0.0365（其余 4 模型 0 fail，非 lowering bug）；超出声明容差仍判真实失败。
   - 逻辑/lookup 输出（argmax/量化索引/nonzero）必须逐位一致。
3. **量化路线（int8/u8）**：按模型内 QDQ/QLinear 属性，参考定义为：整数累加（C 顺序）、乘 scale 后的 f32 值
   `real = acc*xs + bias*?`、输出 RNE tie-to-even 到偶数、饱和裁剪到目标类型范围；输出与 ORT 逐位一致为验收；
   若因浮点结合顺序出现差异，必须记录差异元素数、最大 ULP，并给出是否由声明的累加顺序导致（不得静默接受）。
4. **fp8**：e4m3fn 量化/反量化按项目约定（见 `notes/xmnpu-fp8-model.md`）；量化后逐位一致。
5. **输入生成**：固定随机种子（默认 seed=0）；每个模型在 `models/manifest.json` 记录输入名/shape/dtype/生成规则
   （如 uniform[-1,1] 或 [0,1]），golden 输出保存或可重现生成。
6. **性能口径**：区分 (a) 编译产物图 launch/内核时间（设备侧）；(b) 端到端含输入加载/IO/启动。报告必须写清口径。
   基线：当前手写 FSR4 链（`notes/xmnpu-toolchain-status.md` §16、`notes/xmnpu-fsr402-full-chain.md`）；
   v1.0 要求“无系统性退化”，逐模型记录节点数/plan 大小/arena 峰值/延迟。

## 3. 模型库（18 个模型来源，≥15 目标）

来源：ONNX Model Zoo（`https://github.com/onnx/models`，研究/互操作使用；清单 `models/sources.json`，
下载脚本 `models/download_models.py`，产物 `models/onnx/` 不入库仅保留 manifest）。所有模型运行时先
`prepare` 为静态 batch=1、opset 13（`tools/xmnpu_model_lib.py prepare`）并记录 shape/opset/算子清单/输入规格。

| # | id | 类别 | 来源路径（validated/vision/…） | 优先级 | 主要挑战/覆盖 |
|---|---|---|---|---|---|
| 1 | mnist | 分类 | classification/mnist/model/mnist-12.onnx | P0 烟雾 | Conv/Relu/MaxPool/Reshape/MatMul/Softmax |
| 2 | super_resolution | 超分 | super_resolution/sub_pixel_cnn_2016/model/super-resolution-10.onnx | P0 烟雾 | Conv/DepthToSpace/ReLU |
| 3 | mobilenetv2 | 分类 | classification/mobilenet/model/mobilenetv2-12.onnx | P0 烟雾 | depthwise/ReLU6/GlobalAveragePool/Reshape |
| 4 | squeezenet11 | 分类 | classification/squeezenet/model/squeezenet1.1-7.onnx | P1 | Concat/GlobalAveragePool/Softmax |
| 5 | shufflenetv2 | 分类 | classification/shufflenet/model/shufflenet-v2-12.onnx | P1 | group conv/channel shuffle/Reshape/Transpose |
| 6 | googlenet | 分类 | classification/inception_and_googlenet/googlenet/model/googlenet-12.onnx | P1 | Inception 多分支 Concat/AvgPool/FC |
| 7 | inceptionv1 | 分类 | classification/inception_and_googlenet/inception_v1/model/inception-v1-12.onnx | P1 | 同上 |
| 8 | densenet121 | 分类 | classification/densenet-121/model/densenet-12.onnx | P1 | 大量 Concat/BatchNorm/GlobalAveragePool |
| 9 | emotion_ferplus | 分类 | body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx | P1 | Conv/Gemm/Softmax |
| 10 | tinyyolov2 | 检测 | object_detection_segmentation/tiny-yolov2/model/tinyyolov2-8.onnx | P1 | LeakyRelu/MaxPool/Reshape/Concat/降采样 |
| 11 | tinyyolov3 | 检测 | object_detection_segmentation/tiny-yolov3/model/tiny-yolov3-11.onnx | P1 | Upsample/Concat/LeakyRelu/MaxPool |
| 12 | efficientnet_lite4 | 分类 | classification/efficientnet-lite4/model/efficientnet-lite4-11.onnx | P1 | depthwise/SE/Resize/Concat |
| 13 | mobilenetv2_int8 | 量化分类 | classification/mobilenet/model/mobilenetv2-12-int8.onnx | P1 | 量化算子/QDQ 语义 |
| 14 | shufflenetv2_int8 | 量化分类 | classification/shufflenet/model/shufflenet-v2-12-int8.onnx | P1 | 量化 + group/Concat |
| 15 | ultraface_rfb320 | 检测 | body_analysis/ultraface/models/version-RFB-320.onnx | P1 | 检测头/PriorBox 等（如含自定义 op 记录限制） |
| 16 | candy | 风格迁移 | style_transfer/fast_neural_style/model/candy-9.onnx | P1 | Conv/Upsample/InstanceNorm? |
| 17 | mosaic | 风格迁移 | style_transfer/fast_neural_style/model/mosaic-9.onnx | P1 | 同上 |
| 18 | resnet18_v2 | 分类 | classification/resnet/model/resnet18-v2-7.onnx | P1 | 残差 BatchNorm/Gemm/GlobalAveragePool（若 URL 可用） |

扩展（不占 18 名额，P4 前补充）：小型 MLP / ViT-Tiny 真实模型（如可获取许可明确的 ONNX）、分割模型
（FCN/UNet 小图）。每个模型在 `notes/xmnpu-model-library.md` 中记录：来源/许可、opset 转换、静态 shape、
输入规格、golden 工具、支持的精度路线、当前状态（未编译/仅编译/本地通过/真机通过）。

**烟雾集（P0 验收）**：`mnist`（小图端到端）、`mobilenetv2`（真实 CNN 结构）、`super_resolution`（最后层多样）
+ FSR4 现有回归（`artifacts/xmnpu/qa/run_local_tests.py`、conv/sdp/gather/slice/fsr402 链本地）。

## 4. 编译入口、IR v2 与诊断（P0 约定）

- CLI：`tools/mlvenv/bin/python tools/xmnpu_compile.py <model.onnx> [--shape NxHxWxC | name=...] [--precision f32|f16|i8]
  [--out DIR] [--emit-plan] [--verify] [--models-dir models/onnx]`；Python API：
  `xmnpu_compile.compile_model(model_path, shape=..., precision=..., opts=...) -> CompileResult`（plan/IR/诊断/统计）。
- **Graph IR v2**（`tools/xmnpu_ir.py`）：单静态图、SSA 值、节点 op/domain/name/inputs/outputs/attrs/常量；
  Value={name,dtype,shape,layout(optional),const(optional)}；确定性拓扑序；import/export JSON；
  `verify()` 校验 dtype/shape/op 支持；错误对象含 code/node/op/message/hint。
- **ONNX importer v2**（`tools/xmnpu_onnx_importer.py`）：解析 graph/opset/initializer/attr/value_info；
  shape/type 推导（逐 op 规则表），广播推导；常量折叠（initializer 常量指标量/小常量）；静态绑定与诊断；
  opset 13–17 校验；输出 IR v2 与每节点溯源（onnx node name/op）。P1 再扩展到算子分解。
- 现有 `xmnpu_onnx_min.py` 继续服务已验链路（FSR4 等）；CLI 新路径通过 IR v2 → 现有 `xmnpu_graph_compiler`
  lowering（先覆盖现有子集算子），新算子逐步加入。禁止破坏现有 QA 26 项。
- 诊断码（示例）：`E_UNSUPPORTED_OP`、`E_UNSUPPORTED_OPSET`、`E_DYNAMIC_SHAPE`、`E_SHAPE_INFER`、
  `E_DTYPE`、`E_ATTR_VALUE`、`E_LIMIT`（对齐/OC/长度限制）、`E_DEVICE`（设备/root/锁）。

## 5. 里程碑与验收

| Gate | 内容 | 通过标准 |
|---|---|---|
| M0 (P0) | 规格/IR v2/ONNX importer v2/CLI/诊断/模型库/golden/ISA 缺口表/守卫 | 3 模型烟雾通过（至少本地）；FSR4 回归（现有本地 QA）不退化；ISA 缺口表与守卫落地；模型 manifest+来源记录完整 |
| M1 (P1) | 通用 Conv/DWConv/ConvTranspose、GEMM、布局、逐点/归约/Softmax/LN、量化、前端 v2 | ≥5 真实模型真机通过（误差/逐位约定）；各新算子本地+真机测试；无手写 plan JSON 工作流 |
| M2 (P2) | Tile IR 生成式内核（逐点→reduce→GEMM/Conv） | 新逐点/归约无需手写；≥GEMM/Transpose/通用 Conv 各 1 类生成覆盖；生成内核性能 ≥ 手写 70–80% |
| M3 (P3) | 图优化/内存/调度/常驻 | 通用模型内存峰值下降 ≥2×（相对未规划）；FSR4 1080p 真机可运行；无手工 `--split-nodes` 规避 |
| M4 (P4) | ≥15 模型真机、性能、健壮性、SDK/CI | §1/§3 验收全部满足；已知限制与复现命令完整 |

## 6. 设备与安全

严格遵守 `AGENTS.md` §2/§7：BL 锁定仅 KernelSU root、重启丢 root（重启后停止真机并通知用户）、禁止改系统分区
（只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`）、禁止未验证内核真机运行、真机操作持 `.devlock` 串行、超时、最小规模。

## 7. 变更记录

- 2026-12-21：P0 冻结稿创建（v1.0 范围、精度约定、18 模型来源、CLI/IR v2 约定、M0–M4）。
