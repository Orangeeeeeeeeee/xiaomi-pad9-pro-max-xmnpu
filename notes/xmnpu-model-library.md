# xmnpu 模型库与 golden 工具（P0-MODEL / task-36）

> 范围：18 个 ONNX Model Zoo 真实模型的下载校验、opset 13/静态 batch=1 prepare、ORT CPU 参考
> （固定 seed=0 输入规则）、误差比较（abs/rel/ULP/逐位，按 `notes/xmnpu-v1-spec.md` §2）、逐模型
> 报告 JSON 与 `models/models.json`、P0 烟雾三模型（`mnist`/`mobilenetv2`/`super_resolution`）状态、
> P1 算子缺口优先级。**仅主机侧 ORT 参考；未接设备，未改编译器/前端/IR 代码，未做 git 提交。**

## 0. 结论摘要

- **下载**：`models/download_models.py` 后台任务已结束，18/18 下载完成；`tools/xmnpu_model_lib.py --verify-download`
  全部 sha256 与 `models/manifest.json` 一致（18/18 ok）。原始 ONNX 354MB，不入库。
- **prepare**：18/18 成功（失败 0、`needs_shape` 0、`not_downloaded` 0）：全部升级至 opset 13、输入
  batch 静态为 1；`ir_version<4` 的 3 个模型保留 initializer 同名 graph input 并记录 warning。
- **参考与 golden**：18/18 `oracle_ok`；ORT 1.32.0 `CPUExecutionProvider` 单线程；`repeat=2` 两次运行
  全部逐位一致；18 份 golden npz（15MB，不入库）、18 份报告 + `reports/index.json` + `models.json`
  已生成；`--verify-golden` 全部 `ok`（max_abs=0, max_ulp=0）。
- **测试**：`tools/test_xmnpu_model_lib.py` 7/7 通过（构造小模型 + 已下载真实模型；临时工作区跑通
  prepare→oracle→golden→篡改检测→报告→models.json→CLI 全链路）。
- **编译状态**：18 个模型均**尚未被 xmnpu 编译器编译/未上真机**；本任务只建立模型库与参考基线。
  P0 烟雾三模型仍需 P1 算子（见 §5/§7）。

## 1. 交付文件与复现命令

| 文件 | 说明 |
|---|---|
| `tools/xmnpu_model_lib.py` | prepare（opset→13、batch 静态化、initializer 输入剥离、校验）、op 清单/缺口、输入生成、ORT oracle、误差比较（f32/f16 ULP/exact）、golden npz、报告 JSON、`models/models.json`、CLI |
| `tools/test_xmnpu_model_lib.py` | 本地测试（真实运行，`tools/mlvenv/bin/python`），构造模型 + 真实模型 |
| `models/.gitignore` | 忽略 `onnx/`、`prepared/`、`golden/*`（保留 `golden/.gitkeep`）；manifest/models.json/reports 入库 |
| `models/README.md` | 目录/入库策略、复现命令、prepare/输入/golden/精度口径 |
| `models/sources.json` | 18 模型来源/类别/优先级（已有，未改） |
| `models/manifest.json` | 下载清单/sha256/size（下载脚本产出，保留入库） |
| `models/models.json` | 18 模型汇总：prepare/op 清单/缺口/输入规格/oracle/golden/报告/manifest sha256 |
| `models/reports/<id>.json` + `reports/index.json` | 逐模型报告（含 op 缺口、输入输出规格、oracle 自检、golden sha256、报告路径） |
| `models/golden/.gitkeep` | 保留目录；golden npz 不入库 |
| `notes/xmnpu-model-library.md` | 本文件 |

复现：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
$PY tools/xmnpu_model_lib.py --verify-download      # 18/18 sha256 校验
$PY tools/xmnpu_model_lib.py --all --force          # prepare+oracle+golden+models.json
$PY tools/xmnpu_model_lib.py --verify-golden       # 重跑 ORT 对比 golden
$PY tools/xmnpu_model_lib.py --summary             # op 缺口汇总
$PY tools/xmnpu_model_lib.py --list                # 18 模型状态
$PY tools/xmnpu_model_lib.py --info models/prepared/mnist.onnx
$PY tools/xmnpu_model_lib.py --compare REF.npz CAND.npz --precision f16
$PY tools/test_xmnpu_model_lib.py                  # 7/7
```

## 2. 18 模型状态表（prepare + ORT golden）

“状态”均为 `oracle_ok`：表示 prepared 已生成、ORT CPU 参考已跑通、golden 已保存；**编译器编译
状态=未编译**（待 P1）。ORT run/load 是主机单线程毫秒（模型库口径，不是设备性能）；`ms` 不含首次
进程初始化。表内 `f32`=float32，`刨/留`=initializer 同名输入剥离数/保留数（保留者已从输入规格过滤）。

| # | id | 类别 | 优先级 | opset 原→13 | 节点 原→prep | IR | init 输入 剥/留 | prepared 输入 | prepared 输出 | ORT run/load ms | 状态 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | mnist | classification | P0 | 12→13 | 12→12 | 7 | 0/0 | Input3:f32[1,1,28,28] | Plus214_Output_0:f32[1,10] | 0.14 / 1.26 | oracle_ok |
| 2 | super_resolution | super_resolution | P0 | 10→13 | 12→12 | 4 | 8/8 | input:f32[1,1,224,224] | output:f32[1,1,672,672] | 54.95 / 1.19 | oracle_ok |
| 3 | candy | style_transfer | P1 | 9→13 | 112→124 | 4 | 62/62 | input1:f32[1,3,224,224] | output1:f32[1,3,224,224] | 182.28 / 10.19 | oracle_ok |
| 4 | mosaic | style_transfer | P1 | 9→13 | 112→124 | 4 | 62/62 | input1:f32[1,3,224,224] | output1:f32[1,3,224,224] | 180.93 / 9.83 | oracle_ok |
| 5 | ultraface_rfb320 | detection | P1 | 9→13 | 242→287 | 4 | 244/244 | input:f32[1,3,240,320] | scores:f32[1,4420,2]; boxes:f32[1,4420,4] | 3.01 / 13.45 | oracle_ok |
| 6 | mobilenetv2 | classification | P0 | 12→13 | 105→106 | 7 | 0/0 | input:f32[1,3,224,224] | output:f32[batch_size,1000] | 8.19 / 15.65 | oracle_ok |
| 7 | mobilenetv2_int8 | classification_quant | P1 | 12→13* | 73→74 | 7 | 0/0 | input:f32[1,3,224,224] | output:f32[batch_size,1000] | 6.49 / 11.31 | oracle_ok |
| 8 | squeezenet11 | classification | P1 | 7→13 | 66→67 | 3 | 0/53 | data:f32[1,3,224,224] | squeezenet0_flatten0_reshape0:f32[1,1000] | 6.93 / 7.57 | oracle_ok |
| 9 | shufflenetv2 | classification | P1 | 12→13 | 261→274 | 7 | 0/0 | input:f32[1,3,224,224] | output:f32[1,1000] | 4.52 / 20.31 | oracle_ok |
| 10 | shufflenetv2_int8 | classification_quant | P1 | 12→13* | 189→202 | 7 | 0/0 | input:f32[1,3,224,224] | output:f32[1,1000] | 7.54 / 18.33 | oracle_ok |
| 11 | googlenet | classification | P1 | 12→13 | 143→143 | 7 | 0/0 | data_0:f32[1,3,224,224] | prob_1:f32[1,1000] | 53.07 / 25.42 | oracle_ok |
| 12 | inceptionv1 | classification | P1 | 12→13 | 144→144 | 7 | 0/0 | data_0:f32[1,3,224,224] | prob_1:f32[1,1000] | 49.97 / 26.94 | oracle_ok |
| 13 | densenet121 | classification | P1 | 12→13 | 910→1152 | 7 | 0/0 | data_0:f32[1,3,224,224] | fc6_1:f32[1,1000,1,1] | 63.69 / 93.45 | oracle_ok |
| 14 | emotion_ferplus | classification | P1 | 8→13 | 52→58 | 3 | 0/30 | Input3:f32[1,1,64,64] | Plus692_Output_0:f32[1,8] | 17.10 / 35.72 | oracle_ok |
| 15 | tinyyolov2 | detection | P1 | 8→13 | 33→33 | 5 | 44/44 | image:f32[1,3,416,416] | grid:f32[1,125,13,13] | 63.55 / 86.74 | oracle_ok |
| 16 | tinyyolov3 | detection | P1 | 11→13 | 279→321 | 6 | 0/0 | input_1:f32[1,3,416,416]; image_shape:f32[1,2] | yolonms_layer_1:f32[1,None,4]; :1 f32[1,80,None]; :2 int32[1,unk__23,3] | 51.65 / 55.55 | oracle_ok |
| 17 | efficientnet_lite4 | classification | P1 | 11→13 | 188→189 | 6 | 0/0 | images:0:f32[1,224,224,3] (NHWC) | Softmax:0:f32[1,1000] | 30.44 / 44.98 | oracle_ok |
| 18 | resnet18_v2 | classification | P1 | 7→13 | 69→69 | 3 | 0/99 | data:f32[1,3,224,224] | resnetv22_dense0_fwd:f32[1,1000] | 32.37 / 44.27 | oracle_ok |

\* 两个 int8 模型还带 `com.microsoft`（1）、`com.microsoft.nchwc`（1）、`ai.onnx.training`（1）、
`ai.onnx.preview.training`（1）、`com.microsoft.experimental`（1）、`ai.onnx.ml`（2，mobilenetv2_int8）/
`com.microsoft.mlfeaturizers`（1，shufflenetv2_int8）等 opset import；实际节点仅用到 ai.onnx 与
com.microsoft 两域（未使用域由 ORT 忽略、`onnx.checker` 通过）。

补充：
- `mobilenetv2`、`mobilenetv2_int8` 输出形状仍为符号 `['batch_size',1000]`（图中 `Shape→Gather→
  Unsqueeze→Reshape` 动态重建 batch；输入静态=1 后 ORT 运行输出实际为 `[1,1000]`）。`tinyyolov3`
  3 个输出形状含 `None`/`unk__23`（NMS/Loop 动态）。这些模型仍算 prepared/ok（输入已静态），但
  **编译器前端需要常量折叠 Shape 或按静态输入推导 Reshape**，否则会误判动态 shape。
- 节点数增长均来自 opset 升级的 `Constant` 插入（如 densenet121 910→1152、tinyyolov3 279→321、
  ultraface 242→287、candy/mosaic 112→124、shufflenetv2 261→274）。
- `tinyyolov3` 的 `op_counts` 共 333 个（含 Loop 子图 12 个节点），顶层 `prepared.nodes`=321。
- `efficientnet_lite4` 输入为 NHWC `images:0 [1,224,224,3]`，图内已有 Transpose/Squeeze 调整布局；
  P1 编译器需注意 layout 语义不要重复转换。

### 2.1 prepare 细节（静态化 / initializer 输入 / warning）

- **动态 batch 静态化**（`prepare.staticized`）：`super_resolution` input `['batch_size',1,224,224]→[1,1,224,224]`；
  `mobilenetv2`/`mobilenetv2_int8` input `['batch_size',3,224,224]→[1,3,224,224]`；
  `resnet18_v2` data `['N',3,224,224]→[1,3,224,224]`。
- **默认 shape 覆盖**（`DEFAULT_STATIC_SHAPES`，因含非 batch 动态维）：`tinyyolov2` image
  `['None',3,416,416]→[1,3,416,416]`；`tinyyolov3` input_1 `['N',3,None,None]→[1,3,416,416]`、
  image_shape `['N',2]→[1,2]`。
- **initializer 同名输入剥离**：`ir_version>=4` 的 15 个模型中，super_resolution(8)、candy(62)、
  mosaic(62)、ultraface_rfb320(244)、tinyyolov2(44) 剥离；其余 0 个。
- **IR<4 保留**：`squeezenet11`(IR3, 53)、`emotion_ferplus`(IR3, 30)、`resnet18_v2`(IR3, 99) 因
  ONNX checker 要求 initializer 名必须出现在 graph.input，保留输入但 `inputs`/`input_spec`/ABI
  只列真实输入，并写 warning `ir_version=3 < 4: kept N initializer-name graph inputs (ONNX checker
  requirement; filtered from inputs list)`。**编译器 importer 必须同样过滤 initializer 名**。
- **错误/失败**：本批 18 个模型无 prepare 失败；工具对自定义 op/未实现算子的错误路径已用构造模型
  覆盖（`ort_load: ... com.example:MyOp(-1) is not a registered function/op`，不产 prepared 文件）。

## 3. 算子缺口汇总与 P1 优先级建议

按 prepared 图统计（18 模型；`supported`=当前 xmnpu ONNX 前端基线；`v1_target`=v1 规格待 P1；
`extension`=规格外但模型库需要；`custom`=com.microsoft 自定义域；`out_of_scope`=v1 非目标）：

| 类别 | 算子数 | 总出现次数 | 说明 |
|---|---|---|---|
| supported | 11 | 1595 | Add201, Conv602, DequantizeLinear36, Gather18, Identity13, Mul147, QLinearConv108, QuantizeLinear19, Relu390, Slice49, Sub12 |
| v1_target | 24 | 1236 | 见下表 |
| extension | 10 | 554 | Constant472, InstanceNormalization30, Shape26, Floor8, Ceil4, LRN4, ReduceMin2, Round2, Tile4, QLinearMatMul2 |
| custom | 2 | 13 | com.microsoft::QLinearAdd 12（2 模型）、com.microsoft::QLinearGlobalAveragePool 1 |
| out_of_scope | 2 | 5 | Loop 4、NonMaxSuppression 1（仅 tinyyolov3） |

### 3.1 v1_target 缺口按覆盖模型数排序（建议实现优先级依据）

| 优先级 | 算子 | 出现次数 | 覆盖模型数 | 覆盖模型（部分列举） | 建议 |
|---|---|---|---|---|---|
| P1-0 结构必备 | Reshape | 98 | 13 | 几乎全部 | 最高：配合 Shape/常量折叠与静态 shape 推导 |
| P1-0 结构必备 | Unsqueeze | 305 | 7 | ultraface, densenet, tinyyolov3, mobilenetv2_int8 等 | 13 中为 axes 输入常量；合并常量折叠 |
| P1-0 结构必备 | Concat | 154 | 12 | 除 mnist/super_resolution/tinyyolov2/tinyyolov3/emotion 外 | 分支/多尺度/量化 bias 拼接 |
| P1-0 结构必备 | Transpose | 45 | 6 | super_resolution, shufflenet(v2/int8), ultraface, efficientnet, tinyyolov3 | NCHW↔NHWC/layout |
| P1-0 结构必备 | MaxPool | 51 | 11 | 多数 CNN | mnist/tinyyolov2/tinyyolov3/efficientnet 等 |
| P1-0 结构必备 | BatchNormalization | 257 | 7 | shufflenetv2, ultraface, densenet, tinyyolov2/3, efficientnet, resnet18 | 推理态可融合进 Conv 或独立实现 |
| P1-0 结构必备 | Squeeze / Split / Flatten | 14 / 26 / 1 | 2 / 2 / 1 | tinyyolov3, efficientnet / shufflenet(v2/int8) / ultraface | 与 Unsqueeze/Reshape 同批 |
| P1-1 分类/池化 | AveragePool / GlobalAveragePool / Softmax / Dropout / ReduceMean | 7 / 3 / 4 / 9 / 2 | 5 / 3 / 4 / 4 / 2 | squeezenet11/googlenet/inceptionv1/densenet/efficientnet 等 | GlobalAveragePool 可分解；Dropout 推理 no-op |
| P1-1 分类/逐点 | Gemm / MatMul | 5 / 5 | 5 / 3 | mnist(MatMul), mobilenetv2(Gemm), googlenet, inceptionv1, resnet18, emotion_ferplus, efficientnet | 全部 f32 分类头；mnist 的 MatMul 是 P0 烟雾必需 |
| P1-1 逐点/激活 | Clip(96/2), LeakyRelu(19/2), Div(27/5), Exp(3/2), Sigmoid(6/1), Cast(62/3) | — | 2–5 | mobilenetv2/efficientnet Clip(ReLU6); tinyyolov2/3 LeakyRelu; candy/mosaic/ultraface/tinyyolov3 Div/Exp | Clip/LeakyRelu 先做（P0 烟雾 mobilenetv2 需要 Clip） |
| P1-2 风格/检测扩展 | Pad(32/2), Resize(5/3), InstanceNormalization(30/2), LRN(4/2), Floor(8/2), Shape(26/6), Constant(472/13) | — | 2–13 | candy/mosaic 需要 Pad/Resize/InstanceNorm/Floor/Shape/Constant；googlenet/inceptionv1 需要 LRN | Constant 以常量折叠/初始化为优先；Shape 在静态输入下应折叠为常量 |
| P1-2 检测/量化扩展 | QLinearMatMul(2/2), com.microsoft::QLinearAdd(12/2), com.microsoft::QLinearGlobalAveragePool(1/1), Ceil/Round/ReduceMin/Tile(仅 tinyyolov3) | — | 1–2 | 量化两模型；tinyyolov3 | QLinearAdd 可映射到现有 Add/QLinear 组合；QLinearGlobalAveragePool 可分解为 ReduceMean+量化；QLinearMatMul 待补 |
| 非目标 | Loop(4), NonMaxSuppression(1) | 5 | 1（tinyyolov3） | tinyyolov3 后处理 | 按 v1 非目标：编译前段到 NMS 前，NMS/Loop 留主机或声明不支持；不得静默忽略 |

### 3.2 P1 建议批次（按“解锁模型数 / 工作量”）

1. **P1-a 解锁 P0 烟雾**：
   - `mnist`：MatMul、MaxPool、Reshape（Add/Conv/Relu 已支持）→ 最小端到端。
   - `super_resolution`：Reshape、Transpose、Constant（Conv/Relu 已支持）→ 大输出 672×672。
   - `mobilenetv2`：Clip、Concat、Gemm、GlobalAveragePool、Reshape、Unsqueeze + `Constant`/`Shape`
     静态折叠（depthwise Conv 需通用 Conv group/depthwise，属于 P1 Conv 通用化）。
2. **P1-b 公共结构层**（一次实现解锁 7–13 模型）：Reshape、Unsqueeze、Concat、Transpose、MaxPool、
   BatchNormalization、Squeeze、Split、Flatten、Constant/Shape 静态折叠。
   同时提醒：3 个 IR3 模型（squeezenet11/emotion_ferplus/resnet18_v2）importer 需过滤 initializer
   同名输入；`mobilenetv2`/`mobilenetv2_int8` 输出符号 shape 需静态推导。
3. **P1-c 分类/池化/逐点**：GlobalAveragePool、AveragePool、Gemm、MatMul、Softmax、Dropout（no-op）、
   Clip、LeakyRelu、Div、Exp、Sigmoid、Cast、ReduceMean、Resize、Pad。
   → 可覆盖绝大多数分类模型（googlenet/inceptionv1/squeezenet11/shufflenetv2/resnet18_v2 等）。
4. **P1-d 量化**：QLinearMatMul + `com.microsoft::QLinearAdd` 映射（QLinearConv 已有）；量化模型需
   按 spec §2.3 与 ORT 逐位一致验证（当前 oracle 已建立 f32 输入 + QDQ/QLinear 图的 golden）。
5. **P1-e 风格/检测特化**：InstanceNormalization（candy/mosaic 30 个）、LRN（googlenet/inceptionv1）、
   Floor/Resize/Pad、tinyyolov3 的 Ceil/Round/ReduceMin/Tile；NMS/Loop 明确 out-of-scope 诊断。

## 4. P0 烟雾三模型状态

| 模型 | prepare/golden | 输入规格（seed=0） | 输出 | 编译/真机状态 | 待补算子（P1） |
|---|---|---|---|---|---|
| mnist | oracle_ok；golden 已存；verify 逐位一致 | Input3 f32 [1,1,28,28] uniform[-1,1] | Plus214_Output_0 f32 [1,10] | **未编译**（本任务不动编译器/设备） | MatMul, MaxPool×2, Reshape×2（Add/Conv/Relu 已有） |
| mobilenetv2 | oracle_ok；输出符号 [batch_size,1000]（实际 [1,1000]） | input f32 [1,3,224,224] uniform[-1,1] | output f32 [batch_size,1000]（运行时 [1,1000]） | **未编译** | Clip×35, Concat, Gemm, GlobalAveragePool, Reshape, Unsqueeze + Constant×2, Shape 静态折叠；depthwise Conv 通用化 |
| super_resolution | oracle_ok；静态化 batch；剥离 8 个 initializer 输入 | input f32 [1,1,224,224] uniform[-1,1] | output f32 [1,1,672,672] | **未编译** | Reshape×2, Transpose, Constant×2 |

三者均已具备可复现 golden 与错误比较基线；编译/真机验证留待 P1/P4（需真机时遵守 AGENTS.md §2 持锁/超时）。

## 5. 精度口径与比较实现（对应 spec §2）

- **参考**：ORT CPU（`CPUExecutionProvider`，单线程）；默认 `ort.InferenceSession` 语义参考。当前
  **没有独立 NumPy 参考实现**（spec §2.1 的补充参考留作后续，特别是量化/padding 边界差异排查）。
- **输入**：`seed=0`，规则 `float→uniform[-1,1]`、`uint8→randint[0,255]`、`int8→randint[-128,127]`、
  `int32/int64→randint[0,9]`、`bool→randint[0,1]`；`input_spec` 写入 models.json/reports/golden meta。
  注意：该规则对所有模型统一使用“输入张量服从均匀分布”，对 `tinyyolov3` 的 `image_shape` 等语义
  输入并非真实业务值，golden 只保证可复现数值 smoke，不代表检测精度。
- **比较**（`compare_arrays`/`compare_outputs`）：
  - `f32`：`|a-b| <= 1e-4 + 1e-4*|ref|`（逐元素），同时报告 max_abs/max_rel/max_ulp；
  - `f16`：`|a-b| <= 2e-2 + 2e-2*|ref|` 且 `max_ulp <= 2`（ref 为 f32 时先 cast 到 f16 再算 ULP）；
  - `exact`：int8/uint8/int32/bool 等逐位（dtype 必须一致；返回 bitwise_mismatch_count）；
  - `auto`：整数/布尔→exact，float16→f16，其余→f32；`--precision` 可覆盖；
  - NaN 双向记匹配，一侧 NaN 记 nonfinite_mismatch；`±0` ULP 差 0；ULP 用 IEEE 有序整数映射。
- **自检**：`run_oracle(repeat=2)` 校验两次运行逐位一致（`self_check.bitwise_exact`）；`--verify-golden`
  用固定 seed 重新生成输入并运行 ORT，与 golden 输出比较（18/18 逐位一致、max_abs=max_ulp=0）。
- **18 模型实际精度**：由于 golden 与 verify 均来自同一 ORT 参考，最大值 0 只证明**确定性/可复现**，
  不证明任何 xmnpu 编译器实现精度；编译器对比需后续用 xmnpu 输出与 golden npz 做 `--compare`。
  目前 `prepared` 图无 f16 模型（全部 f32/量化 QDQ），f16/exact 路径用构造模型测试覆盖。

## 6. 本地测试（真实运行）

命令：`tools/mlvenv/bin/python tools/test_xmnpu_model_lib.py`（耗时 ~1.3s；临时工作区，不污染仓库产物）。

```
PASS  1/7 test_input_generation              0.00s
PASS  2/7 test_prepare_constructed           0.04s
PASS  3/7 test_oracle_golden                 0.01s
PASS  4/7 test_ulp_and_compare               0.00s
PASS  5/7 test_cli_info_and_compare          0.01s
PASS  6/7 test_full_pipeline                 0.43s
PASS  7/7 test_repo_models_artifacts         0.12s
test_xmnpu_model_lib: 7/7 passed
```

覆盖点：
- `test_input_generation`：seed=0 可复现、不同 seed 不同、规则/ dtype/范围、动态 shape 拒绝、未知规则拒绝。
- `test_prepare_constructed`：opset 11→13、动态 batch N→1、输出 shape 静态推导；动态 H/W → `needs_shape`
  并列出 `dynamic_inputs`，`shape_overrides` 后可 ok（含匿名单输入 override）；IR8 initializer 输入剥离；
  IR3 opset9→13 保留 initializer 输入 + warning + info 过滤；自定义域 op → `failed` + `ort_load` 错误且不
  产出文件；源文件缺失 → `failed`；重复 prepare sha 相同。
- `test_oracle_golden`：tiny CNN repeat=2 逐位一致、golden npz 往返、缺输入报错；u8 QuantizeLinear 输出
  golden 往返；f16 模型（Cast f32→Relu→Cast f16）auto 精度判定为 f16。
- `test_ulp_and_compare`：f32/f16 ULP 已知值（1/2/3 ULP、f16 3 ULP 即使 atol 通过也判 fail）、NaN/±0/inf、
  f32 相对容差、exact 逐位/整数、dtype 不同、shape 不同、空数组、多输出缺失/多余、cross-dtype f16 cast 口径。
- `test_cli_info_and_compare`：`--info` JSON、`--compare` golden/普通 npz 通过/失败退出码 1、未知 precision 退出 2。
- `test_full_pipeline`：临时工作区 patched ML 全局路径，8 个构造模型 + 真实 `mnist`/`super_resolution` 副本 +
  未下载模型：`--build` → `--oracle` → 报告/models.json/golden → `--verify-golden` → 篡改 golden 检出
  `mismatch` → 恢复后逐位一致 → CLI `--build/--list/--summary/--oracle/--verify-golden` 全流程。
- `test_repo_models_artifacts`：`models/.gitignore` 覆盖大文件、`README.md`、`manifest.json` 18 项与 sha256、
  `models.json` 18 项状态/opset/输入规格/reports/golden 文件存在，`mnist`/`super_resolution` 真实 golden
  verify 通过；真实 `mnist.onnx` 复制后 prepare→oracle 输出 [1,10]。

另外执行过的真实仓库校验：
- `tools/mlvenv/bin/python tools/xmnpu_model_lib.py --verify-golden`：18/18 `ok`，均 `{'pass': True, 'max_abs': 0.0, 'max_ulp': 0.0}`。
- `tools/mlvenv/bin/python tools/xmnpu_model_lib.py --verify-download`：`download_verify: 18/18 ok`。

## 7. 局限、风险与后续（未决）

1. **参考分工与量化 golden 风险（2026-12-22 已处置）**：非量化 16 模型 golden 仍为 ORT 1.32.0
   CPUExecutionProvider 结果（无独立 NumPy 参考实现，量化 RNE/累加顺序与 padding 边界独立核对留待
   需要时补，spec §2.1/§2.3）。
   - **kc-asm 发现 + task-80 迁移**：venv `onnxruntime 1.32.0` CPU `QLinearConv` 在通道对 int16 饱和时
     与 ONNX 规范/ReferenceEvaluator/直接 int32 公式不一致（最小例 C16,H=W=8,OC=8,K1,x[:2]=200,w[:2]=100,
     xs=ws=0.02,ys=2,yz=128：REF=136，ORT=135；负例 REF=120/ORT=121；x∈0..127 或小权重一致）。
     task-80 已将两量化模型改为规范参考：`ReferenceEvaluator`（ONNX 1.24，default opset 13→19 副本，
     自定义 `QLinearAdd`/`QLinearGlobalAveragePool`）生成 canonical
     `models/golden/{mobilenetv2_int8,shufflenetv2_int8}.ref.npz`（meta `golden_source=
     onnx.reference.ReferenceEvaluator/int32`, provider=ReferenceEvaluator），紧邻 `.npz` alias 同内容；
     旧 ORT golden 保留为 `.ort.npz`（provider=CPUExecutionProvider）且差异已落盘：mobile 915/1000
     输出不同、max_abs 2.242024、mean_abs .601503、ref range [-7.04636,8.00723] vs old [-6.40578,7.36665]；
     shuffle 774/1000、max_abs 1.206800、mean_abs .250497（两者差异均集中在 ORT QLinearConv 路径）。
     报告/models.json 增 `golden_source`、`golden.legacy_ort`、`oracle.legacy_ort_diff`；
     `verify_golden` 对量化模型自动重跑 ReferenceEvaluator（max_abs=0、逐位一致）。旧报告备份为
     `models/reports/<id>_ort_oracle_history.json`。**限制**：ReferenceEvaluator 规范实现用初始器
     float32 scale 计算（直接 int64/float64 精确公式首层首 401,408 元素中 2 个 half-way 边界差 1 级），
     故其为 ONNX 规范 float32-scale 参考，不是任意精度；两模型当前仍无 plan/未编译、未真机（07:09
     当前编译器 local-only 复跑 blocked：`E_LOWERING_UNSUPPORTED QuantizeLinear×1`；主报告保留历史
     fail 快照并附 `latest_local_only_recheck_0709`），M1 15/15 不受影响。f16/f32 非量化路径不受
     QLinearConv bug 影响。
2. **无编译/真机证据**：本任务未调用 xmnpu 编译器/未接设备，所有模型“编译状态=未编译”；P0 烟雾三模型
   的编译与真机验收属于后续任务（真机需遵守持锁/超时/不重启红线）。报告里的 `run_ms/load_ms` 是主机
   单线程 ORT CPU 数值，`process_maxrss_kb` 是**整个进程峰值 RSS**（含 Python/ORT 库，~600MB 与模型
   大小无关），不能当作 NPU 性能或 arena 峰值；性能基线口径（spec §2.6）需在 P4/真机另测。
3. **动态输出 shape**：`mobilenetv2`/`mobilenetv2_int8` 输出符号 `batch_size`，`tinyyolov3` 输出含
   NMS/Loop 动态维；prepare 只静态化输入 batch，未改图/未折叠 `Shape` 子图。编译器前端需在静态输入下
   推导/折叠，否则 Reshape 目标 shape 不可得。
4. **IR3 模型 initializer 输入**：squeezenet11/emotion_ferplus/resnet18_v2 保留同名 graph.input 仅因
   checker；编译器 importer 必须过滤，不能当真实输入或要求 feed。models.json 的 `inputs`/`input_spec`
   已过滤，但原始 prepared ONNX 的 graph.input 仍含这些名字（ONNX IR3 限制，无法同时满足 checker 与
   删除）。
5. **tinyyolov3 非目标算子**：Loop×4（含 12 个子图节点）与 NonMaxSuppression×1 属 v1 非目标；模型库
   将其列入 `out_of_scope`，后续编译应明确诊断/分段，不得静默忽略。
6. **量化模型自定义域**：`mobilenetv2_int8`/`shufflenetv2_int8` 依赖 `com.microsoft::QLinearAdd`（12）与
   `com.microsoft::QLinearGlobalAveragePool`（1）；编译器需等价别名/分解或声明不支持。输入/输出为 f32
   （QDQ 边界），量化验收按 spec §2.3；golden 现由 ReferenceEvaluator+自定义规范算子生成（见第 1 条），
   不再以 ORT QLinearConv 作为量化真值；e2e `default_case`/`load_golden_checked` 优先 `.ref.npz` 并透出
   `golden_source`，`--verify-golden` 对 int8 自动走 ReferenceEvaluator。
7. **opset import 冗余域**：两个 int8 模型保留多域 opset import（training/nchwc/ml 等），部分未使用；
   `onnx.checker` 与 ORT 可接受，但 P1 importer 若按 opset 表严格校验需容忍/清理未用域。
8. **输入规则语义**：`tinyyolov3` 的 `image_shape` 用 uniform[-1,1] 仅为数值 smoke；`efficientnet_lite4`
   输入为 NHWC；后续编译验证若需真实语义输出，应单独定义预处理输入规格（当前模型库统一 seed=0 规则）。
9. **大文件不入库**：`models/onnx`（354MB）、`models/prepared`（354MB）、`models/golden/*.npz`（15MB）
   已被 `models/.gitignore` 排除；下载/再现依赖 `sources.json`+`manifest.json`+`download_models.py`。
10. **后续可做**：把 `models/models.json` 的 `op_gap` 与 P1 编译器任务对接；加入 xmnpu 编译产物与 golden 的
   `--compare` 流程；按需补独立 NumPy 参考（重点 QLinearConv/QLinearAdd）；为 P1 新增算子补充对应模型的
   golden 回归。

## 8. 变更记录

- 2026-12-22 10:37：两 int8 模型最终口径更新为 `P1-d semantic local PASS; compile/device pending
  (E_INT8_COMPILE_NOTIMPL)`（kc-asm/kc-ir `xmnpu_onnx_int8.py` + `xmnpu_int8_ops.py` + GC/compile hook
  落盘；`test_xmnpu_onnx_int8.py --verify` 2/2 PASS、ReferenceEvaluator/int32 0/1000 mismatch、max_abs=0；
  e2e local-only/dry-run 均 `E_COMPILE_ERROR: [E_INT8_COMPILE_NOTIMPL] op=quant_u8_f32`，无假 plan、未真机、非 e2e local PASS）。
  `m1_*_int8.json` 新增 `p1d_semantic_local`/`status_text` 并保留旧 golden migration；`models.json`
  同步 p1d 字段与计数（device_pass 15 / p1d_pending_compile 2 / local_fail 1 / blocked 0）；
  P4 base-15 真机队列 15/15 PASS 证据见 `notes/xmnpu-p4-device-queue.md` §7、`notes/xmnpu-p4-bench.md` §7。
- 2026-12-22：task-80（kc-model）两 int8 golden 改用 ReferenceEvaluator/规范口径（`.ref.npz` canonical +
  `.npz` alias + `.ort.npz` 旧备份），记录 legacy ORT diff、`golden_source` 透出、model_lib/e2e/测试 8/8 更新。
- 2026-12-21：P0-MODEL（kc-model，task-36）首版：模型库 18/18 下载校验、prepare/静态化、ORT oracle/golden、
  误差比较/报告/models.json、测试 7/7、算子缺口与 P1 建议、P0 烟雾三模型状态。
