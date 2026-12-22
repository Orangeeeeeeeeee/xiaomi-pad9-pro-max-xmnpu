# xmnpu 真实模型目录、能力状态矩阵与 15 模型真机路线

> 更新时间：2026-12-22 10:37（kc-model，P4 base-15 真机队列完成）。数据源：`models/models.json`（10:30 同步；权威 `e2e`/`e2e_summary`）、`models/reports/m1_<id>.json`、`models/reports/p4_device_20261222_100852.json` + `p4_device_bench_20261222_100852.json`（15/15 PASS，10:08:52–10:18:29；475 文件快照 `e27e5145cd6ecac0`；32 次检查不变）、`models/reports/m1_*_history_*.json`。
> **最新最终状态**：**15 个 v1 f16 目标全部真机 PASS（15/18），M1 gate 5/5；无未解决 device fail。** `googlenet` tileir `b89729e8766096dc…`（3,071,933B, 5283/3000, tile_elf `tile_c28ec5ad19bc.elf` sha `7bbb9027…`, device .00049862/ULP6/0, 11.81s）；`densenet121` tileir `74a6edaf405d79e0…`（4,357,751B, 8042/3000, tile_elf `tile_861b64d7bd92.elf` sha `ceb5e531…`, device .02354527/ULP1372/0, 26.27s）；其余 13 模型 off（见 §4 表，旧 `0ab23178`/`0fd768a7`/Phase1 历史保留）。**两 int8** = `P1-d semantic local PASS; compile/device pending (E_INT8_COMPILE_NOTIMPL)`（2/2 bitwise 0/1000；不是 M1 真机 PASS、不是 e2e local PASS）；`tinyyolov3` = v1 非目标 local fail。`models.json e2e_summary` 计数：device_pass 15 / p1d_semantic_local_pass_compile_pending 2 / local_fail 1 / blocked 0。
> **P4 追加**：18 模型来源/许可/prepared/golden 完整目录见 `notes/xmnpu-p4-model-catalog.md`；离线准备基准 `models/reports/p4_bench.json`（`notes/xmnpu-p4-bench.md` §1–§6）+ 真机 base-15 基准 `models/reports/p4_device_bench_20261222_100852.json`（`notes/xmnpu-p4-bench.md` §7）；负例诊断矩阵 23/23 见 `notes/xmnpu-p4-robustness.md`；P4 队列执行/失败现场见 `notes/xmnpu-p4-device-queue.md` §7。设备空闲（base 真机完成）；P3 优化对照队列 task-88 与 kc-p3 对齐准备，设备窗口等 lead 统一安排。

## 0. 口径与一页结论

- **真实模型**：优先全部来自公开 ONNX Model Zoo（`https://github.com/onnx/models`，模型路径见下表；
  许可按仓库/models/README.md 说明：模型来自公开研究/基准项目，用于研究/互操作；各模型可能有各自上游条款，
  登记前由 `models/README.md` 与 `models/sources.json` 保留来源/许可记录）。大权重不入 git，只在本地 `models/`
  并由 `models/models.json` 保存 raw/prepared sha256 与 manifest。
- **状态计数（2026-12-22 03:35，18 个主报告最终核对）**：**device/pass 15**（`mnist`、`super_resolution`、`mobilenetv2`、`squeezenet11`、`resnet18_v2`、`densenet121`、`emotion_ferplus`、`tinyyolov2`、`googlenet`、`inceptionv1`、`ultraface_rfb320`、`candy`、`mosaic`、`shufflenetv2`、`efficientnet_lite4`）+ **local/fail 3**（`tinyyolov3` v1 非目标 Loop/NMS、`mobilenetv2_int8`/`shufflenetv2_int8` P1 二期）+ blocked 0。**15 个 v1 f16 目标全部真机 PASS（M1 gate 5/5；M1 5 个 = mnist、super_resolution、mobilenetv2、squeezenet11、resnet18_v2）。**
- **真机 PASS 证据口径**：15 个 device/pass 均有冻结队列 0301/前序冻结队列的单次真机 PASS 证据（led 放行、`.devlock`、timeout、健康/快照前后 OK、无 fault、Sync=0）；旧 plan/旧失败/旧本地 PASS 全部保留 `m1_*_history_*.json`。详见 §4 全表、报告 §23。
- **mosaic 容差说明**：device max_abs=1.043999 但声明 atol=0.6/rtol=0.02 门禁 fail_count=0（|ref| 大处相对误差内；2026-12-22 lead/kc-ir 对 candy/mosaic 深 f16 累积累差裁决 `notes/xmnpu-candy-mosaic-f16-tolerance.md`），非缺陷；candy device 0.565681。
- **当前冻结/安全状态**：队列 0301 快照用于全部 10 个设备 PASS（沙箱 `tools/xmnpu_tilegen.py` 与 `notes/` record-only，生产工具严格未变）；当前设备无进行中任务；等 lead 通知 kc-asm task-74 Phase1 后重编 densenet121 local+preflight→单次真机复验；P2 探针（kc-elem task-75）等 lead 排窗口。本代理不自行触设备。

## 1. 18 个注册模型：来源、opset、shape 与当前能力矩阵

### 1.1 15 个 v1 f16 目标模型（5 M1 + 10 extended）

统一许可/来源：ONNX Model Zoo（`https://github.com/onnx/models`；下表路径相对于仓库根；raw URL 形如
`https://github.com/onnx/models/raw/main/<path>`）。opset 列为“原始→prepare 后 13”；输入/输出为
`models.json` 的静态 f32 逻辑 shape（E2E 按 NCHW→NHWC f16、channel_align=16 契约映射；NHWC 模型按原 layout）。
“local”为 `models/reports` 主报告 summary 的 local 指标（`max_abs / max_ulp / fail_count`）；
“device”为 `checks.device` 的当前/历史真机结果（二者的 max_abs 可能不同，不能混用）。plan sha 均为 sha256 前 12 位。

| 模型 id | 来源 path（ONNX Zoo） | opset | 输入 → 输出（f32） | 节点 / prepared sha12 | local 主报告 | device 证据（plan sha12） | blocker / 下一步 |
|---|---|---|---|---|---|---|---|
| `mnist` | `validated/vision/classification/mnist/model/mnist-12.onnx` | 12→13 | [1,1,28,28] → [1,10] | 12 / `d50d717f86c1` | PASS `0.0058292/10/0` | **PASS** 01:16 `0.00485265/10/0`（`5c650c473905`） | M1 已完成（49 nodes 单图） |
| `super_resolution` | `validated/vision/super_resolution/sub_pixel_cnn_2016/model/super-resolution-10.onnx` | 10→13 | [1,1,224,224] → [1,1,672,672] | 12 / `e3472f705af5` | PASS `0.00193548/6519/0` | **PASS** 01:42 新 split `0.00193548/6455/0`（`baa804278ab7`，3 段）；旧 16:04 单图 PASS 保留 | M1 已完成 |
| `mobilenetv2` | `validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx` | 12→13 | [1,3,224,224] → [1,1000]（原输出 batch 动态，E2E 按 1） | 106 / `def147e93549` | PASS `0.0423231/14718/0`（tol 0.05/0.02） | **PASS** 00:55 `0.040369987/15115/0`（`04a6102f86d8`；自动 split 4 段） | M1 已完成；rc139 历史已由 auto-split 修复 |
| `squeezenet11` | `validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx` | 7→13 | [1,3,224,224] → [1,1000] | 67 / `3fd274a85fa2` | PASS `0.01524329/328/0` | **PASS** 00:38 `0.01914954/121/0`（`8629fa11a099`） | M1 已完成；旧全 NaN 已归因几何 bug |
| `resnet18_v2` | `validated/vision/classification/resnet/model/resnet18-v2-7.onnx` | 7→13 | [1,3,224,224] → [1,1000] | 69 / `2c1c8fc24d47` | PASS `0.01482773/458/0` | **PASS** 00:38 `0.01482773/458/0`（`1c7db427d821`） | M1 已完成；历史 3 次 FAIL 均已归因修复 |
| `googlenet` | `validated/vision/classification/inception_and_googlenet/googlenet/model/googlenet-12.onnx` | 12→13 | [1,3,224,224] → [1,1000] | 143 / `7fe47aeb8203` | PASS `0.00049862/6/0`（guard 0/698；5283 nodes split3000） | **PASS** 03:09 `0.00049862/6/0`（`0fd768a7`；2 段，16.05s） | 已完成（M1+扩展 15/15 目标之一）；LRN 向量化修复；旧 01:43 StreamSync=10 fail history 保留 |
| `inceptionv1` | `validated/vision/classification/inception_and_googlenet/inception_v1/model/inception-v1-12.onnx` | 12→13 | [1,3,224,224] → [1,1000] | 144 / `0eb1d69e02d8` | PASS `0.00021957/5/0`（5002 nodes split3000） | **PASS** 03:16 `0.00021957/5/0`（`92381185`；2 段，17.54s） | 已完成；同 LRN 向量化修复；旧 blocked history 保留 |
| `densenet121` | `validated/vision/classification/densenet-121/model/densenet-12.onnx` | 12→13 | [1,3,224,224] → [1,1000,1,1] | 1152 / `4d613552221d` | PASS `0.02159214/11634/0` | **PASS** 04:11 `0.02354527/10554/0`（`0ab231787ced5737`；Phase1 tile_pointwise；split 3000/in-list 671/3 段；旧 `1972129af7f5` history 保留） | 已完成；03:42 trial 报告已归档恢复，04:02 guard 登记后 04:11 复验 PASS |
| `emotion_ferplus` | `validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx` | 8→13 | [1,1,64,64] → [1,8] | 58 / `64223a8cfc0e` | PASS `0.00153096/41/0` | **PASS** 01:16 `0.00165303/46/0`（`feb347374a09`；937 nodes 单图） | 已完成 |
| `ultraface_rfb320` | `validated/vision/body_analysis/ultraface/models/version-RFB-320.onnx` | 9→13 | [1,3,240,320] → [1,4420,2]、[1,4420,4] | 287 / `6d063aba993b` | PASS `0.00097382/623/0`（两输出） | **PASS** 03:19 `0.000890/507/0`（`cfb7fb4f`；1882 nodes 单图，7.58s） | 已完成 |
| `shufflenetv2` | `validated/vision/classification/shufflenet/model/shufflenet-v2-12.onnx` | 12→13 | [1,3,224,224] → [1,1000] | 274 / `30fa1973ba13` | PASS `0.03539896/1305/0` | **PASS** 03:24 `0.03539896/921/0`（`dca6d03b`；5997 nodes/2 段，10.05s） | 已完成 |
| `candy` | `validated/vision/style_transfer/fast_neural_style/model/candy-9.onnx` | 9→13 | [1,3,224,224] → [1,3,224,224] | 124 / `3358b79b8c02` | PASS `0.68717957/20681/0`（声明容差 0.6/0.02） | **PASS** 03:21 `0.565681/20744/0`（`b17438ef`；23262 nodes/8 段/in-list652，43.07s，atol .6） | 已完成；容差裁决见 `notes/xmnpu-candy-mosaic-f16-tolerance.md` |
| `mosaic` | `validated/vision/style_transfer/fast_neural_style/model/mosaic-9.onnx` | 9→13 | [1,3,224,224] → [1,3,224,224] | 124 / `ca21d11c617f` | PASS `1.33270264/22266/0`（声明容差 0.6/0.02） | **PASS** 03:22 `1.043999/21517/0`（`d47526af`；23262/8 段/in-list652，42.78s，atol .6/rtol .02 通过，非缺陷） | 已完成；max_abs>atol 但 gate fail_count=0，按 lead 容差裁决记录 |
| `tinyyolov2` | `validated/vision/object_detection_segmentation/tiny-yolov2/model/tinyyolov2-8.onnx` | 8→13 | [1,3,416,416] → [1,125,13,13] | 33 / `373d76693852` | PASS `0.01669025/12256/0`；guard 0/476 | **PASS** 01:40 `0.015150070/12367/0`（`ba3db60e8170`；12,250 nodes，split 5 段 3000×4+250，in-list 3573 行/213KB；sync 均 0，elapsed 109.23s） | 第 13 个真机 PASS；首段 W416/H18/smem520704 已验证；旧 fail 0102/0110 history 保留 |
| `efficientnet_lite4` | `validated/vision/classification/efficientnet-lite4/model/efficientnet-lite4-11.onnx` | 11→13 | [1,224,224,3] → [1,1000] | 189 / `515d45d555d6` | PASS `0.00035898/22/0` | **PASS** 03:26 `0.0004433/20/0`（`38d3cee1`；38606 nodes/13 段/in-list1682，30.68MB，93.89s） | 已完成；旧 blocked 报告保留 |

说明：`models/reports/m1_<id>.json` 的 `summary.max_abs/max_ulp` 是该次主报告 run 的 local 指标（device 主报告
也保留 local summary 用于复现）；**真机数值必须读 `checks.device` 或对应 history 的 `outputs/compare`**。
上表 device 的 `max_abs/max_ulp` 已按该来源列出。各模型 `models.json` 还记录了 tolerance 的
`ruling/source`（默认 atol=rtol=0.02；mobilenetv2=0.05/0.02；candy/mosaic=0.6/0.02；int8 exact）。

### 1.2 3 个非 v1 / P1 二期模型（不计入 15 真机目标，但保留诊断登记）

| 模型 id | 来源 path（ONNX Zoo） | opset | 输入 → 输出 | 节点 / prepared sha12 | 当前状态（主报告） | 归类 / 路线 |
|---|---|---|---|---|---|---|
| `mobilenetv2_int8` | `validated/vision/classification/mobilenet/model/mobilenetv2-12-int8.onnx` | 12+ms domains→13 | [1,3,224,224] → [1,1000] | 74 / `6c0cb71feaad` | 主报告保留 local/fail（历史 QLinearAdd/自定义域）；07:09 本地复跑当前为 blocked `E_LOWERING_UNSUPPORTED QuantizeLinear×1`；**尚无 plan、未真机**；golden=`models/golden/mobilenetv2_int8.ref.npz`（ReferenceEvaluator/int32，旧 ORT `.ort.npz` 保留） | P1 第二阶段（精确逐位路线）；`v1_diagnostic_only=true, m1_gate=false` |
| `shufflenetv2_int8` | `validated/vision/classification/shufflenet/model/shufflenet-v2-12-int8.onnx` | 12+ms domains→13 | [1,3,224,224] → [1,1000] | 202 / `dafdc10d6ed2` | 主报告保留 local/fail（历史 u8 MaxPool 不支持）；07:09 本地复跑当前为 blocked `E_LOWERING_UNSUPPORTED QuantizeLinear×1`；**尚无 plan、未真机**；golden=`models/golden/shufflenetv2_int8.ref.npz`（ReferenceEvaluator/int32，旧 ORT `.ort.npz` 保留） | 同上 |
| `tinyyolov3` | `validated/vision/object_detection_segmentation/tiny-yolov3/model/tinyyolov3-11.onnx` | 11→13 | [1,3,416,416]+[1,2] → [1,None,4]、[1,80,None]、int32[1,unk,3] | 321 / `bfc37d94eec0` | fail `E_COMPILE_ERROR`：`Loop` 控制流不在 v1；NMS 非目标 | 非 v1 诊断；`replacement=tinyyolov2`；`m1_gate=false` |

> **2026-12-22 07:10 task-80 golden 标注**：两 int8 的 golden 已迁移为 ReferenceEvaluator/int32 规范参考
> （`.ref.npz` canonical + `.npz` alias；旧 ORT golden 保留 `.ort.npz`；legacy diff 915/1000 max 2.242、
> 774/1000 max 1.207），e2e 报告 `golden`/`checks.golden` 与 `models.json` 已写入 golden_source；但两模型
> **当前尚未编译、无 plan、未真机**（不计入 15/18 device PASS）。主报告 status/blockers 保留历史编译失败
> 快照，`latest_local_only_recheck_0709` 记当前 blocked（QuantizeLinear）——v1 15/15 gate 不受影响。

## 2. 达到 P4 “≥15 真实模型真机 PASS”的路线

### 2.1 现有 18 模型路线（正好 15 个 v1 f16 模型）

| 批次 | 模型 | 数量 | 当前证据/条件 | 关键动作/风险 |
|---|---|---|---|---|
| 已完成真机 PASS | mnist、super_resolution、mobilenetv2、squeezenet11、resnet18_v2、densenet121、emotion_ferplus、tinyyolov2 | 8 | 8 个均为主报告 device/pass（superres 含 01:42 新 split PASS，旧 16:04 单图 PASS 保留；tinyyolov2 为 01:40 5 段新 plan PASS） | M1 gate 5/5 已完成；后续只按冻结快照维护 |
| Local PASS，待设备窗口 | ultraface_rfb320、shufflenetv2、candy、mosaic、inceptionv1 | 5 | 均 local PASS、guard strict 0 err；ultraface/shufflenet/candy/mosaic 已 local 报告，inceptionv1 01:51 自 kc-ir 临时报告刷新并标 waiting_device（5002 nodes split 3000）；candy/mosaic 为声明容差 0.6/0.02 | 解冻后 lead 逐批放行（extended 需 `--allow-extended-device`）；重点验证 candy/mosaic 数值容差与 inceptionv1 LRN 路径 |
| 修复/解锁后真机 | googlenet、efficientnet_lite4 | 2 | googlenet 01:43 device FAIL（`efade60954c9`，首段 `StreamSync=10`；根因=LRN fmaF32 大 len 串行超时）；efficientnet_lite4 仍 blocked（Transpose/grouped Conv） | googlenet 等 kc-ir/k-guard 修复（elem_affine_f32 + ELF 白名单）→ 新冻结重编 local PASS → lead 放行单次真机；inceptionv1 同风险暂缓；efficientnet_lite4 等解锁。若 2 个中任一不过/长期阻塞，则启用 2.2 候选补充 |
| 合计 v1 目标 | 15 | — | 8 + 5 + 2 = 15 | 当前距离目标：再需 7 个 device PASS（5 local PASS + googlenet 修复 + efficientnet_lite4 解锁） |

### 2.2 候选补充/替换模型（ONNX Zoo，已核对路径与文件大小；尚未下载/注册）

以下均为 ONNX Model Zoo 公开模型，许可按 Zoo 仓库说明（同 §0），预期为静态分类模型，补足/替换
googlenet、efficientnet_lite4 中若出现长期阻塞的项目；注册前需在
`models/sources.json` 加来源、`models/README.md` 记来源/许可、`tools/xmnpu_model_lib.py prepare` 验证
opset/shape 和 op 缺口，并跑 local/guard 后才可申请真机放行。

| 优先级 | 候选 ONNX 路径（ONNX Zoo） | 文件大小 | 预期 opset / 算子族 | 理由 / 风险 |
|---|---|---|---|---|
| 1 | `validated/vision/classification/squeezenet/model/squeezenet1.0-9.onnx` | 4,952,222 B (~4.72 MiB) | opset 9；Conv/Relu/MaxPool/Concat/Dropout/Softmax/Reshape | 与已 PASS 的 squeezenet11 同族，体积最小，最易快速补齐 1 个真机 PASS |
| 2 | `validated/vision/classification/resnet/model/resnet34-v1-7.onnx` | 87,302,588 B (~83.3 MiB) | opset 7；Conv/BN/Add/Relu/GAP/Gemm（与 resnet18_v2 同族） | 真机构造和工作模式已被 resnet18_v2 验证，风险低；需下载/哈希/注册 |
| 3 | `validated/vision/classification/resnet/model/resnet50-v1-7.onnx` | 102,583,340 B (~97.8 MiB) | opset 7；同 ResNet 族 | 同上，权重更大一些；可替换/补齐 |
| 4（大文件后备） | `validated/vision/classification/vgg/model/vgg16-7.onnx` | 553,437,328 B (~527.8 MiB) | opset 7；Conv/Relu/MaxPool/Gemm 序列 | 算子简单但 >500MB，下载/准备/内存成本高，仅最后后备 |
| 5（大文件后备） | `validated/vision/classification/alexnet/model/bvlcalexnet-9.onnx` | 243,863,542 B (~232.6 MiB) | opset 9；Conv/Relu/LRN?/MaxPool/Gemm（需 prepare 核查 LRN） | 可能含 LRN；仅在有 LRN lowering 或其它候选均不可用时考虑 |

> 说明：`resnet34-v1-7`/`resnet50-v1-7`/`squeezenet1.0-9` 已通过 GitHub API 核对路径与 HTTP
> Content-Length；预期 opset/shape 仍以实际 `prepare` 与 ONNX checker 为准。若加入 2 个候选且真机通过，
> 即使现有 15 路线中 2 个阻塞，也可达 15 个 device PASS；target 模型总数仍以 lead/P4 清单冻结为准，
> 新模型需保持相同精度口径（默认 atol/rtol 0.02；量化另列）。

### 2.3 当前缺口（与 15 目标的最短路径对应）

1. **设备窗口/解冻**：lead 统一放行；每次 lead 批准后按冻结快照/单次持锁/健康检查执行，失败停队列。
   当前队列 0133 在 googlenet StreamSync=10 后暂停，无 lead 新放行不触设备。
2. **googlenet（device FAIL，首要缺口，根因已定）**：01:43 plan `efade60954c9…` 首段 `StreamSync=10/DeviceSync=10`（3806.405ms→rc8），
   无 fault/无输出/设备健康、快照不变。根因：LRN×2 展开 288 个 `fmaF32Kernel`（len 262080×144+200704×72+77952×72，共 57,802,752 标量；全 plan asm 313/57,812,791）
   串行执行超过 ~3.8s 看门狗；非 local/几何/参数/工具 bug。修复方向：kc-conv2 512-lane `elem_affine_f32`（本地小图 diff0，googlenet local PASS `427db20d` 待新冻结复核）+
   kc-guard task-72 动态 ELF `elem_c0d985b8.elf` 白名单 + kc-ir task-73 `tools/xmnpu_ops.py`；完成后按新冻结重编 local PASS/guard → lead 放行单次真机（可先首段/全段），原 plan 不重试。
3. **efficientnet_lite4**：仍 blocked（Transpose x1/grouped Conv）；待 kc-ir 解锁后 local precheck→真机。
4. **ultraface/shufflenet/candy/mosaic/inceptionv1（第 9–13 个）**：已 local PASS；依次设备验证，注意双输出/
   声明容差（candy/mosaic atol 0.6）与 inceptionv1 waiting_device/同 LRN 风险（向量化 LRN 前暂缓）。静态 asm_param 扫描：仅 googlenet/inceptionv1 含 LRN；ultraface 25 个 fmaF32（总 813,280）为中等观察项；candy/mosaic 975 短 fma（max 128/总 104,000）低风险；其余无 LRN/大 fma；详见 `m1-report.md` §22。
5. **已经完成的重验**：super_resolution 01:42 新 split PASS；tinyyolov2 01:40 5 段 PASS。
6. **非 v1 项**：tinyyolov3（Loop/NMS）保持诊断 fail；两个 int8 列为 P1 第二阶段，不与“15 个 f16 真机”混计。
7. **候选补充**：若 googlenet/efficientnet_lite4 长期未解，按 §2.2 注册 squeezenet1.0-9 + resnet34-v1-7。

## 3. 复现/维护命令（只读或 local-only；不含设备操作）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py                       # 当前 27/27 PASS
PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --list-models
PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models all --local-only --report-dir models/reports
```

真机命令仅在 lead 按当前 plan sha 放行后经 guarded wrapper 执行（见 `notes/xmnpu-m1-smoke.md` /
`notes/xmnpu-m1-report.md` §20）；本代理禁止自行触设备、不得修改生产 lowering/compile/convgen/GC/guard，
设备只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`。

## 4. 最终真机验收全表（2026-12-22 03:35，队列 0301 完成；权威覆盖 §1–§2 中旧“待办”描述）

> 列表与 `models/models.json` `e2e`、`models/reports/m1_*.json`、`notes/xmnpu-m1-report.md` §23 一致。15/18 注册模型 device PASS = 15 个 v1 f16 目标全过（M1 gate 5/5）；剩余 3 个 local/fail：`tinyyolov3`（v1 非目标 Loop/NMS）、`mobilenetv2_int8`、`shufflenetv2_int8`（P1 二期量化，无 plan）。

| 模型 | 最终状态 | plan sha12 | nodes / split / in-list | device 关键指标（max_abs / ULP / fail） | 备注/历史 |
|---|---|---|---:|---|---|
| `mnist` | device PASS | `5c650c473905` | 49 / 0 / — | 0.00485265 / 10 / 0 | M1；01:16 单图 |
| `super_resolution` | device PASS | `baa804278ab7` | 6519 / 3 段 / — | 0.001935482 / 6455 / 0 | M1；01:42 新 split，旧单图 PASS 保留 |
| `mobilenetv2` | device PASS | `04a6102f86d8` | 11380 / 4 段 / — | 0.040369987 / 15115 / 0 | M1；auto-split 修复 rc139 |
| `squeezenet11` | device PASS | `8629fa11a099` | 2176 / 0 / — | 0.01914954 / 121 / 0 | M1；00:38，旧 16:56 NaN history |
| `resnet18_v2` | device PASS | `1c7db427d821` | 3242 / 0 / — | 0.01482773 / 458 / 0 | M1；00:38，三次历史 fail history |
| `densenet121` | device PASS | `0ab231787ced` | 8042 / 3000（3 段）/ in-list 671 | 0.02354527 / 10554 / 0 | 04:11 Phase1 复验（tile_pointwise ELF；elapsed 31.94s，573 文件快照严格不变；旧 `1972129a` history 保留） |
| `emotion_ferplus` | device PASS | `feb347374a09` | 937 / 0 / — | 0.00165303 / 46 / 0 | 01:16 单图 |
| `tinyyolov2` | device PASS | `ba3db60e8170` | 12250 / 5 段 / 3573 | 0.015150070 / 12367 / 0 | 01:40；109.23s；in-list 路径 |
| `googlenet` | device PASS | `0fd768a73ce0` | 5283 / 2 段 / — | 0.00049862 / 6 / 0 | 03:09；LRN 向量化修复；旧 fail_0143 history |
| `inceptionv1` | device PASS | `9238118531d4` | 5002 / 2 段 / — | 0.00021957 / 5 / 0 | 03:16；同 LRN 修复 |
| `ultraface_rfb320` | device PASS | `cfb7fb4fdb1c` | 1882 / 0 / — | 0.000889659（双输出）/ 507 / 0 | 03:19 |
| `candy` | device PASS | `b17438ef52bb` | 23262 / 8 段 / 652 | 0.565681 / 20744 / 0 | 03:21；atol .6/rtol .02 |
| `mosaic` | device PASS | `d47526afd83c` | 23262 / 8 段 / 652 | **1.043999** / 21517 / 0 | 03:22；atol .6/rtol .02 通过，非缺陷 |
| `shufflenetv2` | device PASS | `dca6d03becca` | 5997 / 2 段 / — | 0.03539896 / 921 / 0 | 03:24 |
| `efficientnet_lite4` | device PASS | `38d3cee17c5f` | 38606 / 13 段 / 1682 | 0.000443317 / 20 / 0 | 03:26；30.68MB；旧 blocked 保留 |
| `tinyyolov3` | local FAIL | — | — | — | v1 非目标（Loop/NMS）；无 plan |
| `mobilenetv2_int8` | local FAIL | — | — | — | P1 二期量化；无 plan |
| `shufflenetv2_int8` | local FAIL | — | — | — | P1 二期量化；无 plan |

- **验收**：M1 5/5 gate PASS，15 个 v1 f16 模型真机通过；旧 fail/旧 plan 全部归档 `m1_*_history_*.json`；主报告为最终 PASS。所有设备 run 均 lead 放行 + 冻结快照 + `.devlock` + timeout150（个别模型按 lead 指定） + 单次 + health/snapshot 检查。
- **后续**：Phase1 已完成：04:11 densenet121 新 plan `0ab231787ced5737` fresh local+preflight `--allow-waiver` + 单次真机 PASS（573 文件快照不变、guard errors0/waived674、in-list 671、3 段 split 3000；device max_abs .023545/ULP10554/fail0；`models/models.json.e2e_summary.phase1_status.status=complete_device_pass`）。当前设备空闲；P2 探针（kc-elem task-75）/后续设备窗口等 lead 通知，本代理不自行触设备、不改生产 tools、无 git 提交。

- **2026-12-22 04:16 补充**：kc-conv2 03:42 Phase1 trial 报告已归档为 `m1_densenet121_history_local_phase1_guard_unregistered_0342_0ab231787ced.json`；04:02 kc-guard 登记 `tile_pointwise_f32.elf`（sha `192de77f…`）后，**04:11 densenet121 新 plan `0ab231787ced5737` 复验真机 PASS**（主报告更新，573 文件快照不变，输出与旧 plan 一致；sidecar `/tmp/xmnpu_m1_queue_0408/densenet121/device_summary_20261222_041038.json`）。旧 `1972129a` 作为 history 保存；当前设备空闲、待 lead 排 P2/后续窗口。

## 5. P4 base-15 真机队列完成与最终口径（2026-12-22 10:37，覆盖 §4 表中旧 tileir/Phase1 行）

- **P4 队列 15/15 PASS**：`p4_device`（10:08:52–10:18:29，exit 0；`p4_device_bench` 同时间戳）；`googlenet`/`densenet121` 为 **tileir** 新计划（上），其余 13 off（见 `notes/xmnpu-p4-device-queue.md` §7 表；`models/models.json e2e` 已同步）。32 次快照检查 475 文件未变、health OK/boot_id 连续、0 fail/timeout/fault、Sync 全 0；`m1_*` 主报告未覆盖。§4 表中 `googlenet 0fd768a7`、`densenet121 0ab231787ced` 为历史主报告快照（旧 plan/history 证据保留）；最终请以 `models.json e2e`、P4 报告与本 §5 为准。
- **int8 状态（lead 裁决）**：`mobilenetv2_int8`/`shufflenetv2_int8` = **P1-d semantic local PASS; compile/device pending (E_INT8_COMPILE_NOTIMPL)**；`tools/xmnpu_onnx_int8.py` + `tools/xmnpu_int8_ops.py` + GC/compile hook 落盘后：`test_xmnpu_onnx_int8.py` 2/2 PASS（mobile 69 nodes / 13.5 / 434.4ms；shuffle 189 / 9.0 / 185.8ms；ReferenceEvaluator/int32 `.ref.npz`、0/1000、max_abs=0）；e2e `--local-only`/`--dry-run` 均 `E_COMPILE_ERROR: [E_INT8_COMPILE_NOTIMPL] op=quant_u8_f32`（无假 plan）；非真机/e2e PASS。报告 `m1_*_int8.json` 写入 `p1d_semantic_local`/`status_text`，保留旧 fail+blockers 更新为 E_INT8_COMPILE_NOTIMPL 与 golden migration 历史。
- **证据/验证**：`models/reports/p4_device_20261222_100852.json`、`p4_device_bench_20261222_100852.json`、`m1_*_int8.json`、`models/models.json`；tests `bench 6/6`、`p4_queue 13/13`、`robustness 23/23`、`model_lib 8/8`、`int8 2/2`、`e2e 27/27`。P4 gate 缺项（SDK/README/最终交付）由 lead 统筹；P3 对照队列 task-88 准备中，当前不触设备、无 git 提交。
