# P4 真实模型目录（来源、许可、制备与真机状态）

> 更新时间：2026-12-22 10:37（kc-model）。权威数据仍在 `models/models.json`
> （含逐模型 `source/license/prepared/golden/e2e` 完整字段）与 `models/reports/m1_<id>.json`；
> 本文件是 P4 验收/交接用的完整目录视图。**18 个注册模型中 15 个 v1 f16 目标真机 PASS（P4 base-15
> 队列 10:08:52–10:18:29 15/15 PASS，报告 `models/reports/p4_device_20261222_100852.json`）；
> 2 个 int8 = `P1-d semantic local PASS; compile/device pending (E_INT8_COMPILE_NOTIMPL)`；
> 1 个 tinyyolov3 为 v1 非目标 local fail；blocked 0。**

## 1. 来源与许可

- 公开来源：**ONNX Model Zoo** <https://github.com/onnx/models>（`validated/vision/...`）；
  逐模型 `source.repo/path/url` 见 `models/sources.json`、`models/models.json`。
- 许可记录（`models/models.json` 每项 `license` 与 `models/sources.json` 顶层）：
  “ONNX Model Zoo (https://github.com/onnx/models)；模型来自公开研究/基准项目，
  按仓库说明用于研究/互操作；详见 `models/README.md`”。上游各模型目录可能有各自条款，
  再分发/商业使用前须复核上游 LICENSE；大权重不入 git（`.gitignore` 排除 `onnx/`、
  `prepared/`、`golden/*`，保留 `sources.json`/`manifest.json`/`models.json`/reports）。
- 下载校验：`models/download_models.py`；`manifest.json` 保存 raw sha256/大小/URL。
  18/18 下载完成；`models/sources.json` 不含独立 per-model license 字段，统一许可文本
  取 `models.json`/`models/README.md`。

## 2. 18 模型完整目录（raw sha12 / prepared sha12 / golden / 真机状态）

原始 opset 经 `tools/xmnpu_model_lib.py` prepare 统一升级到 **13**（`models/prepared/<id>.onnx`）；
prepared 文件 sha256 前 12 位见下表。`tier`：M1=核心 5，extended=扩展 10，非 v1/P1 二期 3。
真机状态取主报告 `models/reports/m1_<id>.json` 的权威 `mode/status`；`device PASS` 均有
单次冻结队列证据，历史失败/旧 plan 保留为 `m1_*_history_*.json`。

| id | tier | 来源 path（ONNX Zoo 仓库内） | raw sha12 | opset→prepared | prepared sha12 | golden | E2E 状态 |
|---|---|---|---:|---|---:|---|---|
| mnist | M1 | `validated/vision/classification/mnist/model/mnist-12.onnx` | `5c688690f8ba` | 13 | `d50d717f86c1` | `models/golden/mnist.npz` | device PASS |
| super_resolution | M1 | `validated/vision/super_resolution/sub_pixel_cnn_2016/model/super-resolution-10.onnx` | `85f36ff88cc5` | 13 | `e3472f705af5` | `models/golden/super_resolution.npz` | device PASS |
| mobilenetv2 | M1 | `validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx` | `c0c3f76d93fa` | 13 | `def147e93549` | `models/golden/mobilenetv2.npz` | device PASS |
| squeezenet11 | M1 | `validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx` | `1eeff551a67a` | 13 | `3fd274a85fa2` | `models/golden/squeezenet11.npz` | device PASS |
| resnet18_v2 | M1 | `validated/vision/classification/resnet/model/resnet18-v2-7.onnx` | `3b4d04805785` | 13 | `2c1c8fc24d47` | `models/golden/resnet18_v2.npz` | device PASS |
| densenet121 | extended | `validated/vision/classification/densenet-121/model/densenet-12.onnx` | `0294e7e88e5b` | 13 | `4d613552221d` | `models/golden/densenet121.npz` | device PASS |
| emotion_ferplus | extended | `validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx` | `a2a2ba6a335a` | 13 | `64223a8cfc0e` | `models/golden/emotion_ferplus.npz` | device PASS |
| tinyyolov2 | extended | `validated/vision/object_detection_segmentation/tiny-yolov2/model/tinyyolov2-8.onnx` | `583fb7fdc948` | 13 | `373d76693852` | `models/golden/tinyyolov2.npz` | device PASS |
| ultraface_rfb320 | extended | `validated/vision/body_analysis/ultraface/models/version-RFB-320.onnx` | `34cd7e60aeff` | 13 | `6d063aba993b` | `models/golden/ultraface_rfb320.npz` | device PASS |
| googlenet | extended | `validated/vision/classification/inception_and_googlenet/googlenet/model/googlenet-12.onnx` | `c99c507058ea` | 13 | `7fe47aeb8203` | `models/golden/googlenet.npz` | device PASS |
| inceptionv1 | extended | `validated/vision/classification/inception_and_googlenet/inception_v1/model/inception-v1-12.onnx` | `814b31a63168` | 13 | `0eb1d69e02d8` | `models/golden/inceptionv1.npz` | device PASS |
| candy | extended | `validated/vision/style_transfer/fast_neural_style/model/candy-9.onnx` | `9d11a3529d1e` | 13 | `3358b79b8c02` | `models/golden/candy.npz` | device PASS（tol atol 0.6/rtol 0.02） |
| mosaic | extended | `validated/vision/style_transfer/fast_neural_style/model/mosaic-9.onnx` | `fa646dedade8` | 13 | `ca21d11c617f` | `models/golden/mosaic.npz` | device PASS（tol atol 0.6/rtol 0.02） |
| shufflenetv2 | extended | `validated/vision/classification/shufflenet/model/shufflenet-v2-12.onnx` | `ea69821b4dd3` | 13 | `30fa1973ba13` | `models/golden/shufflenetv2.npz` | device PASS |
| efficientnet_lite4 | extended | `validated/vision/classification/efficientnet-lite4/model/efficientnet-lite4-11.onnx` | `d111689907c0` | 13 | `515d45d555d6` | `models/golden/efficientnet_lite4.npz` | device PASS |
| mobilenetv2_int8 | extended (P1 二期) | `validated/vision/classification/mobilenet/model/mobilenetv2-12-int8.onnx` | `cc028fe6cae7` | 13 | `6c0cb71feaad` | `models/golden/mobilenetv2_int8.ref.npz`（ReferenceEvaluator/int32；旧 `.ort.npz` 保留） | local fail（P1 二期 QLinearConv 未支持） |
| shufflenetv2_int8 | extended (P1 二期) | `validated/vision/classification/shufflenet/model/shufflenet-v2-12-int8.onnx` | `bf5eefde6794` | 13 | `dafdc10d6ed2` | `models/golden/shufflenetv2_int8.ref.npz`（ReferenceEvaluator/int32；旧 `.ort.npz` 保留） | local fail（P1 二期 QLinearConv 未支持） |
| tinyyolov3 | extended(non-v1) | `validated/vision/object_detection_segmentation/tiny-yolov3/model/tiny-yolov3-11.onnx` | `f715cc2d9974` | 13 | `bfc37d94eec0` | `models/golden/tinyyolov3.npz` | local fail（Loop/NonMaxSuppression，v1 非目标） |

**E2E 计数**：18 = **device PASS 15** + **local fail 3** + blocked 0。
15 PASS 全部为 v1 f16 目标（M1 5 + extended 10）；`tinyyolov3` 含 Loop/NMS（v1 非目标），
两个 int8 为 P1 二期，golden 已迁移到 ReferenceEvaluator/int32 规范口径（旧 ORT golden 保留）。
**排除说明**：`tinyyolov3` 保留在 18 模型注册/诊断库中（local fail），但不计入 v1.0
“15 个真实模型真机通过”目标——原因为其 `Loop` / `NonMaxSuppression` 属 v1 非目标控制流/算子；
两个 int8 模型同样保留 golden 与 local fail 记录，列为 P1 二期，不计入 v1 f16 门禁。
**int8 状态（2026-12-22 07:56）**：两 int8 目前为 **blocked / local fail（未编译）**，
尚无 PASS 证据；待 kc-ir task-83（`tools/xmnpu_e2e_model.py` run_case/IO precision + 
`tools/xmnpu_compile.py` 允许 f32/int8 lower）及 kc-asm 助手落盘后重验；不得提前标 pass。
历史失败/旧 plan 可查 `m1_*_history_*.json`；当前失败列表：
`models/reports/m1_mobilenetv2_int8.json`、`m1_shufflenetv2_int8.json`、`m1_tinyyolov3.json`。

## 3. 复现与验收

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_model_lib.py --verify-download   # manifest 校验
tools/mlvenv/bin/python -c "import json;m=json.load(open('models/models.json'));print(m['e2e_summary'])"
tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --list-models
tools/mlvenv/bin/python tools/xmnpu_bench.py --out models/reports/p4_bench.json --print-table
```

**局限**：本文件仅汇总已有来源/许可/产物与报告；官方 15 模型真机 PASS 是
2026-12-22 冻结队列结果（M1 gate 5/5），真机命令/健康/快照证据见 `notes/xmnpu-m1-report.md`
§23 与 `notes/xmnpu-m1-smoke.md` §14。P4 离线 bench 口径见 `notes/xmnpu-p4-bench.md`；
失败诊断缺口见 `notes/xmnpu-p4-robustness.md`。再分发模型权重前的上游许可复核由后续
交付流程负责（本仓库不提交大权重）。

**交叉核对完成（2026-12-22 10:34）**：kc-asm 落盘 `tools/xmnpu_onnx_int8.py`（30,295B）、
`tools/xmnpu_int8_ops.py` 与 `tools/test_xmnpu_onnx_int8.py`，并以 `--verify` 2/2 PASS
（mobile 69 / shuffle 189 nodes，ReferenceEvaluator/int32 `.ref.npz`、0/1000 mismatch、max_abs 0）；
独立 `GC.interpret` NHWC 物理输入注入对拍亦 0/1000；e2e `--local-only`/`--dry-run` 均
`E_COMPILE_ERROR: [E_INT8_COMPILE_NOTIMPL] op=quant_u8_f32`（有意 refuse、无假 plan）。
两模型最终状态 **`P1-d semantic local PASS; compile/device pending (E_INT8_COMPILE_NOTIMPL)`**
（非 M1 真机 PASS、非 e2e local PASS，归 P1-d 二阶段）；`m1_*_int8.json`/`models.json` 已按此口径更新，
canonical golden 仍为 `*.ref.npz`，旧 `*.ort.npz` 保留历史。

## 5. P4 base-15 真机队列完成与最终状态（2026-12-22 10:37）

- 15 个 v1 f16 目标：P4 base-15 队列 15/15 PASS（`googlenet` tileir `b89729e8…`、`densenet121`
  tileir `74a6edaf…`，其余 13 off；完整表与证据见 `notes/xmnpu-p4-device-queue.md` §7 和
  `notes/xmnpu-p4-bench.md` §7）；`models/models.json e2e_summary`：device_pass 15 /
  p1d_semantic_local_pass_compile_pending 2 / local_fail 1 / blocked 0。
- 两 int8 = `P1-d semantic local PASS; compile/device pending (E_INT8_COMPILE_NOTIMPL)`；
  `tinyyolov3` = v1 非目标（Loop/NMS）local fail/无 plan。
- P4 gate 缺项：SDK/README/最终交付文档由 lead 统筹；P3 优化对照队列 task-88 准备中（不触设备、不覆盖
  m1/p4 base 报告）。
