# xmnpu 控制流诊断修复与 SDK 补同步（2026-12-24）

> 事实源是根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 是交付快照。
> 本轮为离线修复与同步，无设备操作，无 runner/ELF/guard 变更。

- 触发：`models/prepared/tinyyolov3.onnx` 的 `Loop` 带 `body` GraphProto 属性时，
  importer 旧顺序先解码属性，报 `E_ATTR_VALUE`（“subgraph attribute 'body' ...”），
  掩盖了控制流算子属于 v1 非目标这一真实原因；与无 body 的 `Loop/If/Scan`
  已有 `E_UNSUPPORTED_OP` 口径不一致。
- 修复（`tools/xmnpu_onnx_importer.py`）：将不支持算子的 handler 缺失检查前置于
  `_decode_attrs`；支持算子的属性解码与既有 `E_ATTR_VALUE` 校验保持不变。
  `tinyyolov3` 现报 `E_UNSUPPORTED_OP`（保留 node/op，hint：
  `control-flow ops (If/Loop/Scan) are outside v1 scope; unroll the loop at export time`）；
  `tinyyolov3` 仍为 v1 非目标，不实现控制流。
- copied 4（root/SDK 逐文件 SHA-256 一致）：
  - `tools/xmnpu_onnx_importer.py`（225,872 B，sha256 `a7312ea20ec9d7da6163194e98b084c9c263f3b63694c84c61bcb5803a00de9d`）
  - `tools/test_xmnpu_ir.py`（144,393 B，sha256 `431358b5a8b1bfe0576b0548509e30607ebda0f094e385a6aba0ad2dd9624d9b`）
  - `notes/xmnpu-op-gap-audit.md`（26,277 B，sha256 `b5f16d9ab59f1360409dd28c1af098cc2b230599bd8755ac38e6413c09153d76`；头部与 §7.6 记录诊断更新）
  - `notes/xmnpu-toolchain-status.md`（112,636 B，sha256 `52f450c25ddcd971c8370301479062fa658dff444dae58ca1b3cddd55f337379`；新增 §55）
- 本轮记录随后复制到 `sdk/xmnpu/notes/xmnpu-sdk-sync-20261224-diag.md`；
  终版 **209 tools / 197 篇 notes（notes/ 200 文件）**，全 SDK 1,287 文件 / 约 294.4 MB；
  SDK 文档（`xmnpu/README.md`、`xmnpu/CHANGELOG.md`、`sdk/README.md`）已同步增补本轮说明。
- 验证（均离线、无设备）：
  - 根 `tools/test_xmnpu_ir.py` **34/34**；新增带 `body` GraphProto 的 `Loop` 回归，
    `test_real_models_prepared` 的 `tinyyolov3` 预期码改为 `E_UNSUPPORTED_OP`。
  - `tools/xmnpu_compile.py models/prepared/tinyyolov3.onnx` 文本与 `--json` 均输出
    `E_UNSUPPORTED_OP`（node=`TFNodes/yolo_evaluation_layer_1/arange__173_loop`、op=`Loop`），
    无崩溃、无 `E_ATTR_VALUE`。
  - 本地 QA `artifacts/xmnpu/qa/run_local_tests.py` **26/26**；
    `tools/test_xmnpu_noncnn.py` **52/0**；`tools/test_xmnpu_e2e_model.py` **29/29**。
  - SDK `tools/test_xmnpu_ir.py` **34/34**（`test_real_models_prepared` 因 SDK 无
    `models/prepared` 按设计 SKIP；模型回归需回根工作区）。
- 边界：只修正错误分类/诊断顺序，不改变控制流支持范围；SDK 不包含 `models/`、artifacts 与
  新二进制；无新真机窗口。
