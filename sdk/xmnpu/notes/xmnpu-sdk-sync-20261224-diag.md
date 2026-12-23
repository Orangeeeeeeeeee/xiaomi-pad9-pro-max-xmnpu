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

---

## 2026-12-24 03:52 验收口径校准与夹具隔离补同步（同轮收尾）

- 触发：P4 非 CNN 证据新增 `artifacts/xmnpu/p4_noncnn/<model>/elfs/convSplitHW.elf` 副本，被
  全局 artifact 索引看见，使两个既有缺失/禁用 alias 基线夹具测试失败；为恢复回归且不删除
  evidence，测试改为在空临时 `elf_root` 下隔离执行（guard 用 `tempfile.mkdtemp`，preflight 用
  `self.tmp` 子目录），生产 `xmnpu_guard.py` / `xmnpu_preflight.py` 逻辑未改。
- copied 4（root/SDK 逐文件 SHA-256 一致）：
  - `notes/xmnpu-v1-acceptance.md`（60,409 B，sha256 `55e3425e66a96a066c8552b66d596fcca68ada911fbdb9793acceabe31b4a6ff`）：头部口径更新为 2026-12-24、当前更新注、§0 一页结论（15/15 f16、int8 两整模型、P4 非 CNN 5/5 独立门禁、23 模型 e2e/CI、R1c cache-flush、默认 memplan 4.11×、测试基线），§1–§5 明确标为 2026-12-22 历史快照。
  - `notes/xmnpu-toolchain-status.md`（114,646 B，sha256 `fb4b37ed4479905fc207f8f74ae5ef6debc348584d9213285c2d3ce17299102c`）：新增 §56（夹具隔离与验收校准）。
  - `tools/test_xmnpu_guard.py`（341,815 B，sha256 `1f0afb6b6aee50fc128b69a7ee40a638bd6e580c7bcd44f6ab19867dc302541f`）：缺失 ELF 测试改用空 `elf_root`。
  - `tools/test_xmnpu_preflight.py`（80,397 B，sha256 `273a7e634ad0aacd4cf788e85b8374495d51d96eee9a9f57b157b688dba3e85b`）：convSplitHW alias 禁用测试改用空 `elf_root`，以 `any` 匹配 convSplitHW 后继续校验其余 missing 项 waived。
- 验证（根仓库、离线、无设备）：`test_xmnpu_guard.py` 184/184、`test_xmnpu_preflight.py` 65/65、QA 26/26、`test_xmnpu_e2e_model.py` 29/29、`test_xmnpu_e2e_registry.py` 3/3、`test_xmnpu_noncnn.py` 52/0、`test_xmnpu_noncnn_device.py` 13/13。
- 计数（`tree_stat`，排除 `__pycache__`）：本轮无新增文件，终版 209 tools / 197 篇 notes（notes/ 200 文件），全 SDK 1,287 文件 / 294,399,553 B；artifacts/二进制/models 不随 SDK 同步。本段追加到本 note，无新增文件。
