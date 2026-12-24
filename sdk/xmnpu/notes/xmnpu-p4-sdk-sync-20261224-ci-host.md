# xmnpu P4 CI 自包含主机回归扩展 SDK 同步（2026-12-24 18:05）

## 1. 范围与结论

- Round 26（lead）：`.github/workflows/xmnpu-local-ci.yml` 的 `host-local`
  “Self-contained compiler regressions”步骤由 3 项扩为 **9 项**——在既有
  `test_xmnpu_robustness.py`（40/40）、`test_xmnpu_conv_guard.py`（11/11）、
  `test_xmnpu_e2e_registry.py`（3/3）之外，加入
  `test_xmnpu_ir.py`（34/34）、`test_xmnpu_onnx_conv.py`（9/9）、
  `test_xmnpu_onnx_gather.py`（12/12）、`test_xmnpu_onnx_gather_k64.py`（13/13 + 诊断）、
  `test_xmnpu_onnx_slice.py`（8/8）、`test_xmnpu_onnx_groupconv.py`（8/8）。
- 这些测试不需要 `artifacts/`、18 模型 baseline、`models/prepared` golden 或网络。
  已验证 `git archive e16c61f` 生成的无 artifacts/prepared/golden 干净树逐条运行 9 项全部 rc=0
  （约 55 s；robustness 27 s，其余每项 ≤5 s），PyYAML `safe_load` 校验 workflow 语法通过。
- **仅 CI 配置与文档**：无编译器代码/内核/ELF/plan、无 guard/preflight 规则或 waiver 变更、
  **未触设备/ADB、未在 GitHub 远端实际触发**。工作流文件仅存在根仓库（按 CI 约定不同步到 SDK）。
- 不改变既有测试边界：`test_xmnpu_lowering.py` 需要未入库 MNIST golden，未加入自包含步骤；
  `test_xmnpu_compile.py` 等仍需 artifacts 条件跳过。

## 2. 同步文件（root → `sdk/xmnpu/`，逐字节一致）

| 文件 | 大小 | sha256 | 状态 |
|---|---:|---|---|
| `notes/xmnpu-p4-noncnn.md` | 36,496 | `39ed6a9fbf9a3cbc05b5fefda7cc689da6be567227b78cfce50002d3a09f5f87` | 更新（§8 追加 9 项自包含测试与干净树验证） |
| `notes/xmnpu-toolchain-status.md` | 174,067 | `37e132ec4b10327bda407f066d100b74f549fc06ad240e9fe8e400b3055c1c06` | 更新（§80） |
| `notes/xmnpu-v1-acceptance.md` | 81,786 | `9bf9b855c2f4f1411c539eb2af357745f3eff19dccbf3c7868574b1dfca19948` | 更新（18:05 口径与 CI 9 项 bullet） |
| `notes/xmnpu-p4-sdk-sync-20261224-ci-host.md` | 本文 | — | 新增同步记录 |
| `.github/workflows/xmnpu-local-ci.yml` | 6,140 | `abe811f255c633e8feaed02b0135be47b0f4b66f1811d83aec054840c0ff8e57` | 仅根仓库（不同步；无 SDK 副本） |

- 无工具、内核、ELF、guard/preflight、device runner 变更。
- 同步产物：更新 3 篇 notes、新增 1 篇 notes（本文）、更新 README/SDK 文档；workflow 不同步。

## 3. 验证证据

- 干净树（`git archive e16c61f`，`/tmp/xmnpu_clean_ci`，无 artifacts/prepared/golden）：
  9 项自包含主机测试全部 rc=0。逐项：
  - `test_xmnpu_robustness.py --no-write` 40/40（约 27 s）
  - `test_xmnpu_conv_guard.py` 11/11
  - `test_xmnpu_e2e_registry.py` 3/3
  - `test_xmnpu_ir.py` 34/34
  - `test_xmnpu_onnx_conv.py` 9/9
  - `test_xmnpu_onnx_gather.py` 12/12
  - `test_xmnpu_onnx_gather_k64.py` 13/13（含诊断）
  - `test_xmnpu_onnx_slice.py` 8/8
  - `test_xmnpu_onnx_groupconv.py` 8/8
- `test_xmnpu_lowering.py` 在该干净树因缺 `models/prepared/mnist.onnx` 失败，故不加入自包含步骤。
- workflow 改动后仅做 PyYAML 解析与文档检查；无设备/ADB/plan/ELF/evidence 变更。

## 4. 文档与计数

- 更新：`README.md`（CI 自包含 9 项说明与同步记录）、`sdk/README.md`、`sdk/xmnpu/README.md`、
  `sdk/xmnpu/CHANGELOG.md`、本同步记录与三篇 notes。
- 同步后 sdk/xmnpu 元数据（以实测为准）：
  - `tools/`：247 个 .py；`notes/`：250 篇 .md（notes/ 共 253 文件）；
  - `sdk/xmnpu` 总文件：1,374（旧 1,373 + 本文；3 篇 notes 为更新）；
  - 总字节：296,338,253 B。
- 旧条目保留为历史，不回改；本轮为最新快照。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
# 干净树（不含 artifacts/prepared）自包含 9 项
$PY tools/test_xmnpu_robustness.py --no-write
$PY tools/test_xmnpu_conv_guard.py
$PY tools/test_xmnpu_e2e_registry.py
$PY tools/test_xmnpu_ir.py
$PY tools/test_xmnpu_onnx_conv.py
$PY tools/test_xmnpu_onnx_gather.py
$PY tools/test_xmnpu_onnx_gather_k64.py
$PY tools/test_xmnpu_onnx_slice.py
$PY tools/test_xmnpu_onnx_groupconv.py
```

## 6. 未决/后续

- 未做 GitHub Actions 远端运行、self-hosted runner/device-smoke 触发验证；CI workflow 无法在本地
  完整模拟 GitHub runner 环境。
- `test_xmnpu_lowering.py`、`test_xmnpu_compile.py`、`test_xmnpu_model_lib.py` 与
  `test_xmnpu_e2e.py` 等仍依赖未入库资产/私有二进制，保持条件跳过与本地/自建 runner 限定。
- 既有设备冻结边界不变；本次无任何真机结论。
