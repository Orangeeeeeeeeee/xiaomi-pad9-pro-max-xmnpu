# xmnpu SDK 同步记录 — P4 CI 注册表门禁与文档校准（2026-12-24）

- 时间/性质：2026-12-24 03:25（+08:00），纯离线同步，未触 adb/设备，未改编译器/runner/ELF/guard。
- 触发：补齐 P4 CI 中 23 模型 e2e 注册表的自包含覆盖，并校准 P4 非 CNN 文档（真机 5/5 与
  e2e 23 模型口径）。详见 `notes/xmnpu-toolchain-status.md` §54、`notes/xmnpu-p4-noncnn.md` §8。
- 复制到 SDK（root/SDK 逐文件 SHA-256 一致）：
  - `tools/test_xmnpu_e2e_registry.py`（新增，6,119 B，sha256
    `f0642a5a73138e03b4831ba138750627fe8ff5aedbd69a103476f346a61ffc99`）：
    不依赖 prepared/ONNX/golden/ELF 资产的 3 项契约测试（manifest 23 顺序与注册表一致、M1 5/extended 18
    划分、P4 5 个 `suite=extended`/tolerance/`strict_ulp_passed=false` 声明、
    `--list-models` 23 条 JSON），实测 **3/3 PASS**；
  - `notes/xmnpu-p4-noncnn.md`（35,701 B，sha256
    `f9da2ef5809568325e0baa198c9b63f3b889650574730208d3ab0fea1e2dbd4f`）：§8 更新
    三个自包含回归与条件化完整 e2e 步骤；
  - `notes/xmnpu-toolchain-status.md`（111,243 B，sha256
    `4b0b62ff0f70d531bac1d3265c7cba0dd84c4b41859a5bf22e4de524e6d9e854`）：新增 §54。
  - 本记录 `notes/xmnpu-p4-sdk-sync-20261224-ci.md` 随后加入。
- 仅根仓库、不同步 SDK：
  - `.github/workflows/xmnpu-local-ci.yml`：host-local 自包含回归新增
    `python tools/test_xmnpu_e2e_registry.py`；新增条件步骤，仅当未入库基线资产
    `models/prepared/mnist.onnx` 与 `models/golden/mnist.npz` 存在时运行完整
    `tools/test_xmnpu_e2e_model.py`，干净 clone 以 `::notice` 跳过。已通过 PyYAML
    `safe_load` 与全部 11 个 run 块 `bash -n`；未在 GitHub 远端触发。
  - `models/README.md` §9：更新为 2026-12-24 主机+真机 5/5 口径（补真机列、独立门禁、
    max_ulp 119/16 仅诊断、e2e 注册表已 23）。
- SDK 文档：`sdk/xmnpu/README.md` 顶部新增本节，`sdk/xmnpu/CHANGELOG.md` 追加本节，
  `sdk/README.md` 追加本轮说明（这些是 SDK 说明文档，不参与源文件 parity 比对）。
- 终版统计：209 tools、196 篇 notes md（notes/ 199 文件）、全 SDK 1,286 文件 /
  约 294.4 MB（`find` 统计，已清理 `__pycache__`）。
- 验证（离线）：root `test_xmnpu_e2e_registry.py` 3/3 PASS；此前完整
  `test_xmnpu_e2e_model.py` 29/29、noncnn 52/0、noncnn_device 13/13、QA 26/26 保持
  （本轮仅新增自包含测试、CI YAML 与文档，未改模型代码/guard/runner）。
- 边界：5 个非 CNN 仍为 `suite=extended` host 注册表，未并入 v1 的 15/18 device 矩阵；
  `models/models.json` 顶层 `e2e_summary` 仍历史 18 快照（未授权改 `models/`）；
  SDK 无 `models/`，模型相关测试需求回根工作区。
