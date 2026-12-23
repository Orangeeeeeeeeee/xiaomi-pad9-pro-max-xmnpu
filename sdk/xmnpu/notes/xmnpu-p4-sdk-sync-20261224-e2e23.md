# xmnpu SDK 同步记录 — P4 23 模型 e2e 注册表统一（2026-12-24）

- 时间/性质：2026-12-24 03:15–03:20（+08:00），纯离线同步，未触 adb/设备、未改编译/守卫/ELF/runner。
- 触发：`models/models.json` 已 23 模型，但 `tools/xmnpu_e2e_model.py` registry 仍 18（G5）；
  本轮将其统一为 23（原 18 + 5 个非 CNN），详见 `notes/xmnpu-toolchain-status.md` §53 与
  `notes/xmnpu-p4-noncnn.md` §10 第 4 条/G5。
- 改动内容：
  - `tools/xmnpu_e2e_model.py`（177,688 B，sha256
    `b7f7fdc1e55ade3bdb4c5b0033847118bb7ed3f80704f7b7c387a89ba1ab08bd`）：
    `ALL_MODELS`/`MODEL_SPECS` 23、`EXTENDED_MODELS=18`、`TARGET_MODELS=5` 不变；
    新增 `mlp_tabular`/`attn_pool`/`wide_deep_rec`/`seq_tagging_mlp`/`embedding_lookup`
    的 `_MODEL_ROWS`（IO 名/shape/dtype/layout 按真实 manifest/golden）、tolerance 声明
    （f16 atol=rtol=0.02、`strict_ulp` 仅诊断）、`suite=extended` 的 host
    compile/interpret/dry-run registry；更新 18 硬编码与 CLI/help/文案。
  - `tools/test_xmnpu_e2e_model.py`（87,628 B，sha256
    `5b6c24f251ee243bbe8c3093d424e692ed2fbede0362df1badeb79287445c004`）：
    27→29 tests，新增 23 模型、tolerance、选择器与 device 门禁边界覆盖。
  - `notes/xmnpu-p4-noncnn.md`（35,021 B，sha256
    `96e390f2de2e410dbe7ff73d8a72f2cf9205412f5bfb0de5a4e147e8a7daef99`）：
    G5 标记已修复、§10 第 4 条/§11 边界更新，并记录矩阵重生成口径。
  - `notes/xmnpu-toolchain-status.md`（109,901 B，sha256
    `b3bd00995f3724e92d305301dccf0dc110fe8e7c563b2bdc018535df785f8a26`）：
    §52 保留历史并加指针，新增 §53。
- 复制到 SDK（root/SDK 逐文件 sha256 一致）：上述 4 个文件 + 本记录
  `notes/xmnpu-p4-sdk-sync-20261224-e2e23.md`。runner 两份源码未改（仍
  `775683e3…`/150,990 B），不涉及。
- 仅根仓库、不随 SDK 同步：
  - `models/reports/p4_noncnn_matrix.json`（17,606 B，sha256
    `5d5ef7954a9f6f5e302dc2d448eb7c0ad75ca05e272cb363d4245de86448a91d`）：
    重跑 `test_xmnpu_noncnn.py` 后 5 个模型的 tolerance 字段按 registry 更新
    （`declared=false→true` 等 40 行，无其它内容）；`models/` 本来不在 SDK 范围。
  - 根 `README.md` 的 18→23/边界与 SDK 同步统计更新；`models/models.json` 顶层
    `e2e_summary` 仍历史 18 快照（未授权改 models，见 §10 item 10）。
  - 其他文档：`sdk/README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`
    已补记本轮同步，不参与根/SDK 源文件 parity 比对。
- 验证（lead 独立运行，均离线）：
  - root：`tools/test_xmnpu_e2e_model.py` **29/29 PASS**；`tools/test_xmnpu_noncnn.py`
    **52 passed / 0 failed**；`tools/test_xmnpu_noncnn_device.py` **13/13 PASS**；
    `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（34.8 s）。
  - `--list-models` root 与 SDK 均为 23 条（JSON 可解析；M1 5 / extended 18，
    最后 1 项 `embedding_lookup`）；`--models all --dry-run` 23 条报告，22 条
    `dry_run=true`，`tinyyolov3` 既有 `E_COMPILE_ERROR`（v1 非目标）。
  - SDK：`test_xmnpu_e2e_model.py` 9/29 passed、20 failed，失败全部是 SDK 缺
    `models/prepared|golden|models.json` 以及 ELF 资产（`E_CASE_FILES_MISSING`/
    `E_ELF_MISSING`，SDK 不同步 models/artifacts），非本轮代码回归；root 同测试 29/29。
  - 同步后（含本 note）：tools 208、notes 195 篇 md / 198 个文件；全 SDK 1,284 文件 /
    约 294.4 MB（`find` 统计，已清理 `__pycache__`）。runner/ELF/二进制/artifacts 未改。
- 边界：非 CNN 5 模型只进 host registry（suite=extended），**未并入 v1 的 15/18
  device 验收矩阵**；真机仍走 `tools/xmnpu_noncnn_device.py` 独立单窗门禁。SDK 无
  `models/` 与 artifacts，模型相关回归需回根工作区；本轮未新增真机证据、未改设备。
