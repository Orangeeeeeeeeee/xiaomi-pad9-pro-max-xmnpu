# xmnpu P4 SDK 同步记录（2026-12-24 · P4 非 CNN 真机 5/5）

## 1. 范围与约束

- 触发：lead 在 kc-p4 完成 P4 非 CNN 离线准备与门禁脚本后，于 2026-12-24 02:44–02:45
  完成 5 个模型真机单窗 5/5 PASS；随后由 lead 同步新增的门禁工具/测试、更新后的笔记与
  本报告。对应 Timeline `tree-ba9e703554ccc433` 与 Team task `task-2`（kc-p4 仅离线写脚本
  与 artifacts，未触 adb/设备）。
- 仅做镜像同步与文档更新：根工具/测试的写入由 kc-p4 完成，真机执行与文档/README 更新由
  lead 完成；本轮未改共享编译器/guard 代码、未新增 guard pin、未触设备以外的系统分区。
- 自动同步范围沿用仓库约定：顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、
  `notes/*.md`，以及 runner 源码（本轮 runner 无改动）。
- 边界：`artifacts/`（5 个模型的 plan/evidence/device_result/outputs）与 `models/` 不随
  SDK 同步；`sdk/xmnpu/tools/` 中不在自动同步范围内的 4 个旧工具（`aarch64.py`、
  `fastxref.py`、`kernel_abi.py`、`verify_kernels.py`）保持原位；未复制任何二进制、模型或
  缓存。

## 2. 同步时间与清单

同步时刻：**2026-12-24 02:51:42 +08:00**（UTC 2026-12-23 18:51:42）。

| 项目 | 同步前（tree_stat 排除 `__pycache__`） | 同步后（不含本报告） |
|---|---:|---:|
| SDK files | 1,280 | 1,282 |
| SDK bytes | 294,237,278 | 294,323,154 |
| tools（同步范围） | 206 | 208（new 2） |
| notes（`*.md`） | 193 | 193（changed 2） |
| runner 源码 | 相同 | 无变化（`775683e3…`） |

copied 4（root 与 SDK 逐文件 SHA-256 一致）：

| 类别 | 路径 | bytes | sha256 |
|---|---|---:|---|
| tools (new) | `sdk/xmnpu/tools/xmnpu_noncnn_device.py` | 60,075 | `bf22054e45335faf7131e019f29a593870b1afea3d2b94a0aee5d115c13992bb` |
| tools (new) | `sdk/xmnpu/tools/test_xmnpu_noncnn_device.py` | 16,521 | `54138d5923a9edf4a28e3e5e0467c62dbda2dbed0f9991924f0bda69049630cf` |
| notes (changed) | `sdk/xmnpu/notes/xmnpu-p4-noncnn.md` | 32,865 | `35abf967b0aa9bb8431b2730178bcc4bf5abe8980ef5eccc72679a5f1e94b6ef` |
| notes (changed) | `sdk/xmnpu/notes/xmnpu-toolchain-status.md` | 107,837 | `4ca07e4de82b8d25852d672953d9767f7a2f26e5a3c6b4cfb8f8a9f067ad83e8` |

随后新增本报告 `notes/xmnpu-p4-sdk-sync-20261224-noncnn.md` 并复制到
`sdk/xmnpu/notes/xmnpu-p4-sdk-sync-20261224-noncnn.md`（终版 notes 194 篇；报告副本不计入
copied 4）。`sdk/xmnpu/README.md`、`CHANGELOG.md`、`sdk/README.md` 与根 `README.md` 的文档
更新也不计入 copied。

## 3. P4 非 CNN 5/5 真机结果（同步口径）

- 工具：`tools/xmnpu_noncnn_device.py`（`--prepare` / `--dry-run` / `--run-device`，
  后者强制 `--window-approved`，单模型、单次超时 60s、持 `.devlock`、health before/after、
  cleanup、失败冻结不重试）。`tools/test_xmnpu_noncnn_device.py` 13/13 PASS（host mock）。
- 5 模型 guard（带既有 ELF policy waiver）正式审查 5/5 ok、errors=0、missing=0、
  warnings=0；no-waiver 仅剩既有 ELF policy waiver 码、plan errors=0；
  `required_new_elf_pins=[]`、`required_new_plan_pins=[]`（新 plan 由 lead 核对接受）。
- 真机（2026-12-24 02:44:48–02:45:53）：5 个模型均一次验证 PASS，`ok=true/ran=true/
  verify_ok=true/blocked=false`、`compare.fail_count=0`，runner exit 0，无 FROZEN。

| 模型 | plan sha256 前 16 / bytes / nodes / ELFs | 输出 (payloadB, sha256 前 16) | max_abs | max_ulp 诊断 | 门控 |
|---|---|---|---:|---:|---|
| `wide_deep_rec` | `18fd46ccb47243b1` / 3,941 / 5 / 3 | `logits` 32 B `b90ca5f7567d8701` | 7.4965e-04 | 119 | 16/16 PASS |
| `attn_pool` | `7424e04f839ee0fe` / 29,868 / 82 / 11 | `embedding` 32 B `3facaf1a99bd9d80` | 3.4100e-04 | 1 | 16/16 PASS |
| `mlp_tabular` | `635826fdb67b785f` / 31,315 / 84 / 12 | `probs` 20 B `b1b6b8d5415bd835` | 3.4802e-05 | 1 | 10/10 PASS |
| `seq_tagging_mlp` | `ac4a53669a56979e` / 3,183 / 5 / 3 | `logits` 64 B `b8f7983f015699c0` | 2.4940e-04 | 16 | 32/32 PASS |
| `embedding_lookup` | `3eb844ea77c3c45d` / 767 / 2 / 2 | `embeddings` 128 B `231f16cc8f2a4b6e` | 5.4389e-05 | 0 | 64/64 PASS |

- 5 次 health before/after：`boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、root OK、
  uptime 递增、devlock free、data available≈183 GB；cleanup 均 OK。launch 1.012–2.500 ms，
  单次 run step 0.094–0.143 s。
- 门禁探测更正：toybox `flock` 旧语法致 02:42:58/02:43:45 两次 health-blocked
  （`ran=false`，未 push/未启动 runner/无 FROZEN；不计入真机窗口）；改用
  `su -c "{ flock -n 0; } 0< /data/local/tmp/fsr4_npu/.devlock && echo free || echo busy"`
  后修复，13/13 测试与 5 个窗口正常。
- 口径：M1 f16 默认 `atol=rtol=0.02` 对比 ORT golden；`compare.dtype_ok=false` 仅表示 device
  f16 vs golden f32 schema，非数值失败。`wide_deep_rec`/`seq_tagging_mlp` max_ulp
  119/16 表明 strict ≤2 ULP 未通过（G4 未关闭）。5 个模型为仓库内合成模型、非公开真实
  模型，`xmnpu_e2e_model.py` 注册表仍 18。结果 JSON 与 `device/` 在
  `artifacts/xmnpu/p4_noncnn/<model>/`（不随 SDK）；说明见 `notes/xmnpu-p4-noncnn.md` §11
  与 `notes/xmnpu-toolchain-status.md` §52。

## 4. 校验记录

```bash
# 1) 根与 SDK 副本 SHA-256 对照（4 个自动同步文件 + 本报告副本）
sha256sum tools/xmnpu_noncnn_device.py sdk/xmnpu/tools/xmnpu_noncnn_device.py \
  tools/test_xmnpu_noncnn_device.py sdk/xmnpu/tools/test_xmnpu_noncnn_device.py \
  notes/xmnpu-p4-noncnn.md sdk/xmnpu/notes/xmnpu-p4-noncnn.md \
  notes/xmnpu-toolchain-status.md sdk/xmnpu/notes/xmnpu-toolchain-status.md
# 2) host mock 测试：root（SDK 副本无 models/，fixture 需回根工作区）
tools/mlvenv/bin/python tools/test_xmnpu_noncnn_device.py
tools/mlvenv/bin/python sdk/xmnpu/tools/test_xmnpu_noncnn_device.py
# 3) 无 adb 的 5 模型预检/全量非 CNN 主机回归（root；SDK 无 models/）
tools/mlvenv/bin/python tools/xmnpu_noncnn_device.py --dry-run
tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py
```

- root `test_xmnpu_noncnn_device.py` 13/13 PASS；SDK 副本因不同步 `models/`，其
  `setUpClass` 的 `--prepare` fixture 得到 `E_MODEL_LIB_MISSING`（0 tests、环境性失败，
  需回根工作区运行；不是 SDK 工具逻辑失败）。root `test_xmnpu_noncnn.py` 52/52 PASS；
  root `xmnpu_noncnn_device.py --dry-run` all_ready=true、adb_used=false；本地 QA 26/26
  PASS。
- `tree_stat` 排除 `__pycache__`；本报告与后续 `sdk/**` 文档不计入 copied 4。

## 5. 文档更新

- 根 `README.md`：P4 行/已达成/差距更新为 5 模型主机+**真机单窗 5/5 PASS**（M1 f16
  atol=rtol=0.02；合成模型、非 strict ULP、e2e 注册表 18、max_ulp 119/16 均披露）；
  `notes/` 193→194；SDK 同步段加入本轮 208 tools/194 notes 与
  `notes/xmnpu-p4-sdk-sync-20261224-noncnn.md`；快速自检加入 noncnn device mock 与 dry-run。
- `sdk/README.md`：2026-12-24 段补充 P4 非 CNN 真机 5/5 补同步、208/194 与新增报告；
  `xmnpu/` 行更新为 R1c + P4 nonCNN 快照、notes §1–§52、新同步记录。
- `sdk/xmnpu/README.md`：标题/顶部新增 2026-12-24 P4 非 CNN 5/5 增量节（文件/计数/结果/
  边界）；R1c cache-flush 节保留为同日较早同步。
- `sdk/xmnpu/CHANGELOG.md`：顶部新增本轮条目（copied 4、计数、SHA、真机结果、自检、
  限制）；R1c cache-flush 节保留为同日较早条目。
- 根 `notes/xmnpu-p4-noncnn.md` §11、`notes/xmnpu-toolchain-status.md` §52 已写入；其
  SDK 副本随本轮同步。

## 6. 仍有限制/未决

- 5/5 仅对应 5 个仓库内合成模型 f16 单帧与 M1 默认 atol/rtol 门控；无多帧、无性能基准、
  无公开真实模型结论。`wide_deep_rec`/`seq_tagging_mlp` 的 max_ulp 119/16，strict ≤2 ULP
  未通过；`embedding_lookup` 的 P0 旧前端 f32 Gather 限制仍在（G3）。
- `xmnpu_e2e_model.py` 统一注册表未纳入这 5 个模型（G5）；CI 仅 host local 骨架，GitHub
  上未实际运行（G5/CI 限制沿用）。
- 真机结果、plan/evidence/device outputs 与 runner 二进制仅在根 `artifacts/`，SDK 不包含；
  SDK 中无 `models/`，相关模型回归需在根工作区运行。
- 本报告文件本身在同步后写入（notes 194）；若后续再改根 README/notes，需要下一轮同步。
