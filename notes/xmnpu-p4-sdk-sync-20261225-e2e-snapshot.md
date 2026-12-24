# Round 41 P4 e2e 元数据快照校准补同步

> 2026-12-25 06:57（Asia/Shanghai）· lead · 仅 e2e 元数据/测试/文档同步；未触设备/ADB、未新跑模型、无新 ELF/plan。

## 1. 范围与结论

Round 41 校准 `models/models.json` 顶层 `e2e_summary` 与 23 模型逐模型 `e2e`（旧 18 模型/旧 int8 e2e
保留为历史），并新增自包含元数据防漂移测试；本轮同步 **1 个测试文件 + 4 篇 notes**（含本记录）。
`models/models.json`、`README.md`、`.github/workflows/` 不进入 `sdk/xmnpu/`，只在根仓库保留；
未改编译器/lowering/passes/内核/guard/preflight。

## 2. 同步文件（相对仓库根）

| 根文件 | 字节 | SHA-256 |
|---|---:|---|
| `tools/test_xmnpu_e2e_registry.py` | 10578 | `3d08b556349ab5e17d5e051d0ce142695ba15c2eef15492758dddcaec9880375` |
| `notes/xmnpu-p4-e2e-snapshot.md` | 7326 | `08bc243654dc78c6c22cef0d2b475c409af4a32811fa267f88f40957e3110a04` |
| `notes/xmnpu-toolchain-status.md` | 224690 | `3eff1a8ab60fcbf99894295adb39c3acfad0691bc255800f123e2a6fffc52205` |
| `notes/xmnpu-v1-acceptance.md` | 96035 | `6debb13a2771604df5c4d049321a53d8e75ffde2a8ab94f6c023fb7c5e3f8cfa` |
| `notes/xmnpu-p4-sdk-sync-20261225-e2e-snapshot.md` | 本文件 | 同步后核对 |

目标位置为 `sdk/xmnpu/tools/` 与 `sdk/xmnpu/notes/` 下同相对路径。

仅根仓库（不进入 SDK）变更：
- `models/models.json`：308518 B，SHA-256 `ee363891d5c6cbba0383f149958829639b754b77017629bb70b1223f0412192c`
- `README.md`：44593 B，SHA-256 `b717058e8c0512e5d891738eabe2edbf72bba2a59e5a5312904eb38dc437858f`
- `.github/workflows/xmnpu-local-ci.yml`：本轮未改。

## 3. 文档与计数

- 更新 `sdk/xmnpu/README.md` 标题与 Round 41 最新小节、`sdk/xmnpu/CHANGELOG.md` 顶部 Round 41 条目、
  `sdk/README.md` 顶部 Round 41 段落；根 `README.md` line 25 增加 Round 41 状态、line 40 增加本次 SDK 同步计数。
- 同步后统计：**247 tools / 284 notes.md**（notes/ 287 文件），sdk/xmnpu **1,408 文件 / 296815203 B**
  （文件字节求和，与历史口径一致；占位符 `000000000` 等长替换）。
- root 与 SDK 的共享文件 SHA-256 一致；本轮不改 runner 源码。

## 4. 验证

- 自包含：`tools/test_xmnpu_e2e_registry.py` 4/4 PASS；`--list-models` 23 条；
  free-beam 独立复核 PASS（`/tmp/free_eval/beam_r41/review.md`，审计 `/tmp/free_eval/beam_r41/audit.py` 0 errors）。
- 主机回归：`/tmp/round41_regress.log` EXIT=0：IR 35/35、lowering 248/248、passes 29/29、compile 32/32、
  guard 209/209、preflight 65/65、robustness 40/40、QA 26/26。
- 未触设备/ADB；无新 ELF/plan；未使用 iceman（按用户口径）。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_e2e_registry.py
tools/mlvenv/bin/python -m json.tool models/models.json >/dev/null
# 同步校验：对 §2 文件逐个 sha256sum 比较根仓库与 sdk/xmnpu 同名文件
```
