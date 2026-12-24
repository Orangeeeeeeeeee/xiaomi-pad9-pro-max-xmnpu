# Round 42 P4 e2e 证据 JSON 入库补同步

> 2026-12-25 07:10（Asia/Shanghai）· lead · 仅证据拷贝/元数据/测试/文档同步；未触设备/ADB、未新跑模型、无新 ELF/plan。

## 1. 范围与结论

Round 42 将 int8 与非 CNN 的 13 个小 JSON 证据副本纳入跟踪目录 `models/reports/e2e_evidence_20261223/`，
并让 `models/models.json` 的 e2e report/evidence/device_result 指向 tracked 副本（记录 sources 与 SHA-256）。
本轮 SDK 同步 **1 个测试文件 + 4 篇 notes**（含本记录）；`models/models.json`、`models/reports/`、
`README.md`、`.github/workflows/` 只在根仓库，不进入 `sdk/xmnpu/`；未改编译器/lowering/passes/内核/guard/preflight。

## 2. 同步文件（相对仓库根）

| 根文件 | 字节 | SHA-256 |
|---|---:|---|
| `tools/test_xmnpu_e2e_registry.py` | 14378 | `198549cd499a34e31fbca2e1c412e92edce16555906cb6a5231595aa7bc22fe6` |
| `notes/xmnpu-p4-e2e-evidence.md` | 7859 | `d829f20b39c0438d531d594bf34b12976a27062b9cd488f9db3a75cb0768ac59` |
| `notes/xmnpu-toolchain-status.md` | 227674 | `aacb9a48f52a015756c69dda2160117887cf5ac35b1fe56cc55488d50f7c7201` |
| `notes/xmnpu-v1-acceptance.md` | 96540 | `e79e3e1ba863d2e807b437494318dedcaad53e0e38c5108c2ed6781164059905` |
| `notes/xmnpu-p4-sdk-sync-20261225-e2e-evidence.md` | 本文件 | 同步后核对 |

目标位置为 `sdk/xmnpu/tools/` 与 `sdk/xmnpu/notes/` 下同相对路径。

仅根仓库（不进入 SDK）变更：
- `models/models.json`：313204 B，SHA-256 `decde85c3c8c7e7563f332ffaa678387137113c9855a656ba2011303065a0953`
- 新增 `models/reports/e2e_evidence_20261223/`：13 个 JSON / 258919 B（逐字节副本；SHA-256 见主笔记 §2）
- `README.md`：Round 42 状态/同步计数（含本文件字节数 9 位数字；仓库外 SDK 不复制）
- `.github/workflows/xmnpu-local-ci.yml`：本轮未改。

## 3. 文档与计数

- 新增 `notes/xmnpu-p4-e2e-evidence.md`；更新 `notes/xmnpu-toolchain-status.md` §96、
  `notes/xmnpu-v1-acceptance.md`（registry 5/5、tracked 13 JSON、§20–§96）与根 README。
- 更新 `sdk/xmnpu/README.md` 标题与 Round 42 最新小节、`sdk/xmnpu/CHANGELOG.md` 顶部 Round 42 条目、
  `sdk/README.md` 顶部 Round 42 段落；根 `README.md` line 25/34/40 增加 Round 42 状态与同步计数。
- 同步后统计：**247 tools / 286 notes.md**（notes/ 289 文件），sdk/xmnpu **1,410 文件 / 296837076 B**
  （文件字节求和，与历史口径一致；占位符 `296837076` 等长替换）。
- root 与 SDK 的共享文件 SHA-256 一致；本轮不改 runner 源码、不改模型/证据内容。

## 4. 验证

- 自包含：`tools/test_xmnpu_e2e_registry.py` **5/5 PASS**；`--list-models` 23 条。
- 主机回归：`/tmp/round42_regress.log` EXIT=0：IR 35/35、lowering 248/248、passes 29/29、compile 32/32、
  guard 209/209、preflight 65/65、robustness 40/40、QA 26/26；未跑设备测试。
- free-beam 独立复核 PASS（`p4-e2e-evidence-review`，`/tmp/free_eval/beam_r42/review.md`）：13 个副本与
  artifacts 源 SHA-256 一致；`git archive` + overlay 干净镜像 registry **5/5**；models.json 审计 0 errors。
  复核指出的 13 个文件未跟踪阻塞项已由本地提交纳入（提交后以 `git ls-files models/reports/e2e_evidence_20261223 | wc -l` = 13 核对）。
- 未触设备/ADB；无新 ELF/plan；未使用 iceman（按用户口径）。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_e2e_registry.py
tools/mlvenv/bin/python -m json.tool models/models.json >/dev/null
git ls-files models/reports/e2e_evidence_20261223 | wc -l   # 13
# 同步校验：对 §2 文件逐个 sha256sum 比较根仓库与 sdk/xmnpu 同名文件
```
