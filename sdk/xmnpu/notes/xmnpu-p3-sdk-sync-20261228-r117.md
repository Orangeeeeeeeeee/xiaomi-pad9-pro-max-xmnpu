# xmnpu P3/SDK 同步记录（2026-12-28 R117）

- 工作树：`.worktrees/ice_batch_r117`（分支 `ice/batch-r117`，基线 `b107fd2` = R116 本地集成基线）
- 任务：`tree-73f5a29c8ac27b1c / int-batch-r117`（lead 指派，iceman 子代理 `ice-batch-r117`）
- 性质：主机/离线 cherry-pick + 文档/SDK/计数同步 + 回归验证；**未触设备/adb/su/NPU/重启；不 push；不 ff main**。

## 1. Cherry-pick（按序，保留原提交信息）

| 源提交 | 主题 | 本分支提交 | 冲突 |
|---|---|---|---|
| `416b47f` | Q36 VoiceAssist/osbot.taiyi 触发链笔记 | `16d9a09` | 无 |
| `81fc62c` | beam MiMo/Taiyi 运行时链路笔记 | `0d0a70b` | 无 |
| `3de9b61` | beam MiMo loader/下载/mimoVlm 深挖笔记 | `5f289b9` | 无 |
| `2c50d7a` | ds MiMo 设备状态只读核查笔记 | `a1a27be` | 无 |
| `dbbf272` | Q37 P2 TMA 生产化差距笔记 | `9ccfb17` | 无 |
| `d3511c3` | Q38 验收 3 性能 A/B 证据审计笔记（源提交消息误标 Q34，内容为 Q38；保留原样） | `c4aaac3` | 无 |
| `302b9fe` | Q39 超级小爱/MiMo 综合报告 | `0132423` | 无 |

7 个提交均为 `notes/` 下新增笔记（`notes/` 非 gitignore），在 `b107fd2` 上干净应用。

## 2. 文档/SDK/计数同步

- `docs/xmnpu-v1.0-release-notes-draft.md`：新增 R117 事实同步段（草案/未批准）；纳入 7 篇 MiMo/TMA/perf 研究笔记索引；明确 MiMo/Q35-Q39 为独立研究不纳入 xmnpu 编译器验收；明确 Q37 为审计缺口清单、TMA/AB2b-B8 不改变 M2 未达成；明确 Q38 审计结论维持验收 3 PARTIAL；修正 Q38 指出的陈旧表述（e2e 已于 Q25/main 3ad1cb4 支持 `--runner-*` 透传；`p4_queue` 仍不透传）。
- `tools/xmnpu_perf_ab.py`：LIMITATIONS 第 3 条表述同步为“p4_queue 仍不透传；e2e 已支持 `--runner-*` 透传；工具仍 host-only 不驱动执行”。后续实测 `tools/test_xmnpu_perf_ab.py` **17/17 PASS**（0.230s）。
- 根/SDK 笔记陈旧表述同步（保持事实、标注历史/已修正）：`notes/xmnpu-v1-perf-ab-results.md`、`notes/xmnpu-v1-perf-ab-host-prep.md`、`notes/xmnpu-v1-perf-ab-mnist.md`、`notes/xmnpu-v1-perf-ab-protocol.md`、`notes/xmnpu-perf-ab-tool.md` 及对应 `sdk/xmnpu/notes/` 镜像。
- SDK 镜像：`sdk/xmnpu/notes/` 补入 7 篇新笔记 + 本 R117 记录；同步 `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md`、`sdk/xmnpu/tools/xmnpu_perf_ab.py`、相关 perf-ab 笔记镜像。`sdk/xmnpu/README.md` / `sdk/xmnpu/CHANGELOG.md` 增补 R117 条目（不改验收判定/阈值/waiver/ULP 口径）。未删除 `sdk/xmnpu/tools/README.md` 与 `sdk/xmnpu/tools/CHANGELOG.md`（payload-dumper-go 无关文件，待决，沿用 R115 记录）。
- MiMo 笔记（Q35/Q36/beam runtime/beam loader/ds device/Q39）统一补充“独立研究记录，不纳入 xmnpu 编译器验收结论”性质行（不改原始分析内容）。
- 未改 `notes/xmnpu-v1-acceptance.md` 的 PASS/PARTIAL 判定、阈值/waiver/Path C 口径（仅可后续由 lead 决定是否加事实注记；本次未修改该文件）。
- 未改 `AGENTS.md`；未改 guard/模型注册表/阈值/代码语义（除 perf_ab 文案修正）。

## 3. 计数实测（`tools/xmnpu_doc_counts.py --json`）

计数命令：`/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --json`（worktree 自身无 `tools/mlvenv`，使用主仓 mlvenv；只读计数）。

| 时点 | tools 顶层 .py | notes .md | notes 顶层文件 | sdk tracked files/bytes | sdk disk files/bytes | sdk du bytes |
|---|---:|---:|---:|---:|---:|---:|
| commit 前（本次同步修改后、提交前） | 337 | 456 | 459 | 930 / 23,006,744 | 930 / 23,006,744 | 23,053,260 |

说明：本 worktree 无未跟踪 `artifacts/` 膨胀（disk/du 接近 tracked）；主工作区 `du` 可能因 ignored artifacts 更大（见 R116 发布说明口径），不作为本 worktree tracked 计数。

## 4. 回归验证（主机/离线）

worktree 缺少 gitignored `artifacts/` 夹具；使用主仓只读临时 symlink/副本补齐后执行，**跑后已清理**（worktree 中无残留 symlink/临时目录，`git status --short` 仅为本次真实改动）。

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_perf_ab.py` | **17/17 PASS**（0.230s） |
| `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` | **26/26 PASS, FAILS: []**（37.08s） |
| `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` | **214/214 PASS**（11.533s） |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab2.py` | **269/269 PASS**（2.111s） |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_ab2b.py` | **17/17 PASS**（1.467s） |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_a_run.py` | **12/12 PASS**（1.294s） |
| `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_ab2b.py --check` | **PASS**（`check: ok (B 0x8000 box8, K=8 rows, C[0,:] 2048B)`） |
| `git diff --check` | **通过**（无输出） |

## 5. 限制 / 未做

- 未触设备/adb/su/NPU；未重启设备；未 push；未 ff main；未改其他 worktree。
- 未修改 `notes/xmnpu-v1-acceptance.md` 判定/阈值/waiver/Path C；未宣称 M2/M3/验收 3 PASS/发布就绪。
- MiMo 分析为独立研究，不纳入 xmnpu 编译器验收。
- `androguard.log`（工作区未跟踪噪声）未提交。
