# xmnpu P3/SDK 同步记录（2026-12-29 R120）

- 工作树：`.worktrees/ice_batch_r120`（分支 `ice/batch-r120`，基线 `b280dff` = R119 本地集成）
- 性质：主机/离线 cherry-pick + 文档/SDK/计数同步 + 回归验证；**本轮集成未触设备/adb/su/NPU/重启；不 push**（最终 ff main 由 lead 流程确认）。

## 1. Cherry-pick（按序，无冲突）

| 源提交 | 主题 | 本分支提交（cherry-pick 后） | 冲突 |
|---|---|---|---|
| `5965ffb` | AB2b-W4a（dispatch=8、K=1、B box8）主机实现 5 文件 +3047/-3 与 `notes/xmnpu-p2-ab2b-w4a.md` | `685ee00` | 无 |
| `8cfcbb0` | Q53 单窗前独立安全审计 `notes/xmnpu-p2-ab2b-w4a-safety-audit.md`（基线 `5965ffb`） | `39bba13` | 无 |
| `e8d6391` | `notes/xmnpu-p2-ab2b-w4a.md` §10 设备结果（`20261229_031000` 单窗 PASS） | `150127e` | 无 |
| `fe37512` | Q54 设备结果与证据独立复核 `notes/xmnpu-p2-ab2b-w4a-result-audit.md`（基线 `e8d6391`） | `2f1aeec` | 无 |

## 2. AB2b-W4a 设备结果（既有单窗记录；本轮集成未复跑/未触设备）

- 单窗：`20261229_031000`，exit 0，attempts=1（无重试/无变体切换），`classification=h1_exact`，H1 全 8 行 16384B 逐字节 == expected。
- `out_full_sha256=66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2`；cleanup ok、无 FROZEN；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后一致。
- runner SHA 门在 `.devlock` 锁内 fail-closed（缺失 exit 94/不符 exit 95），runner sha `6cccfb7a…`/179896B 锁内 `sha256sum` 比对（`remote_runner_sha_ok=true`/`recorded_only=false`；缺失 exit 94/不符 exit 95；单一 pin，升级须同步更新）。
- 证据（gitignored，主仓）：`artifacts/xmnpu/qa/ab2b_w4a_evidence_20261229_031000/`（8 文件）；产物 `artifacts/xmnpu/p2gemm_static/ab2b_w4a/`（6 文件：ELF `1b34824c…` 2656B、plan `c1a98975…` 961B、input `379fd698…` 32768B、expected `66878cb4…` 16384B、meta `3d7a8973…` 19287B、SHA256SUMS `f462add7…` 477B）。

## 3. Q53 安全审计

- 结论：有条件批准单窗、无 P0 阻断。
- P1 残余：d=7 14336B OOB 读（timeout 30s + flock + FROZEN 哨兵 + 无重试 + boot_id 钉扎下可接受）；`device_health` 无型号/版本检查。
- P2 三项非阻断待修：① runner 脚本 exit 91/92/93（锁打开/flock/cd 失败）未回显 `RUNNER_RC` → `runner_rc=None` → 分类标 `oob_hang`、`failed_at=remote_runner_sha`（fail-closed 但标签误导）；② `classify_output` 的 `short_ok` 死参数、`VALID_OUTPUT_BYTES` 未用；③ W4a 单测仅 mock 健康路径，健康/boot_id/transition/SHA 负例未落 `test_xmnpu_p2_tma_probe_w4a.py`（审计独立探针 41/41 已证 fail-closed）。

## 3.1 Q54 独立复核（设备结果与证据）

- 结论：无 P0/P1；证据足以支持 W4a PASS + H1 全 8 行 + d=7 不 fault。
- 证据 8 文件 SHA 与 `sha256sums.txt`（sha `ac1f0a5b…`）+ 静态产物 6 文件 SHA/大小全部核对一致；`out.bin`(16384B) 与 expected 逐字节一致，独立主机参考（MUL→ADD、两次 f32 舍入、无 FMA）逐位复算相符；`input.bin` 解析与合同一致。
- 重跑 W4a 单测 34/34、guard 214/214；`runner.txt` `LOCK_ACQUIRED=1`/`RUNNER_SHA_VERIFIED=1`/`RUNNER_RC=0`、`remote_runner_sha_verified=true`/`recorded_only=false`；boot_id/cleanup/FROZEN 核对通过。
- 低-1（已处理）：W4a 笔记 §10 原记 runner 原始生成路径（ds 工作树），已补注主仓归档 `artifacts/xmnpu/qa/ab2b_w4a_evidence_20261229_031000/`（两处 8 文件逐字节一致）。低-2：静态产物 `meta.json` `device_verified=false` 与 plan 头 "device NOT RUN" 为跑前生成态（非矛盾）。Q53 P2 三项沿用待修。
- 后续风险：f00/f10 钉扎本设备/驱动；C box>1/C_SETUP 未测；W4b K=8；性能/多窗重复性；health 型号/版本断言；单一 runner pin。

## 4. 文档/SDK/计数同步

- `README.md`：新增 R120 条目（cherry-pick、W4a PASS、Q53、回归、状态边界）。
- `sdk/xmnpu/README.md`：在 R119 历史之上最小 hunk 插入 R120 段（保留 R117–R119 全文，未整文件覆盖）。
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 R120 条目。
- `docs/xmnpu-v1.0-release-notes-draft.md` 与 `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md`：R119 段后新增 R120 事实段（不夸大 M2）。
- `notes/xmnpu-toolchain-status.md` 与 `sdk/xmnpu/notes/` 镜像：追加 §174（W4a PASS、Q53、测试、状态汇总、P2 生产化阻塞）。
- `notes/xmnpu-ab2b-probe-ledger.md` 与镜像：新增 §1.8 W4a、§2 W4a SHA 行、§5 边界补记、更新最后更新行。
- `notes/xmnpu-p2-ab2b-compiler-production-gaps.md` 与镜像：追加 §6 R120 补记（W4a 语义收敛有界、生产化阻塞未变）。
- `docs/final-report.md` 与 `sdk/xmnpu/docs/final-report.md`：R119 事实注后新增 R120 事实注。
- SDK 新增/同步：`sdk/xmnpu/notes/xmnpu-p2-ab2b-w4a.md`、`sdk/xmnpu/notes/xmnpu-p2-ab2b-w4a-safety-audit.md`、`sdk/xmnpu/notes/xmnpu-p2-ab2b-w4a-result-audit.md`、本记录；`sdk/xmnpu/tools/xmnpu_p2_tma_probe_w4a.py`、`sdk/xmnpu/tools/xmnpu_p2_tma_probe_w4a_run.py`、`sdk/xmnpu/tools/test_xmnpu_p2_tma_probe_w4a.py`、`sdk/xmnpu/tools/xmnpu_guard.py`；上述文档镜像。未塞入大二进制/证据/产物。
- 未改 `notes/xmnpu-v1-acceptance.md` 的 PASS/PARTIAL 判定、阈值/waiver/Path C 口径；未改 `AGENTS.md`；未改设备/系统。
- 计数（commit 前实测，`tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --json`）：`tools_top_level_py=350`、`notes_md=479`、`notes_top_level_files=482`；`sdk_xmnpu.tracked count=976 file_bytes=24053942`、`sdk_xmnpu.disk count=976 file_bytes=24053942`、`du_bytes=24103118`

## 5. 回归验证（主机/离线；worktree 缺 gitignored 夹具，临时只读 symlink 主仓资产，跑后已清理）

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w4a.py` | **34/34 PASS** |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w2.py` | **18/18 PASS** |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w3.py` | **30/30 PASS** |
| `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` | **214/214 PASS** |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab2.py` | **269/269 PASS** |
| `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` | **26/26 PASS，FAILS: []**（49.1s） |
| `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4a.py --check` | **PASS**（strict waived=11；内部 `--no-waiver` FAIL 11） |
| `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4a_run.py --check` | **PASS**（strict waived=11） |
| 旧合同 guard strict（AB2a/B8/M8N/W2/W3） | **PASS**；waived 未回归（AB2a 11、B8 18、M8N 18、W2 11、W3 11） |
| `git diff --check` | **通过** |

## 6. 限制 / 未做 / 需 lead 裁决

- 未触设备/adb/su/NPU；未重启设备；不 push；不改变验收 PASS/PARTIAL 判定/门禁/阈值/waiver。
- W4a 仅证明单节点 dispatch=8/K=1/B box8 的 H1 全 8 行结构正确（行偏移单位步长 d=0..7），**W4a PASS ≠ 生产可用 ≠ Gate M2**；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W3 PASS（受控探针）/W2 FAIL（负语义）/C8 仍阻塞；f00/f10 真语义、C box>1、K=8（W4b）未解；P2 生产化阻塞未变（见 production-gaps §6）。
- 需 lead 裁决：Q53 P2 三项是否在 W4b 前一并修（建议修）；P1 残余是否接受为单窗风险；W4b（K=8）/生产路径是否另行批准。
