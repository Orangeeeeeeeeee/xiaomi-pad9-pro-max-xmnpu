# xmnpu P3/SDK 同步记录（2026-12-29 R121）

- 工作树：`.worktrees/ice_batch_r121`（分支 `ice/batch-r121`，基线 `c45838b` = R120 本地集成）
- 性质：主机/离线 cherry-pick + 文档/SDK/计数同步 + 回归验证；**本轮集成未触设备/adb/su/NPU/重启；不 push**（最终 ff main 由 lead 流程确认）。

## 1. Cherry-pick（按序，无冲突）

| 源提交 | 主题 | 本分支提交（cherry-pick 后） | 冲突 |
|---|---|---|---|
| `ffb068f` | Q53 P2 三项修复：W4a runner/test 3 文件 + W4a 测试 34→46 + 新增 `notes/xmnpu-p2-ab2b-w4a-p2fix.md`（基线 `c45838b`） | `444b187` | 无 |
| `117de46` | W4b 离线设计笔记 `notes/xmnpu-p2-ab2b-w4b-design.md`（55 行） | `f94d561` | 无 |
| `4be3a1f` | Q55 字段假设笔记 `notes/xmnpu-p2-tma-field-hypotheses.md`（64 行） | `e85869f` | 无 |

## 2. W4a Q53-P2 三项修复（不改冻结合同/SHA/waiver）

- ① runner exit 91/92/93 前置失败回显 `RUNNER_RC` 并区分标签：91→`failed_at=lock`、93→`precheck`、无 `RUNNER_RC` 且无 `LOCK_ACQUIRED`→lock；94/95 仍 `failed_at=remote_runner_sha`；124 超时仍 `failed_at=runner`/`classification=oob_hang`。
- ② 删 `VALID_OUTPUT_BYTES`、`classify_output(got, expected)` 去掉 `short_ok` 死参数（生成器 `W4A_VALID_OUTPUT_BYTES=16384` 保留）。
- ③ W4a 单测 34→46（+12：健康/boot_id/transition/SHA/锁负例标签与 `RUNNER_RC` 回显）。
- 冻结 6 SHA 未变：ELF `1b34824c…`、plan `c1a98975…`、input `379fd698…`、expected `66878cb4…`、meta `3d7a8973…`、SHA256SUMS `f462add7…`。

## 3. W4b 设计结论与 Q55 字段结论（离线，未上机）

- **W4b（单节点 dispatch=8+K=8）设计结论**：**不建议 W4b-full**——H1 下 block d 消费 B 行 d..d+7，d≥1 即越 8 行 B tensor（d=7 读 14336B 超），无安全 oracle；M8N（8 节点×dispatch=1×K=8，16384/16384 bit-exact）可作为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111），后续可泛化为 K-loop+C box1；**W4b-lite**（dispatch=2+K=2，B 行 d..d+1，d=1 行 1..2 在界内）仅可选机制探针，需新 K=2 ELF/合同与 lead 单独批准，不阻塞生产。笔记：`notes/xmnpu-p2-ab2b-w4b-design.md`。
- **Q55 字段结论**：B box8 f00=0x10 已被设备验证（与 box1 相同）；f00/f10 低字段不是 box 行数编码（行数由 plan P3[1] 承载）；f00/f10 语义未解码；C box>1/C_SETUP 零样本（2-desc C_SETUP 不可照搬）；dispatch 行偏移=box 起点行=blockIdx 单位步长（c29 先验+W3+W4a 支持，泛化未证）；H0 已否证，H1/H3 待证；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）。笔记：`notes/xmnpu-p2-tma-field-hypotheses.md`。

## 4. 文档/SDK/计数同步

- `README.md`：新增 R121 条目（cherry-pick、Q53-P2 修复、W4b 设计、Q55 字段、回归、计数、边界）。
- `sdk/xmnpu/README.md`：在 1561 行历史版之上最小 hunk 插入 R121 段（保留 R117–R121 及以前全文，未整文件覆盖、未丢历史；插入后 1571 行）。
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 R121 条目。
- `docs/final-report.md` 与 `sdk/xmnpu/docs/final-report.md`：R120 事实注后新增 R121 事实注。
- `docs/xmnpu-v1.0-release-notes-draft.md` 与 `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md`：R120 段后新增 R121 事实更新段（不改判定）。
- `notes/xmnpu-toolchain-status.md` 与 `sdk/xmnpu/notes/` 镜像：追加 §175（Q53-P2、W4b、Q55、测试、文档/计数、限制）。
- `notes/xmnpu-ab2b-probe-ledger.md` 与镜像：追加 §7 R121 补记（W4b 决策、Q55 字段结论、Q53-P2 修复、边界）并更新最后更新行。
- `notes/xmnpu-p2-ab2b-compiler-production-gaps.md` 与镜像：追加 §7 R121 补记（W4b 决策/Q55 字段结论对生产化缺口的影响）并更新最后更新行。
- `notes/xmnpu-p2-ab2b-w4a-p2fix.md`、`notes/xmnpu-p2-ab2b-w4b-design.md`、`notes/xmnpu-p2-tma-field-hypotheses.md` 与镜像：新增。
- `sdk/xmnpu/tools/xmnpu_p2_tma_probe_w4a_run.py`、`sdk/xmnpu/tools/test_xmnpu_p2_tma_probe_w4a.py`：与根同步（`xmnpu_p2_tma_probe_w4a.py` 本批无变更）。
- 未改 `notes/xmnpu-v1-acceptance.md` 的 PASS/PARTIAL 判定、阈值/waiver/Path C 口径；未改 `AGENTS.md`；未改设备/系统；未修冻结产物。
- 计数（commit 前实测，`tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --json`）：`tools_top_level_py=350`、`notes_md=483`、`notes_top_level_files=486`；`sdk_xmnpu.tracked count=980 file_bytes=24108121`、`sdk_xmnpu.disk count=980 file_bytes=24108121`、`du_bytes=24157535`。

## 5. 回归验证（主机/离线；worktree 缺 gitignored 夹具，临时只读 symlink 主仓资产，跑后已清理）

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w4a.py` | **46/46 PASS** |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w2.py` | **18/18 PASS** |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w3.py` | **30/30 PASS** |
| `tools/mlvenv/bin/python tools/test_xmnpu_guard.py` | **214/214 PASS** |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab2.py` | **269/269 PASS** |
| `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab2_m8n.py` | **16/16 PASS** |
| `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` | **26/26 PASS，FAILS: []** |
| `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4a.py --check` | **PASS**（strict waived=11；内部 `--no-waiver` FAIL 11） |
| `tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_w4a_run.py --check` | **PASS**（strict waived=11） |
| 旧合同 guard strict（AB2a/B8/M8N/W2/W3/W4a） | **PASS**；waived 未回归（AB2a 11、B8 18、M8N 18、W2 11、W3 11、W4a 11） |
| `git diff --check` | **通过** |

## 6. 限制 / 未做 / 需 lead 裁决

- 未触设备/adb/su/NPU；未重启设备；不 push；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver。
- **W4a PASS ≠ 生产可用 ≠ Gate M2**；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W4b-full 不建议；W4b-lite 需 lead 单独批准；W3 PASS（受控探针）/W2 FAIL（负语义）/C8 仍阻塞；f00/f10 真语义、C box>1、K=8、C 多行、AINR 几何未解；2-desc C_SETUP 不可照搬；QA 26/26 仅为本地。
- Q53 P1 残余未变：d=7 14336B OOB 读可接受（timeout+flock+FROZEN+无重试+boot_id 钉扎）、`device_health` 无型号/版本检查。
- 需 lead 裁决：W4b-lite（新 K=2 ELF/合同）是否单独立项；P1 残余是否继续接受；验收 3/4 仍 PARTIAL，M2 未达成。
