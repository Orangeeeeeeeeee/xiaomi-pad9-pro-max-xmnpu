# R116（AB2b-B8 单窗探针 + Q34 golden 审计 + Q35 MiMo 资产盘点）批次集成 + SDK/文档同步记录（host-only）

## 范围/约束
- 基线：`ice/batch-r116` = main `52bde77`（R115 后）。仅 worktree 本地 git 集成；**不触设备/adb/su/NPU/重启；不 push；不 ff main；不改 Timeline**。
- 不改 `AGENTS.md`；不改验收 PASS/PARTIAL 判定/门禁/阈值/AGENTS ULP 口径；不把验收 3/4 PARTIAL 改为 PASS；不宣称 M2/M3 达成。

## 集成来源（按序 cherry-pick，无冲突）
| 源提交 | 分支/来源 | worktree 提交 | 说明 |
|---|---|---|---|
| `e5df020` | `ds/p2-ab2b-b8` @36c2dc2 | `7631903` | AB2b-B8 单窗探针：`tools/xmnpu_p2_tma_probe_ab2b.py`、`tools/test_xmnpu_p2_tma_probe_ab2b.py`、`tools/xmnpu_p2_tma_probe_ab2b_run.py`、`tools/xmnpu_guard.py`（AB2b-B8 waivable 合同登记）、`notes/xmnpu-p2-ab2b-b8-implementation.md` |
| `d199798` | `ds/p2-ab2b-b8` | `311429e` | `tools/test_xmnpu_guard.py` 补 AB2b-B8 waivable 合同回归断言 |
| `2a5f1bc` | `qwen/v1-golden-repro-audit` | `b19e952` | `notes/xmnpu-v1-golden-repro-audit.md`（27 golden 逐位复现审计） |
| `ce0d60a` | `qwen/mimo-assets-inventory` | `3106f99` | `notes/xmnpu-mimo-xiaoai-assets-inventory.md`（MiMo/Xiaomi NPU 资产盘点，独立研究记录） |

## AB2b-B8 证据边界（事实）
- 设备单窗 PASS 证据由 lead 复制到主仓 ignored `artifacts/xmnpu/qa/ab2b_b8_evidence_20261228_225426/`（含 `manifest.json`/`result.json`/`repro_command.txt`/`device.txt` 等；本轮未复跑、不入库）。
- 受控事实（仅本单窗）：B 组 `BBOX8`，`OC/8=64`，`K=8` 八个输出行均参与；C row0 首 2048B 对 `ref_c0` byte-match（4KB 中后 2048B 与首块重复，属合同内未定义现象）；`C[1..7,:]` 未定义（非预期对照失败，已记录）；`f00/f10` 描述符语义仍未解码。
- **M2 仍未达成**；不构成通用 K-slice / 通用 GEMM 能力证据。

## Q34/Q35 事实边界
- Q34：27 个 `models/golden/*.npz` 均有已跟踪逐位生成脚本（抽查 `mnist`、`densenet121` SHA-256 等于现有 golden）；缺口=版本/环境钉住与文档补齐，不是“无来源”。
- Q35：MiMo/Xiaomi NPU 资产盘点仅为独立研究记录，**不纳入 xmnpu 编译器验收结论**。

## 主机验证（worktree；缺夹具用主仓只读临时 symlink/副本，跑后清理）
- `tools/xmnpu_p2_tma_probe_ab2b.py --check`：PASS（contract=`tma_probe_ab2b_b8_f32_plan`，waived=18）。
- `tools/test_xmnpu_p2_tma_probe_ab2b.py`：**17/17 PASS**。
- `--emit` 两次确定性：`artifacts/xmnpu/p2gemm_static/ab2b_b8/tma_ab2b_b8_m8k8n512.xkg` SHA256 两次一致（`ab7ce0b9...`）。
- `tools/xmnpu_guard.py plan --no-waiver artifacts/xmnpu/p2gemm_static/ab2b_b8/tma_ab2b_b8_m8k8n512.xkg`：**FAIL exit=1**（18 条 `ISA_CTRL`/`ISA_SYNC_UNVERIFIED`，预期）。
- `tools/test_xmnpu_guard.py`：**214/214 PASS**（含 AB2b-B8 waivable 合同断言）。
- `tools/test_xmnpu_p2_gemm_ab2.py`：**269/269 PASS**。
- `tools/test_xmnpu_p2_tma_probe_a.py`：**17/17 PASS**。
- `tools/test_xmnpu_p2_tma_probe_a_run.py`：**12/12 PASS**。
- `tools/test_xmnpu_guard_gemm_v5_registry.py`：**7/7 PASS**。
- `tools/test_xmnpu_guard_v5safe_registry.py`：**6/6 PASS**。
- `artifacts/xmnpu/qa/run_local_tests.py`：**26/26 PASS, total 37.7s, FAILS: []**（临时只读 symlink `artifacts/`/`models/prepared`/`tools/fsr4`/`tests/tools/npu/out` 等 + mlvenv 副本绑定 worktree WS；QA logs/results 本地；清理后 `git status` 干净）。

## 文档/SDK/计数同步
- 更新：`README.md`、`docs/final-report.md`（R116 事实补充，不改 §1-§17）、`docs/xmnpu-v1.0-release-notes-draft.md`（R116 草案事实同步，仍未批准）、`notes/xmnpu-acceptance-verification.md`/`notes/xmnpu-v1-acceptance.md`（Round 116 事实注记，不改判定）、`notes/xmnpu-toolchain-status.md` §170、`sdk/xmnpu/CHANGELOG.md`、`sdk/xmnpu/README.md`。
- 镜像：`sdk/xmnpu/notes/{xmnpu-p2-ab2b-b8-implementation.md,xmnpu-v1-golden-repro-audit.md,xmnpu-mimo-xiaoai-assets-inventory.md,xmnpu-p3-sdk-sync-20261228-r116.md,xmnpu-toolchain-status.md,xmnpu-v1-acceptance.md,xmnpu-acceptance-verification.md}`，`sdk/xmnpu/docs/{xmnpu-v1.0-release-notes-draft.md,final-report.md}`。
- `git diff --check`：通过（无 trailing whitespace/error）。

## 计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`，mlvenv，TMPDIR on /vol1）
```json
{"git": {"branch": "ice/batch-r116", "head": "3106f99"}, "tools_top_level_py": 337, "notes_md": 448, "notes_top_level_files": 451, "sdk_xmnpu": {"tracked": {"count": 925, "file_bytes": 22868750}, "disk": {"count": 925, "file_bytes": 22868750}, "du": {"du_bytes": 22914966}}}
```
（tracked=git 口径；disk/du 此处与 tracked 一致；commit 后 tracked 将包含本同步新增文件，ff 后以 main 实测为准。）

## 遗留/阻塞
- AB2b-B8：仅单窗受控探针；`f00/f10` 未解码、C row1..7 未定义、无通用 K-slice/M2 证据；后续需独立最小探针/设计并获用户批准后再设备单窗。
- Q34：golden 版本/环境钉住与文档缺口待补（不阻塞本批事实记录）。
- Q35：仅研究记录，不纳入编译器验收。
- 未触设备/未 push/未 ff main；主仓 ignored AB2b 证据未复制入 worktree（笔记保留主仓路径说明）。
