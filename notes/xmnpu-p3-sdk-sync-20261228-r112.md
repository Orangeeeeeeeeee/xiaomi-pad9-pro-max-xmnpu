# xmnpu P3/SDK 同步记录（2026-12-28 Round 112，ice/batch-r112）

> 基线：`6b243c9`（main，Round 111 后）。本记录仅覆盖 Round 112（P2-TMA-Probe-A 候选A + Q28 QA 复现预检工具 + Q29 发布就绪清单）批次集成后的主机/离线文档与 SDK 同步；不改验收判定/阈值/waiver/guard 语义，不触设备。

## 1. 批次范围 / commit 映射（源 → worktree）

- `a09b808`（ds/p2-tma-probe-a）→ `8a6fbfc`：`feat(xmnpu): 新增 P2-TMA-Probe-A 候选 A 离线探针与静态合同`（新增 `tools/xmnpu_p2_tma_probe_a.py`、`tools/test_xmnpu_p2_tma_probe_a.py`、`notes/xmnpu-p2-tma-probe-a.md`，修改 `tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`）。
- `a3cb557`（ds/p2-tma-probe-a）→ `7c22673`：`feat(xmnpu): 新增 P2-TMA-Probe-A 候选 A 单窗 runner 与离线测试`（新增 `tools/xmnpu_p2_tma_probe_a_run.py`、`tools/test_xmnpu_p2_tma_probe_a_run.py`）。
- `ed1b6a5`（ds/p2-tma-probe-a）→ `b47ac07`：`docs(xmnpu): 记录 P2-TMA-Probe-A 候选 A 真机单窗通过结果`（更新 `notes/xmnpu-p2-tma-probe-a.md`；真机 PASS 为源提交既有记录，本轮未复跑）。
- `467217b`（qwen/v1-qa-repro）→ `70de2fb`：`QA 夹具预检工具`（新增 `tools/xmnpu_qa_repro.py`、`tools/test_xmnpu_qa_repro.py`）。
- `82c5ce5`（qwen/v1-qa-repro）→ `e9eaeb8`：`QA 可复现性笔记：追加 §9 预检工具使用节`（更新 `notes/xmnpu-qa-reproducibility.md`）。
- `9772c3f`（qwen/v1-release-readiness）→ `9ad333f`：`Q29 发布就绪检查清单`（新增 `notes/xmnpu-v1-release-readiness-checklist.md`）。

cherry-pick 顺序：`7eac730..ed1b6a5`（3 提交）、`a67c175..82c5ce5`（2 提交）、`9772c3f`（1 提交）；无冲突，作者信息保留。

## 2. 主机回归（全部 PASS）

环境：`/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python`；`TMPDIR=$PWD/.tmp`（worktree 内 `/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r112/.tmp`）。worktree 无 `artifacts/` 与部分 QA 夹具，执行前创建临时只读 symlink（指向主仓）：`artifacts -> /vol1/1000/DeepSeek 工作区/小米Pad项目/artifacts`、`tools/fsr4/tests -> /vol1/1000/DeepSeek 工作区/小米Pad项目/tools/fsr4/tests`、`tools/npu/out -> /vol1/1000/DeepSeek 工作区/小米Pad项目/tools/npu/out`；QA 脚本因按 `__file__` realpath 解析 WS/PY，另用临时补丁副本 `.tmp/run_qa.py`（WS=cwd，PY=主仓 mlvenv，日志写 `.tmp/qa`）执行；**所有 symlink/`.tmp` 跑后已删除，`git status` 干净**。

| 命令 | 结果 | 耗时(real) |
|---|---:|---:|
| `TMPDIR=$PWD/.tmp python -u tools/test_xmnpu_p2_tma_probe_a.py` | 17/17 PASS（`Ran 17 tests in 0.730s`, OK） | 0.94s |
| `TMPDIR=$PWD/.tmp python -u tools/test_xmnpu_p2_tma_probe_a_run.py` | 12/12 PASS（`Ran 12 tests in 0.682s`, OK） | 0.84s |
| `TMPDIR=$PWD/.tmp python -u tools/test_xmnpu_guard.py` | 214/214 PASS（`ran=214 failures=0 errors=0 skipped=0 -> PASS`） | 11.80s |
| `TMPDIR=$PWD/.tmp python -u tools/test_xmnpu_p2_gemm_ab2.py` | 269/269 PASS（`passed=269 failed=0`） | 0.23s |
| `TMPDIR=$PWD/.tmp python -u tools/test_xmnpu_qa_repro.py --smoke-main-repo --fixtures-root "/vol1/1000/DeepSeek 工作区/小米Pad项目"` | 44/44 PASS（`RESULT 44/44 PASS, 0.47s`） | 0.49s |
| `TMPDIR=$PWD/.tmp python -u .tmp/run_qa.py`（= `artifacts/xmnpu/qa/run_local_tests.py` 补丁副本） | 26/26 PASS（`SUMMARY 26/26 PASS, total 35.6s, FAILS: []`） | 35.65s |

注：`test_xmnpu_guard.py` 首次运行因临时 artifacts symlink 指向错误（相对路径）失败（`FileNotFoundError .../ab2/gemm_ab2a_m8k1n512.expected.bin`），修正为指向主仓绝对路径后通过；该失败为临时环境问题，非代码缺陷，已记录。

## 3. 文档 / SDK 同步

- 同步到 `sdk/xmnpu/`：`tools/xmnpu_p2_tma_probe_a.py`、`tools/test_xmnpu_p2_tma_probe_a.py`、`tools/xmnpu_p2_tma_probe_a_run.py`、`tools/test_xmnpu_p2_tma_probe_a_run.py`、`tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、`tools/xmnpu_qa_repro.py`、`tools/test_xmnpu_qa_repro.py`、`notes/xmnpu-p2-tma-probe-a.md`、`notes/xmnpu-qa-reproducibility.md`、`notes/xmnpu-v1-release-readiness-checklist.md`、本记录。
- 更新：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`notes/xmnpu-toolchain-status.md`（§166）、`notes/xmnpu-v1-acceptance.md`（顶部 Round112 事实注，不改判定/阈值/waiver）。
- `docs/xmnpu-v1.0-release-notes-draft.md` **未修改**（待 Q30/用户批准）；`AGENTS.md` **未修改**。

## 4. 计数（`tools/xmnpu_doc_counts.py --json`）

```json
{
  "counts": {
    "notes_md": {"source": "os.scandir(notes/) 顶层，仅 *.md 文件", "value": 436},
    "notes_top_level_files": {"source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）", "value": 439},
    "sdk_xmnpu": {
      "disk": {"count": 910, "file_bytes": 22564395, "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）", "status": "ok"},
      "du": {"du_bytes": 22609683, "source": "du -sb .../sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）", "status": "ok"},
      "tracked": {"count": 900, "file_bytes": 22343272, "source": "git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和", "status": "ok"}
    },
    "tools_top_level_py": {"source": "os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）", "value": 332}
  },
  "schema_version": 1
}
```

（worktree 同步后、commit 前实测；commit/ff 后以 main 实测为准。）

## 5. 限制 / 偏差

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。
- P2-TMA-Probe-A 真机单窗 PASS 记录来自源提交 `ed1b6a5`/note，本轮未复跑。
- Q29 发布就绪清单已集成（审计文档），不改变发布结论；发布说明草案仍待 Q30/用户批准。
- QA 26/26 运行使用了临时补丁副本 `.tmp/run_qa.py` 与主仓只读 fixtures/npu out symlink（因 worktree 无 fixtures 且 QA 脚本按 realpath 解析）；跑后清理，无残留。
