# P3 SDK/文档同步记录（2026-12-29 R128）

- 分支：`ice/batch-r128`（worktree `.worktrees/ice_batch_r128`）
- 基线：main `f0c8ac2`（R127）
- 范围：集成 M1（`1bef634`）、ds flatten/batch 设备结果（`a74e462`）、Q70（`afa7914`）、Q71（`200e707`）、Q72（`8e7fe2c`）、Q73（`d717da5`）；文档/SDK/计数同步。**仅主机/离线集成，不 push / 本轮未触设备。**

## 1. Cherry-pick 映射（按序，无冲突）

| 序号 | 源提交 | 源分支/基线 | worktree 提交 | 说明 |
|---:|---|---|---|---|
| 1 | `1bef634` | `ice/m8n-m1-qa` @ `6a118e5` | `38cdf1e` | M1：`tools/xmnpu_guard.py` AB2b 探针文案（B8/M8N/W2/W3/W4a 实际设备状态）+ `tools/test_xmnpu_p2_tma_probe_m8n.py` 2 个 p3[1] 负例 + `notes/xmnpu-m8n-guard-qa-hardening.md`（42 行） |
| 2 | `a74e462` | `ds/p2-gemm-flatten-batch-verify` @ `a3abcc0` | `6c5b403` | ds 单窗结果：`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify-result.md`（batch 20261229_063500 + flatten C32 20261229_063600） |
| 3 | `afa7914` | `qwen/p2-gemm-precision-memo` @ `6a118e5` | `7776172` | Q70：`notes/xmnpu-p2-gemm-route-a-precision-contract-memo.md`（Route A 精度/CLI 契约决策备忘） |
| 4 | `200e707` | `qwen/p2-gemm-flatten-batch-result-review` @ `a74e462` | `dfd2056` | Q71：`notes/xmnpu-p2-gemm-route-a-flatten-batch-result-review.md`（独立复核 PASS） |
| 5 | `8e7fe2c` | `qwen/p2-m8n-m1-review` @ `1bef634` | `e1e702f` | Q72：`notes/xmnpu-p2-m8n-m1-review.md`（M1 独立复核 PASS） |
| 6 | `d717da5` | `qwen/v1-local-qa-versioning-proposal` @ `6a118e5` | `4079952` | Q73：`notes/xmnpu-v1-local-qa-versioning-proposal.md`（本地 QA runner 纳入 git 版本控制方案审计，只读不实施） |

## 2. 事实/边界（必须保持）

- **M1（1bef634/38cdf1e）**：仅 guard 文案/测试硬化与 QA 入册；不改合同名/SHA/waiver 结构/`--no-waiver` 行为/阈值/验收口径；p3[1] 精确 P3 等值校验已存在，本次仅补 M8N A/C p3[1] 负例；不解码 f00/f10；不宣称 M8N/W2/W3/W4a 生产化或新设备证据（设备结果引用既有 notes：M8N PASS 20261229_004200、W2 FAIL 20261229_011000、W3 PASS 20261229_020500、W4a PASS 20261229_031000、B8 PASS 20261228_225426）。
- **ds flatten/batch 单窗（a74e462/6c5b403，20261229_063500 / 20261229_063600）**：两窗均 exit 0、`SINGLE-WINDOW DEV VERIFY: PASS`；runner `lock_acquired/sha_verified=true`（runner pin `6cccfb7a…` / 179896B），`boot_id 26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后一致，cleanup ok（远端目录已删、REMOTE_GONE），无 FROZEN/BLOCKED，无重试/无变体切换/无单窗双执行。batch：B=2,M=4,K=64,N=128，Path C max_abs `0.0013804435729980469` / limit `0.08001679420471192`，raw 4096B / payload 2048B，`y.bin` sha256 `bf2fe9682bcd18aeb56ac64e505a9a4b56e9e332e5dbcae80ef56895fa6aaa2c`，payload sha256 `2643998130dce401b24261ade18e29383b1b029bb7adc8ac7c23182a9a29803b`。flatten C32：C=32,H=4,W=4,K=512,N=128，Path C max_abs `0.000881195068359375` / limit `0.082644624710083`，raw 4096B / payload 256B，`y.bin` sha256 `fad93e8723aecfd28a3f1601779c1c10901d7e1dab0ef669a8ea88d0f32b1008`，payload sha256 `1a3ac572936d0ee75457a3c7adc3bf194873b43c430337d7df3e51bf00ec9171`。**C64 未执行**。
- **Q71（200e707/dfd2056）**：独立复核 PASS（P2：attempts 字段缺失、REMOTE_GONE 为 cleanup 断言）；证据完整性/独立数值复算（两窗 max_abs/sha256/ULP 逐位一致）/可复现性/协议与安全边界通过。
- **Q72（8e7fe2c/e1e702f）**：独立复核 M1 PASS；QA 30/30（37.2s）；P1 跟进（QA runner ignored 不可从 git 复现、AGENTS/docs 计数 26→30 未同步）留后续/R128 记录为待决。
- **Q70（afa7914/7776172）**：仅决策备忘（不改代码/测试/验收/AGENTS/roadmap）；P1-1（auto/f32 需显式 `--precision f16`）/P1-2（AGENTS 旧 ULP 措辞与 roadmap §0 Path C 不一致）/P2-1（`lower_graph(precision=f32)` 非量化 MatMul 静默 f16，CLI 已 fail-closed）**仍待用户/lead 裁决**；本批不改 AGENTS/CLI 默认；P2-1 修复不在本批（另行）。
- **Q73（d717da5/4079952）**：只出方案未实施；runner 仍 ignored、不提交 runner、不改 `.gitignore`；`tools/xmnpu_qa_repro.py` 26→30 同步与 runner 入库留 lead/用户决策（本批不改）。
- **边界**：单窗/非多窗统计/非性能 A/B/非生产化/未达 Gate M2/验收 3 仍 PARTIAL；P1-1/P1-2 未决；C64/K≥8177/M2 等限制保留；不得夸大 device proven 范围（仅限既有单窗证据）。

## 3. 验证（主机/离线）

worktree 缺失 gitignored 夹具（`tools/mlvenv`、`tools/fsr4/tests`、`artifacts`、`tools/npu/out`）时使用指向主仓的**临时只读 symlink**，结束后清理，worktree 恢复干净（仅 R128 SDK 镜像变更）。

- `tools/mlvenv/bin/python tools/test_xmnpu_guard.py`：**214/214 PASS**（32.863s）
- `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_m8n.py`：**16/16 PASS**
- `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w2.py`：**18/18 PASS**
- `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w3.py`：**30/30 PASS**
- `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w4a.py`：**46/46 PASS**
- `tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab2.py`：**269/269 PASS**
- `tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py`（主仓 QA 清单，M1 后 30 项）：**30/30 PASS**（total 38.5s，FAILS: []）。注：首跑因 worktree 缺 `tools/npu/out` symlink 导致 `fsr402_p0` 缺 runner（29/30，环境问题非代码回归）；补齐只读 symlink 后重跑 30/30 全绿。
- `git diff --check`：通过（提交前复核）。

## 4. 文档/SDK 同步

- 根+SDK：`README.md` / `sdk/xmnpu/README.md` 增补 R128 近期更新；`sdk/xmnpu/CHANGELOG.md` 增补 R128；`docs/final-report.md` + `sdk/xmnpu/docs/final-report.md` 增补 R128 事实补注；`docs/xmnpu-v1.0-release-notes-draft.md` + `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md` 增补 R128 fact update（保持镜像一致）；`notes/xmnpu-toolchain-status.md` + `sdk/xmnpu/notes/xmnpu-toolchain-status.md` 新增 §182；本记录 `notes/xmnpu-p3-sdk-sync-20261229-r128.md` + SDK 镜像。
- SDK 镜像新笔记（与根一致）：`xmnpu-m8n-guard-qa-hardening.md`、`xmnpu-p2-gemm-route-a-flatten-batch-dev-verify-result.md`、`xmnpu-p2-gemm-route-a-precision-contract-memo.md`、`xmnpu-p2-gemm-route-a-flatten-batch-result-review.md`、`xmnpu-p2-m8n-m1-review.md`、`xmnpu-v1-local-qa-versioning-proposal.md`。
- SDK 工具镜像（与根一致）：`sdk/xmnpu/tools/xmnpu_guard.py`、`sdk/xmnpu/tools/test_xmnpu_p2_tma_probe_m8n.py`。
- 计数同步（保守）：仅在 `notes/xmnpu-toolchain-status.md`（+SDK 镜像）当前命令/当前状态行将 QA 26 项/26/26 改为 30 项/30/30（M1 已更新 QA 清单）；历史小节/历史回归记录保留原值。

## 5. 待决项/未改（按指令）

- **未改（待决）**：`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`（+SDK 镜像）、`.gitignore`、`tools/xmnpu_qa_repro.py`（+SDK 镜像）——Q73 指出 runner/计数版本化与 `xmnpu_qa_repro.py` 26→30 同步需 lead/用户裁决；本批不改。
- **未并入（R129）**：P2-1 修复（`f37a0d0`，lower_graph f32 非量化 MatMul fail-closed）、Q74（`17cc6dd`）、beam 评审、Q75 性能证据审计。
- **Q70 待决**：P1-1（auto/f32 MatMul 需显式 `--precision f16` 的产品口径）、P1-2（AGENTS ULP 旧措辞 vs roadmap/验收 Path C 统一）、P2-1（lower_graph fail-closed）均待用户/lead 裁决；本批不改代码/默认值/验收。
- **未做**：不 push、不触设备、不改编译器行为/guard 逻辑/合同/waiver/阈值/验收判定；不改历史事实。

## 6. 最终提交 / ff

- 最终 docs/SDK 同步提交：本次 R128 docs/SDK/计数同步提交（见 git log；本记录随该提交入库）。
- ff-only：确认主仓 main 仍 `f0c8ac2` 后执行 `git -C /vol1/1000/DeepSeek\ 工作区/小米Pad项目 merge --ff-only ice/batch-r128`。

## 7. 计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）

```json
{
  "counts": {
    "notes_md": {
      "source": "os.scandir(notes/) 顶层，仅 *.md 文件",
      "value": 514
    },
    "notes_top_level_files": {
      "source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）",
      "value": 517
    },
    "sdk_xmnpu": {
      "disk": {
        "count": 1017,
        "file_bytes": 24620705,
        "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）",
        "status": "ok"
      },
      "du": {
        "du_bytes": 24672931,
        "source": "du -sb /vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r128/sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）",
        "status": "ok"
      },
      "tracked": {
        "count": 1010,
        "file_bytes": 24577997,
        "source": "git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和",
        "status": "ok"
      }
    },
    "tools_top_level_py": {
      "source": "os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）",
      "value": 356
    }
  },
  "extra_dirs": {},
  "root": "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r128",
  "schema_version": 1
}
```
