# R111（2026-12-28）P2 GEMM/MatMul 扩形+预算工具 + P2 TMA 设备证据 + v1.0 发布说明草案 + Q26 文档审计 批次集成与 SDK/文档同步（主机/离线）

## 基线
- 分支：`ice/batch-r111`（worktree：`.worktrees/ice_batch_r111`）
- 基线：main `c648143`（Round 110）
- 策略：按顺序 cherry-pick 指定 4 个提交（无冲突）；不拉其它提交；不触设备；不 push。

## Cherry-pick（无冲突）
1. `6ca16ad` → `b4c18f0`：P2 静态 f16 GEMM/MatMul 安全扩形、诊断与预算工具（6 文件：`notes/xmnpu-p2-gemm-budget-report.md`、`notes/xmnpu-p2-gemm-shapes.md`、`tools/test_xmnpu_gemm_chunking.py`、`tools/xmnpu_convgen.py`、`tools/xmnpu_lowering.py`、`tools/xmnpu_p2_gemm_budget.py`）。
2. `61ad03d` → `23c6441`：P2 TMA 真机调研三描述符 B box>1 证据（2 文件：`notes/xmnpu-p2-gemm-ab2b.md`、`notes/xmnpu-p2-tma-device-evidence.md`；AB2b 仍阻塞）。
3. `bc06e24` → `a83bdf8`：v1.0 发布说明草案（1 文件：`docs/xmnpu-v1.0-release-notes-draft.md`；未获发布批准）。
4. `7d76bf3` → `55f2e3a`：Q26 文档一致性审计（1 文件：`notes/xmnpu-v1-docs-consistency-audit.md`）。

冲突：无（`git cherry-pick` 均自动成功；`tools/xmnpu_lowering.py` 为自动合并）。

## 实际测试（主机/离线）
环境：`/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python`；`TMPDIR=/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/_tmp`。worktree 缺少 gitignored 夹具，使用主仓只读临时 symlink（`artifacts`、`models/prepared`、`models/golden/mnist.npz`、`tools/fsr4/tests`、`tools/npu/out`、`tools/mlvenv`），跑后清理并恢复。

| 命令 | 结果 | 耗时 |
|---|---:|---:|
| `python artifacts/xmnpu/qa/run_local_tests.py` | **26/26 PASS, FAILS: []** | real 40.074s |
| `python tools/test_xmnpu_convgen.py` | **43/43 PASS** | real 1.320s |
| `python tools/test_xmnpu_gemm_chunking.py` | **67/67 PASS** | real 4.331s |
| `python tools/test_xmnpu_onnx_gemm_rank2_m.py` | **46/46 PASS** | real 0.783s |
| `python tools/test_xmnpu_onnx_matmul_rank2_m.py` | **24/24 PASS** | real 0.757s |
| `python tools/test_xmnpu_onnx_matmul_batch.py` | **19/19 PASS** | real 0.749s |
| `python tools/test_xmnpu_onnx_gemm_transa.py` | **63/63 PASS** | real 0.791s |
| `python tools/test_xmnpu_onnx_gemm_transa_dynamic.py` | **23/23 PASS**（worst positive max_err=0.006886） | real 0.795s |
| `python tools/test_xmnpu_onnx_layernorm_ncl1d.py` | **82/82 PASS** | real 1.673s |
| `python tools/test_xmnpu_lowering.py` | **311 passed, 0 failed** | real 6.039s |

说明：首次跑 QA 因 worktree `tools/mlvenv`/`tools/fsr4/tests`/`tools/npu/out` symlink 指向错误（相对路径层级不对）导致 9 项 OSError/缺 runner；修正为指向主仓的只读 symlink 后复跑 QA 26/26 PASS。`test_xmnpu_lowering.py` 首次缺 `models/prepared`/`models/golden/mnist.npz`，补只读 symlink 后通过。

## 文档/SDK 同步（本批范围）
- 更新根：`README.md`（Round111 节）、`notes/xmnpu-toolchain-status.md`（§165）、`notes/xmnpu-v1-acceptance.md`（顶部 Round111 事实注 + Q26 P5 计数校准 417/420/880→418/421/881，校准来源 532a825 实测 `tools/xmnpu_doc_counts.py --json`：notes_md=418、notes_top_level_files=421、sdk_xmnpu.tracked count=881）。
- 更新 SDK：`sdk/xmnpu/README.md`（新增 Round111 段，保留 SDK 历史头部，未用根 README 覆盖）、`sdk/xmnpu/CHANGELOG.md`（新增 Round111 条目）。
- 根↔SDK 字节一致（本批新增/变更）：`tools/xmnpu_convgen.py`、`tools/xmnpu_lowering.py`、`tools/xmnpu_p2_gemm_budget.py`、`tools/test_xmnpu_gemm_chunking.py`、`notes/xmnpu-p2-gemm-shapes.md`、`notes/xmnpu-p2-gemm-budget-report.md`、`notes/xmnpu-p2-tma-device-evidence.md`、`notes/xmnpu-p2-gemm-ab2b.md`、`notes/xmnpu-v1-docs-consistency-audit.md`、`notes/xmnpu-p3-sdk-sync-20261228-r111.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-toolchain-status.md`。
- 未触碰 Q27 并行文件：`docs/final-report.md`、`notes/xmnpu-general-compiler-roadmap.md`、`notes/xmnpu-v1-release-matrix.md`、`notes/xmnpu-p3-sdk-sync-20261228-r109.md`、`notes/xmnpu-qa-reproducibility.md`。

## doc_counts（worktree，同步后实测，最终）
命令：`/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --json`（TMPDIR=/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/_tmp）

```json
{
  "counts": {
    "notes_md": {"value": 431},
    "notes_top_level_files": {"value": 434},
    "sdk_xmnpu": {
      "disk": {"count": 900, "file_bytes": 22308285, "status": "ok"},
      "du": {"du_bytes": 22353029, "status": "ok"},
      "tracked": {"count": 893, "file_bytes": 22223629, "status": "ok"}
    },
    "tools_top_level_py": {"value": 325}
  },
  "schema_version": 1
}
```

注：disk/du 含本地未跟踪项，仅 tracked 为 git 口径；commit/ff 后以 main 实测为准。

## 限制
- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。
- P2 TMA AB2b 仍阻塞（证据见 `notes/xmnpu-p2-tma-device-evidence.md`）。
- Q24 发布说明为草案，未获发布批准。
- 验收口径/证据结论不变（Path C：验收 2 PASS、3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标）。
