# xmnpu P3/SDK 同步记录 — 2026-12-29 Round 126（Q64/Q65 Route A stock GEMM OC>64 flatten/batch 主机数值测试+独立复核集成，host-only）

## 范围
- 基线：main `a3abcc0`（R125）。
- worktree：`.worktrees/ice_batch_r126` / 分支 `ice/batch-r126`。
- 仅本地集成；不 push；未触设备/adb/su/NPU/重启；不改验收判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）；不改生产代码/测试逻辑/guard/合同。

## cherry-pick（按序，无冲突）
| 源提交 | worktree 提交 | 内容 |
|---|---|---|
| `d236f44`（`qwen/p2-gemm-oc-flatten-batch`，基线 6a338cd） | `b41fcc5` | Q64：`tools/test_xmnpu_gemm_oc_flatten_batch.py`（459 行）+ `notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md`（31 行） |
| `c8c8229`（`qwen/p2-gemm-oc-flatten-batch-review`，基线 d236f44） | `7d5bc45` | Q65 独立复核：`notes/xmnpu-p2-gemm-oc-flatten-batch-review.md`（25 行） |

## 事实/边界（必须保持）
- Q64 为主机 interpret/bundle/guard 测试（不改生产代码/guard/合同）：`test_xmnpu_gemm_oc_flatten_batch.py` 34/34。flatten（rank-4 NCHW `[1,C,H,W]`→Reshape→MatMul→`[1,N]`，N=128，OC=64/32，K=1024/512）宽填充物理 W=19/pad=1（align16(OW)=16，方窗），max_abs 0.000361/0.000274；OC≤64 对照 W=4 max_abs 0.000245。batch 3D OC>64（W=16/pad=B，4 变体：shared B K=64/256、rank-3 B 逐 batch 权重、rank-2 A 广播）max_abs 0.000114–0.000246；OC≤64 对照 W=1 max_abs 0.000109。guard 未削弱（仍拒绝 OC>64/OW%16!=0，接受宽填充 align16(OW) 与 OC<=64 OW=1）。容差 Path C atol/rtol=2e-2（fp64 独立参考，f16 interpret）。
- Q65 独立复核 PASS（无 P0/P1；P2-1 未显式声明累加顺序、P2-2 flatten N>1 负例诊断未测 `:7579-7581`）。
- **flatten/batch 真机执行尚未验证，不宣称 device proven**；R125 已有一条 rank-2 `M=4,K=256,N=128` 单窗 PASS（不扩展为 flatten/batch 真机证明）。flatten 全窗 stock 需方窗（KH==KW）；非方窗回退 convgen（数值仍正确）；flatten 融合当前要求 N=1。K≥8177 split-K 未实现（历史边界）。不写 Gate M2/验收达成；不改旧历史事实。

## 验证（主机/离线，实跑）
- `tools/test_xmnpu_gemm_oc_flatten_batch.py`：34/34 PASS。
- `tools/test_xmnpu_gemm_oc_bundle.py`：23/23 PASS。
- `tools/test_xmnpu_gemm_chunking.py`：67/67 PASS。
- `tools/test_xmnpu_guard.py`：214/214 OK（33.060s）。
- `artifacts/xmnpu/qa/run_local_tests.py`：26/26 PASS（total 35.7s，FAILS: []）。
- `git diff --check`：通过（最终提交前复核）。
- worktree 缺 gitignored 夹具（`tools/mlvenv`、`artifacts`、`tools/npu/out`、`tools/fsr4/tests`）时使用临时只读 symlink 指向 main；测试后已清理，worktree `git status --short` 干净（无遗留 symlink）。

## 文档/SDK 同步
- 根+SDK README：新增 R126 小节（最小 hunk，保留 SDK README 历史；未用根 README 覆盖 SDK README）。
- `sdk/xmnpu/CHANGELOG.md`：新增 R126 条目。
- `docs/final-report.md` + `sdk/xmnpu/docs/final-report.md`：新增 R126 事实补注。
- `docs/xmnpu-v1.0-release-notes-draft.md` + `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md`：新增 R126 事实更新。
- `notes/xmnpu-toolchain-status.md` + `sdk/xmnpu/notes/xmnpu-toolchain-status.md`：新增 §180。
- 新笔记/测试镜像至 `sdk/xmnpu/`：`tools/test_xmnpu_gemm_oc_flatten_batch.py`、`notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md`、`notes/xmnpu-p2-gemm-oc-flatten-batch-review.md`。
- 本记录镜像：`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261229-r126.md`。

## 计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）

```json
{
  "counts": {
    "notes_md": {
      "source": "os.scandir(notes/) 顶层，仅 *.md 文件",
      "value": 500
    },
    "notes_top_level_files": {
      "source": "os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）",
      "value": 503
    },
    "sdk_xmnpu": {
      "disk": {
        "count": 1001,
        "file_bytes": 24371813,
        "source": "os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）",
        "status": "ok"
      },
      "du": {
        "du_bytes": 24422743,
        "source": "du -sb .../sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）",
        "status": "ok"
      },
      "tracked": {
        "count": 997,
        "file_bytes": 24341147,
        "source": "git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和",
        "status": "ok"
      }
    },
    "tools_top_level_py": {
      "source": "os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）",
      "value": 354
    }
  },
  "schema_version": 1
}
```
（计数采集时 worktree HEAD=`7d5bc45`，即 2 个 cherry-pick 后、R126 文档/SDK 同步文件写入后、最终提交前；本轮新增 sdk 同步记录/§180/README/changelog/docs 更新及 SDK 镜像测试+笔记尚未计入 tracked，提交后 tracked 将增加。）
