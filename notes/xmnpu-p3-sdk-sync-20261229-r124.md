# xmnpu P3/SDK 同步记录 — 2026-12-29 Round 124（Q60/Q61 Route A GEMM 形状矩阵审计 + stock OC>64 bundle 守卫修复，host-only）

## 范围
- 基线：main `eb99c4d`（R123）。
- worktree：`.worktrees/ice_batch_r124` / 分支 `ice/batch-r124`。
- 仅本地集成；不 push；未触设备/adb/su/NPU/重启；不改验收判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）。

## cherry-pick（按序，无冲突）
| 源提交 | worktree 提交 | 内容 |
|---|---|---|
| `d787e71`（`qwen/p2-gemm-route-a-shape-matrix`，基于 d09e8f1） | `e297978` | Q60 审计笔记 `notes/xmnpu-p2-gemm-route-a-shape-matrix.md`（66 行） |
| `591c43c`（`qwen/p2-gemm-stock-oc-guard`，基于 d09e8f1） | `b57bb37` | Q61：`tools/xmnpu_lowering.py` 新增 `_emit_gemm_stock_conv`（+52/-4 调用点统一）；OC>64 时输入宽度零填充到 align16、stock conv 跑物理宽后 `copy2d` 切回逻辑列；OC≤64 字节不变；超 smem/非方核回落 convgen。新增 `tools/test_xmnpu_gemm_oc_bundle.py`（23/23）+ `notes/xmnpu-p2-gemm-route-a-oc-guard-fix.md`（50 行） |

## 事实/边界（必须保持）
- Q60 发现：Route A stock GEMM（W=1→16 的 stock 1×1 conv 路径）在 `OC=align16(N)>64` 时 `check_convsplit_geometry` 因 `OW%16!=0` 拒绝（E_CONV_GEOMETRY / export E_BUNDLE），但数值 interpret 仍 PASS；convgen（W=16 填充）与 OC≤64 全 PASS。K 边界：K=8176 接受，K>=8177 拒绝（E_LOWERING，split-K 未实现）。
- Q61 修复：OC>64 时对输入右侧零填充至 align16(OW)、stock conv 跑物理宽后 `copy2d` 切回逻辑列（同 `_emit_conv_image` 宽填充 workaround）；OC≤64 保持 W=1 字节不变；填充后超 smem/非方核回落 convgen。**不放宽 guard/waiver/几何约束。**
- **仅主机仿真**：W=1→16 的 stock 路径尚无真机具体 GEMM 形状验证，**不得宣称 device proven / 生产化完成 / M2 达成**。
- K>=8177 仍拒绝（split-K 未实现）。
- Route A P1-1/P1-2 口径仍待用户/lead 决策，本批不改验收/`AGENTS.md`/roadmap；不得夸大。

## 验证（主机/离线，实跑）
- `tools/test_xmnpu_gemm_oc_bundle.py`：23/23 PASS。
- `tools/test_xmnpu_gemm_chunking.py`：67/67 PASS。
- `tools/test_xmnpu_onnx_matmul_rank2_m.py`：24/24 PASS。
- `tools/test_xmnpu_guard.py`：214/214 OK（32.936s）。
- `tools/xmnpu_conv_ops.py --check-tpl`：17/17 ok。
- `artifacts/xmnpu/qa/run_local_tests.py`：26/26 PASS（total 35.4s，FAILS: []）。
- 可选附加（快，实跑）：`test_xmnpu_onnx_matmul_batch.py` 19/19 PASS；`test_xmnpu_onnx_matmul_b3.py` 30/30 PASS；`test_xmnpu_onnx_matmul_bcast.py` 37/37 PASS；`test_xmnpu_onnx_gemm_rank2_m.py` 46/46 PASS。
- `git diff --check`：通过（最终提交前复核）。
- worktree 缺 gitignored 夹具（`tools/mlvenv`、`artifacts`、`tools/fsr4/tests`、`tools/npu/out`）时使用临时只读 symlink 指向 main；测试后已清理，worktree `git status --short` 干净（无遗留 symlink）。

## 文档/SDK 同步
- 根+SDK README：新增 R124 小节（最小 hunk，保留 SDK README 历史；未用根 README 覆盖 SDK README）。
- `sdk/xmnpu/CHANGELOG.md`：新增 R124 条目。
- `docs/final-report.md` + `sdk/xmnpu/docs/final-report.md`：新增 R124 事实补注。
- `docs/xmnpu-v1.0-release-notes-draft.md` + `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md`：新增 R124 事实更新。
- `notes/xmnpu-toolchain-status.md` + `sdk/xmnpu/notes/xmnpu-toolchain-status.md`：新增 §178。
- `notes/xmnpu-p2-gemm-route-a-shape-matrix.md`、`notes/xmnpu-p2-gemm-route-a-oc-guard-fix.md`：镜像至 `sdk/xmnpu/notes/`。
- `tools/xmnpu_lowering.py`、`tools/test_xmnpu_gemm_oc_bundle.py`：同步至 `sdk/xmnpu/tools/`（与根一致）。
- 本记录镜像：`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261229-r124.md`。

## 计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）

```json
{"counts":{"notes_md":{"source":"os.scandir(notes/) 顶层，仅 *.md 文件","value":492},"notes_top_level_files":{"source":"os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）","value":495},"sdk_xmnpu":{"disk":{"count":990,"file_bytes":24191404,"source":"os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）","status":"ok"},"du":{"du_bytes":24241516,"source":"du -sb .../sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）","status":"ok"},"tracked":{"count":986,"file_bytes":24168822,"source":"git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和","status":"ok"}},"tools_top_level_py":{"source":"os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）","value":351}},"schema_version":1}
```
（计数采集时 worktree HEAD=`b57bb37`，即 Q61 cherry-pick 后、R124 文档/SDK 同步暂存前；本轮新增 sdk/xmnpu/notes 同步记录与 §178/toolchain/README/changelog/docs 更新尚未计入 tracked，提交后 tracked 将增加。）

