# xmnpu P3/SDK 同步记录 — 2026-12-29 Round 125（Route A stock GEMM OC>64 真机单窗复核链集成，host-only）

## 范围
- 基线：main `6a338cd`（R124）。
- worktree：`.worktrees/ice_batch_r125` / 分支 `ice/batch-r125`。
- 仅本地集成；不 push；未触设备/adb/su/NPU/重启；不改验收判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）。

## cherry-pick（按序，无冲突）
| 源提交 | worktree 提交 | 内容 |
|---|---|---|
| `36e5c5d`（`qwen/p2-gemm-oc-guard-review` @591c43c） | `60ff8b1` | Q62 独立复核笔记 `notes/xmnpu-p2-gemm-route-a-oc-guard-review.md`（53 行） |
| `3d7294c`（`ds/p2-gemm-n128-verify` @591c43c） | `17014e0` | ds 工具/测试/说明：`tools/xmnpu_dev_verify_gemm_oc.py`、`tools/test_xmnpu_dev_verify_gemm_oc.py`、`notes/xmnpu-p2-gemm-route-a-oc-dev-verify.md` |
| `ae516fe`（同分支） | `fbf8b35` | 单窗结果笔记 `notes/xmnpu-p2-gemm-route-a-oc-dev-verify-result.md` |
| `87197cd`（`qwen/p2-gemm-oc-dev-verify-review` @ae516fe） | `297ecd0` | Q63 复核笔记 `notes/xmnpu-p2-gemm-route-a-oc-dev-verify-review.md`（39 行） |

## 事实/边界（必须保持）
- 20261229_070000 唯一单窗 PASS：`M=4,K=256,N=128` f16 Route A stock conv 路径（Q61 OC>64 宽填充 W=16）真机单次执行；runner `lock_acquired/sha_verified=true`（runner pin `6cccfb7a…` / 179896B）、boot_id 前后一致、cleanup ok、无 FROZEN/BLOCKED；`y.bin` 4096B sha `cb417440…`、payload `f36e645d…`；Path C limit `0.086696`，设备 vs f32 逻辑参考 `max_abs=0.001363754`，vs f16 操作数参考 `max_abs=0.000816106`；严格 ULP 诊断 `max=64`、`>1=97`、`>2=57`（不达 ≤1–2 ULP，仅诊断口径，不得当验收通过）。
- Q62 PASS（无 P0/P1；仅 P2 flatten/batch 数值用例缺口）；Q63 PASS（sha/数值/健康/清理/复现性一致；P2 观察项严格 ULP 与 attempts 字段缺失）。证据归档主仓 `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/`。
- 边界：仅单形状真机证明；flatten/batch 的 OC>64 数值/真机验证待 Q64/后续；K≥8177 split-K 未实现；Route A P1-1（CLI 默认需显式 `--precision f16`）/P1-2（f16 GEMM 2e-2 Path C 与 roadmap §0 严格 ULP 差异）仍待用户/lead 裁决，本批只写文档，不改代码/默认值/验收。不得宣称 Gate M2 达成、通用 GEMM 或生产化完成。
- 本批不重写历史 R124 的“仅主机”表述（当时状态）；新增 R125 当前状态节。
- Q64 的 `tools/test_xmnpu_gemm_oc_bundle.py` 改动与 `notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md` 不属于本批，未触碰。

## 验证（主机/离线，实跑）
- `tools/test_xmnpu_dev_verify_gemm_oc.py`：18/18 PASS。
- `tools/test_xmnpu_gemm_oc_bundle.py`：23/23 PASS。
- `tools/test_xmnpu_guard.py`：214/214 OK（32.740s）。
- `artifacts/xmnpu/qa/run_local_tests.py`：26/26 PASS（total 35.5s，FAILS: []）。
- 离线 host precheck：`tools/xmnpu_dev_verify_gemm_oc.py --out-dir /tmp/ice_r125_gemm_oc_host`（默认 host/offline 模式）PASS；`conv_width_pad=1`、W=16/OC=128>64、interpret max_abs=0.0013637542724609375（limit 0.0866961669921875）、guard plan/elf_conv/elf_demo/host 全 PASS（waived 42/31/11/None）；未触设备。
- `git diff --check`：通过（最终提交前复核）。
- worktree 缺 gitignored 夹具（`tools/mlvenv`、`artifacts`、`tools/npu/out`、`tools/fsr4/tests`）时使用临时只读 symlink 指向 main；测试后已清理，worktree `git status --short` 干净（无遗留 symlink）。

## 文档/SDK 同步
- 根+SDK README：新增 R125 小节（最小 hunk，保留 SDK README 历史；未用根 README 覆盖 SDK README）。
- `sdk/xmnpu/CHANGELOG.md`：新增 R125 条目。
- `docs/final-report.md` + `sdk/xmnpu/docs/final-report.md`：新增 R125 事实补注。
- `docs/xmnpu-v1.0-release-notes-draft.md` + `sdk/xmnpu/docs/xmnpu-v1.0-release-notes-draft.md`：新增 R125 事实更新。
- `notes/xmnpu-toolchain-status.md` + `sdk/xmnpu/notes/xmnpu-toolchain-status.md`：新增 §179。
- 新笔记镜像至 `sdk/xmnpu/notes/`：`xmnpu-p2-gemm-route-a-oc-guard-review.md`（Q62）、`xmnpu-p2-gemm-route-a-oc-dev-verify.md`（ds 说明）、`xmnpu-p2-gemm-route-a-oc-dev-verify-result.md`（ds 结果）、`xmnpu-p2-gemm-route-a-oc-dev-verify-review.md`（Q63）。
- 新工具/测试同步至 `sdk/xmnpu/tools/`：`xmnpu_dev_verify_gemm_oc.py`、`test_xmnpu_dev_verify_gemm_oc.py`（与根一致）。
- `notes/xmnpu-ab2b-probe-ledger.md`：本批未补 Route A 条目（可省）；未改。
- 本记录镜像：`sdk/xmnpu/notes/xmnpu-p3-sdk-sync-20261229-r125.md`。

## 计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）

```json
{"counts":{"notes_md":{"source":"os.scandir(notes/) 顶层，仅 *.md 文件","value":497},"notes_top_level_files":{"source":"os.scandir(notes/) 顶层全部文件（任意扩展名，不含子目录）","value":500},"sdk_xmnpu":{"disk":{"count":1005,"file_bytes":24658511,"source":"os.walk(sdk/xmnpu) 递归全部文件（含符号链接指向的文件，不含目录；st_size 求和）","status":"ok"},"du":{"du_bytes":24713357,"source":"du -sb .../sdk/xmnpu（表观字节，含目录 inode 大小，故通常 > file_bytes）","status":"ok"},"tracked":{"count":992,"file_bytes":24234025,"source":"git ls-files -z -- sdk/xmnpu（仅 git 跟踪文件）+ os.stat st_size 求和","status":"ok"}},"tools_top_level_py":{"source":"os.scandir(tools/) 顶层，仅 *.py 文件（含指向文件的符号链接，不含子目录）","value":353}},"schema_version":1}
```
（计数采集时 worktree HEAD=`297ecd0`，即 4 个 cherry-pick 后、R125 文档/SDK 同步文件暂存前；本轮新增 sdk 同步记录与 §179/README/changelog/docs 更新及 SDK 镜像文件尚未计入 tracked，提交后 tracked 将增加。）
