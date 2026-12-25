# Round 59 ULP Phase 1/Conv 支持矩阵/Scatter 调研集成 SDK 同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 59（`ice/integrate-r59`，基线主仓 `b955a43`；按序无冲突 cherry-pick `free-beam/ulp-fix`
  的 `666dfd5`/`692fec3`/`68507bc`、`free-beam/conv-general` 的 `90ab4e8`/`c996181`、
  `ice/p1-scatter-survey` 的 `db682d6`）的 ULP Phase 1 主机仿真/设计/测试、Conv 支持矩阵/诊断测试与
  Scatter 调研笔记同步进 SDK 快照。
- 事实口径（本轮强制）：
  - **ULP Phase 1 仅为 host 仿真/设计与可行性，不是设备验证**；严格 ULP 口径决策（Path A/C）
    **仍待用户确认、未定**，不得写成已定。
  - Conv/Scatter 仅主机/离线调研与主机测试：**Scatter 未实现、未设备验证**；Conv 支持矩阵为文档 + 主机诊断测试。
  - 未集成 ULP Phase 2 报告、ULP 审计笔记、LN lowering、int8 keepdims；**未改生产 lowering/默认行为/guard/阈值/验收口径**。
  - 未触设备/adb/su/NPU；未 push；不得写 device proven。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_ulp_accum_sim.py` | 3431 | `6da46efb7116be49` |
| `tools/xmnpu_ulp_phase1_mobilenet.py` | 3799 | `609e7e072fa1129d` |
| `tools/test_xmnpu_ulp_accum_sim.py` | 692 | `766d89a3c42ff012` |
| `tools/test_xmnpu_ulp_phase1_mobilenet.py` | 669 | `af3a25f588b9644c` |
| `tools/test_xmnpu_convgen_phase2_combos.py` | 1733 | `09388bd7e98e50e3` |
| `tools/test_xmnpu_p1_conv_diagnostics.py` | 5323 | `531fbd0045649f46` |
| `notes/xmnpu-p4-ulp-fix.md` | 7357 | `5fb458e9270b58a9` |
| `notes/xmnpu-p1-conv-general-support-matrix.md` | 6983 | `6405584a92462737` |
| `notes/xmnpu-p1-scatter-survey.md` | 18606 | `b9f8d390fcf9a4c4` |
| `notes/xmnpu-toolchain-status.md`（顶部最新增补 + 追 §112） | 273989 | `e6d9f80c002f4d93` |
| `notes/xmnpu-v1-acceptance.md`（Round 59 校准 + §0 条目 + 文末段） | 117139 | `2a2c5bebcc7e9f35` |
| `notes/xmnpu-p3-sdk-sync-20261225-r59.md`（本记录） | — | — |

- 同步文件数：**12 个** = 工具 6 个（新增）+ notes 4 篇新增（`xmnpu-p4-ulp-fix.md`、
  `xmnpu-p1-conv-general-support-matrix.md`、`xmnpu-p1-scatter-survey.md`、本记录）+ 2 篇修改
  （`xmnpu-toolchain-status.md`、`xmnpu-v1-acceptance.md`）；无生产代码改动。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md`
  为手工维护的交付说明，已按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/日志（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r59`；
  worktree 内 ignored 的 `tools/npu/out/` 仅含运行 QA 用的只读软链，未入库）。
- `tools/` 下不存在改动过的生产 `.py`（仅 6 个新增 ULP/诊断测试与仿真工具）；`sdk/xmnpu/tools/` 同步同 6 个文件。

## 2. 本轮同步计数

| 项 | 同步前（Round 58） | 终版 |
|---|---:|---:|
| `tools/` 顶层 `.py` 数 | 256 | **262** |
| `notes/` 中 `.md` 数 | 318 | **322** |
| `notes/` 中文件数 | 321 | **325** |
| `sdk/xmnpu/tools/` 中顶层 `.py` 数 | 256 | **262** |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 318 | **322** |
| `sdk/xmnpu/notes/` 中文件数 | 321 | **325** |
| `sdk/xmnpu/` 总文件数（本 worktree 磁盘 rglob） | 720 | **730** |
| `sdk/xmnpu/` 总字节（本 worktree 磁盘 rglob） | 18,931,931 | **18,999,807** |
| `sdk/xmnpu/` 总文件数（主仓磁盘口径，含未入库 `sdk/xmnpu/artifacts`） | 1,452（2026-12-25 15:26 主仓实测） | **1,462**（1,452+10） |
| `sdk/xmnpu/` 总字节（同上口径） | 297,345,294（2026-12-25 15:26 主仓实测） | **297,413,170**（297,345,294 + worktree 增量 67,876） |

说明：
- 计数为 worktree 实测（`python3` rglob + `stat().st_size` 求和）；tools +6、notes 新增 4 篇 `.md`（3 篇专题 + 本记录）；
  未新增二进制/模型资产。
- “主仓磁盘口径”按 Round 56–58 同法给出：先于 2026-12-25 15:26 在主仓实测当前磁盘基数
  **1,452 文件 / 297,345,294 B**（含主仓未入库 `sdk/xmnpu/artifacts`；相对 HEAD 跟踪的 720 文件 / 18,931,931 B
  的差额即未入库/忽略文件），再加本轮 `sdk/xmnpu` worktree 增量（+10 文件 / +67,876 B）。
  本轮对 `sdk/xmnpu` 目录的变更即上述 12 个文件（合并后落在主仓工作树；主仓其他目录不计入 sdk 磁盘口径），
  合并后以同法复核并记录于 toolchain §112。
- 与 Round 58 文档所记主仓字节 297,345,909 相差 615 B：系主仓未入库 `sdk/xmnpu/artifacts` 变动，
  本轮以合并前 15:26 实测 297,345,294 B 为基数（实测，非预计）。

## 3. 验证证据（主机/离线，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r59`）

- **ULP 主机仿真**（默认 5 seeds）：`tools/xmnpu_ulp_accum_sim.py --json` → aggregate
  `max_current_vs_ref=94`、`max_fused_vs_ref=1`、`max_bias_effect=95`（逐 seed current 15/94/13/4/1，fused 0/1/0/0/0）；
  `tools/xmnpu_ulp_phase1_mobilenet.py --json` → aggregate `current_max=1024`、`fused_max=0`
  （逐 seed current 64/16/16/64/1024，fused 全 0）。两测试脚本 PASS（RC=0）。
- **Conv 诊断**：`test_xmnpu_p1_conv_diagnostics.py` **6/6 PASS**（rank3/rank5/N=2 → `E_LOWERING`；f32/f64 → `E_DTYPE`；
  direct f64 → `E_LOWERING`）；`test_xmnpu_convgen_phase2_combos.py` **1/1 PASS**
  （`group_nonsquare_asym_dilation`，max_ulp=0）；`test_xmnpu_convgen.py` **43/43 PASS**。
- **全量主机回归（与基线比较）**：`test_xmnpu_ir.py` 36/36、`test_xmnpu_lowering.py` 291/291、`test_xmnpu_passes.py` 35/35、
  `test_xmnpu_guard.py` 209/209、`test_xmnpu_preflight.py` 65/65、`test_xmnpu_runner_preflight.py` 14/14、
  `test_xmnpu_frame_manifest.py` 13/13、`tools/xmnpu_conv_ops.py --check-tpl` 17/17（`template selftest: ok=17 bad=0`）、
  `test_xmnpu_tilegen.py` 190/190、`artifacts/xmnpu/qa/run_local_tests.py` 26/26；全部 RC=0；py_compile 6 个新增 `.py` 通过。
- **QA 说明**：首跑 25/26，仅 `fsr402_p0` 报缺 `tools/npu/out/xmnpu_kgraph_run`（worktree 未构建的 gitignored 二进制）；
  在 worktree 建 ignored `tools/npu/out/` 并只读软链主仓 `xmnpu_kgraph_run`/`xmnpu_elf_run`/`xmnpu_kgraph_run_tma` 后重跑
  **26/26 PASS**；未提交任何二进制，非代码回归。
- 日志：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r59/regress_r59.log`、`.tmp_r59/logs/`。
- 限制：仅主机/离线；未触设备/ADB/NPU；不得写 device proven；ULP 严格口径 Path A/C 待用户确认；Scatter 未实现。

## 4. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r59"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r59"; mkdir -p "$TMPDIR"
PY=tools/mlvenv/bin/python
"$PY" -m py_compile tools/xmnpu_ulp_accum_sim.py tools/xmnpu_ulp_phase1_mobilenet.py tools/test_xmnpu_ulp_accum_sim.py tools/test_xmnpu_ulp_phase1_mobilenet.py tools/test_xmnpu_convgen_phase2_combos.py tools/test_xmnpu_p1_conv_diagnostics.py
"$PY" tools/xmnpu_ulp_accum_sim.py --json
"$PY" tools/xmnpu_ulp_phase1_mobilenet.py --json
"$PY" tools/test_xmnpu_ulp_accum_sim.py
"$PY" tools/test_xmnpu_ulp_phase1_mobilenet.py
"$PY" tools/test_xmnpu_convgen_phase2_combos.py
"$PY" tools/test_xmnpu_convgen.py
"$PY" tools/test_xmnpu_p1_conv_diagnostics.py
"$PY" tools/test_xmnpu_ir.py
"$PY" tools/test_xmnpu_lowering.py
"$PY" tools/test_xmnpu_passes.py
"$PY" tools/test_xmnpu_guard.py
"$PY" tools/test_xmnpu_preflight.py
"$PY" tools/test_xmnpu_runner_preflight.py
"$PY" tools/test_xmnpu_frame_manifest.py
"$PY" tools/test_xmnpu_tilegen.py
"$PY" tools/xmnpu_conv_ops.py --check-tpl
"$PY" artifacts/xmnpu/qa/run_local_tests.py
```
