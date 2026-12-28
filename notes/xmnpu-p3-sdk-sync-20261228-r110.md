# R110：Q18 LayerNorm NCL1d + P3 preflight budget=0 + 契约测试 + P4 矩阵/设备审计/性能协议+工具 批次集成与 SDK/文档同步（2026-12-28，ice/batch-r110）

> 日期 2026-12-28；分支 `ice/batch-r110`；工作树 `/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r110`（基于 main `532a825` = Round 109 同步提交）；TMPDIR `/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/_tmp`（/vol1）；**仅主机/离线（无设备/adb/su/NPU）**；不改 guard/preflight/ELF/阈值/默认行为/内核库/plan ABI/模型注册表结论（除 Q19 对 preflight budget=0 语义对齐 runner 的既有分支改动）；不 push。

## 1. 背景与集成

- Round 110 按指令顺序将 7 个单提交分支 cherry-pick 到 `ice/batch-r110`（基线 `532a825`），保留 main Round109 全部内容与各分支原意。
- cherry-pick 链（新→旧，`ice/batch-r110`）：
  - `dd544fa` ← `66018fa` `qwen/v1-perf-ab-tool`（Q23，host-only perf A/B 报告工具）
  - `3cea7da` ← `83c9905` `qwen/v1-perf-protocol`（Q22，性能 A/B 协议笔记）
  - `35ae838` ← `ab50f39` `qwen/device-verify-audit`（Q21，host-only 设备可验证性审计）
  - `d77bbc3` ← `c9c55c7` `qwen/v1-release-matrix`（Q20，发布矩阵）
  - `9697c0b` ← `2da7ef1` `parent/p3-contract-tests`（P3 契约测试；与 Q19 有冲突，见 §2）
  - `88e6f80` ← `bc4cbfc` `qwen/preflight-budget-zero`（Q19，preflight fd budget 0 语义）
  - `adcc5a8` ← `aec83ec` `qwen/layernorm-ncl1d`（Q18，rank-3 NCL LayerNorm 主机 lowering）

## 2. 冲突与处理

- 仅 `tools/test_xmnpu_runner_preflight.py` 在 cherry-pick P3（`2da7ef1`）时与 Q19（`88e6f80`）内容冲突：Q19 新增 `test_reuse_fd_budget_zero_means_unset` / `test_reuse_fd_budget_invalid_values` / `test_preflight_reuse_fd_budget_zero_ok` / `test_preflight_reuse_fd_budget_negative_rejected`（0 语义=未设置，走 rlimit/默认回退；负值拒绝）；P3 新增 `_runner_source_compact` / `test_runner_source_budget_contract` / `test_budget_formula_boundaries` / `test_preflight_uses_split_segments_for_budget`。**合并策略：两侧测试全部保留**，仅去除冲突标记；未改生产代码语义/阈值/默认行为。
- 无其它冲突；未丢弃属性或限制。

## 3. 本轮纳入内容（按源提交）

- **Q18 `adcc5a8`（rank-3 NCL `[N,C,L]` LayerNormalization 主机 lowering，Stage A）**：`tools/xmnpu_onnx_importer.py` 将 LayerNormalization 分解归约轴改为 `range(axis, rank)` 全部尾轴（ONNX reference 按 `col_number=prod(shape[axis:])`），并校验 stash_type/epsilon/Scale/B dtype 与可广播性，fail-closed；`tools/xmnpu_lowering.py` 新增 ncl1d 广播物化（`_ncl1d_broadcast`/`_ncl1d_const_bias_buf`，copy2d 无 stride-0 TMA）、elementwise/Sqrt/Div 的 ncl1d 上下文、rank-3 `(C,L)->[N,1,1]` 两段归约、Identity 透传 ncl1d 标记；`tools/xmnpu_ops.py` 修复 `_reduce_flat_rows` D==1 分支 copy2d dst_row 步长（outer→1，消除 L=1 reduce 散射损坏）；新增 `tools/test_xmnpu_onnx_layernorm_ncl1d.py`（82 检查，独立 numpy fp64 参考 + ONNX Runtime 双参考）。保持 NLC/rank-4/rank-2 既有行为不变；动态 shape/非 f16/其它 axis 等明确 fail-closed。**无新 kernel/ELF/runtime/plan ABI；仅主机/离线，未真机验证。**
- **Q19 `88e6f80`（preflight fd budget 0 语义对齐 runner）**：`tools/xmnpu_runner_preflight.py` 将 `reuse_fd_budget<=0` 视为“未设置”（与 runner `if (args.reuse_fd_budget > 0)` 对齐），走 rlimit/默认 32704 回退；负值视为配置错误（`fd_budget.invalid`）。`tools/test_xmnpu_runner_preflight.py` 增补 4 项用例。**不改阈值/guard/plan ABI/默认行为。**
- **P3 `9697c0b`（runner 预检/分段契约主机测试补强）**：新增/更新 `tools/test_xmnpu_runner_preflight.py`（源码 budget 公式/常量契约、边界、按 split segments 估算）、`tools/test_xmnpu_kgraph_runner_lifecycle.py`（空格 TMPDIR out-list fixture 修复）、`tools/test_xmnpu_kgraph_bundle.py`（缺 mnist 时显式 SKIP sections 8-12，不伪造 PASS）、新增 `tools/test_xmnpu_p3_split_contract.py`（compile/guard/preflight/e2e split 阈值联动，16 项）；新增 `notes/xmnpu-p3-split-contracts.md`。阈值语义不变：>4096 触发、`--split-nodes 3000`、`PLAN_LARGE_INSTANTIATE` 仍为 4096+ 非阻塞不可豁免 WARN。**无生产代码改动。**
- **Q20 `d77bbc3`（发布验收证据矩阵，只读审计）**：新增 `notes/xmnpu-v1-release-matrix.md`（roadmap §0 逐条、Gate M0–M4、冲突口径与未验证项）。矩阵为 2026-12-28 基于 `243a8f7`（R109 前）HEAD 的只读盘点；**本 R110 集成时点为 `532a825`+本批 7 提交（代码/笔记集成，无新设备证据）**，原审计结论保持不变，不伪造更新。
- **Q21 `35ae838`（host-only 设备可验证性审计）**：新增 `notes/xmnpu-host-only-device-verify-audit.md`（分支需真机验证的风险点/缺口、最小验证顺序与阻塞条件）。只读审计，不触设备。
- **Q22 `3cea7da`（性能 A/B 协议设计稿）**：新增 `notes/xmnpu-v1-perf-ab-protocol.md`（验收 3 PARTIAL 缺口与可执行 A/B 方案，**未执行**）。
- **Q23 `dd544fa`（host-only 性能 A/B 报告工具）**：新增 `tools/xmnpu_perf_ab.py`、`tools/test_xmnpu_perf_ab.py`（17/17）、`notes/xmnpu-perf-ab-tool.md`。离线报告生成/对比工具，**未上设备执行，不宣称实测性能结论**。

## 4. 本地适配（非上游语义变更）

- `tools/test_xmnpu_onnx_ncl1d_bcast.py` / `tools/test_xmnpu_onnx_ncl1d_maxmin.py`：Q18 为 LayerNorm NCL1d 支持 rank-1 `[L]` 位置偏置广播后，原“`C==L` 时 rank-1 按歧义 C 拒绝”的 2 条负例不再成立（当 `C_out!=L` 时该 rank-1 按 `[L]` 被接受）。将这 2 条负例改为“rank-1 `[L]` 位置偏置被接受（Q18）”正向断言；保留 `C!=L` 的 rank-1 fail-closed 用例与其它负例不变。该调整与 Q18 设计意图一致（见 `notes/xmnpu-p1-layernorm-ncl1d.md` / lowering `_ncl1d_broadcast`）；主机回归通过（见 §5）。

## 5. 测试与回归（主机/离线）

- 环境：`/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python`；`TMPDIR=/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/_tmp`。模型/产物夹具通过**只读临时 symlink** 指向主仓 `models/prepared`、`models/golden`、`artifacts`、`tools/fsr4/tests`、`tools/npu/out/xmnpu_kgraph_run` 等（含 `artifacts/xmnpu/kernels/*`、`artifacts/xmnpu/tileir`、`artifacts/mac-analysis/kernels/*` 以满足 lowering/bundle/QA 夹具），跑后清理 symlink 并恢复 `models/golden/.gitkeep`；未复制大文件入库。
- 指定/关键测试（实跑）：
  - `artifacts/xmnpu/qa/run_local_tests.py` → **26/26 PASS, total 36.1s, FAILS: []**（最终正式运行）
  - `tools/test_xmnpu_runner_preflight.py` → **21 PASS**（含 0 语义 4 项 + 源码预算契约/边界/split-segments；实际用例数 21，超过要求的 18）
  - `tools/test_xmnpu_p3_autosplit.py` → **16/16 OK**（首次因缺 `asm_param.elf` 夹具 ERROR，补只读 symlink 后通过；后清理）
  - P3 契约（按 `notes/xmnpu-p3-split-contracts.md`）：`test_xmnpu_runner_preflight.py` 21 PASS；`test_xmnpu_kgraph_runner_lifecycle.py` 4/4 PASS；`test_xmnpu_kgraph_bundle.py` 53 passed, 0 failed（mnist fixture 存在时）；`test_xmnpu_p3_split_contract.py` 16/16 PASS；`test_xmnpu_p3_autosplit.py` 16 OK；`python -m unittest -q tools/test_xmnpu_guard.py -k TestLargePlanAdvisory` 4/4 OK
  - Q18 LayerNorm：`tools/test_xmnpu_onnx_layernorm_ncl1d.py` → **82/82 PASS**；回归 `conv1d` 13/0、`bn1d` 41/0、`gap1d` 111/0、`conv1d_batch` 19/0、`ncl1d_act` 23/0、`ncl1d_bcast` 35/0（含 Q18 适配后）、`ncl1d_bcast_pos` 40/0、`ncl1d_maxmin` 80/0（含 Q18 适配后）、`ncl1d_resize` 36/0、`ncl1d_softmax` 25/0、`ncl1d_softmax_axis2` 32/0
  - `tools/test_xmnpu_perf_ab.py` → **17/17 OK**
  - 相关回归：`tools/test_xmnpu_lowering.py` **311 passed, 0 failed**（首次 301/10 败因为 worktree 缺 `artifacts/mac-analysis/kernels/*`/tileir 夹具导致 tileir fallback，补只读 symlink 后全过；主仓同基线亦 311/0）；`tools/test_xmnpu_ir.py` **36/36 passed**
- 全部为主机/离线；**未触设备/adb/su/NPU**。

## 6. 文档/SDK 同步与计数

- 新增本记录 `notes/xmnpu-p3-sdk-sync-20261228-r110.md`（根 + `sdk/xmnpu/` 镜像）。
- 更新根 `README.md`（Round 110 节）、`notes/xmnpu-toolchain-status.md`（§164）、`notes/xmnpu-v1-acceptance.md`（顶部 Round110 注，事实性；不改验收口径）、`notes/xmnpu-p4-doc-count-tool.md`（实测快照日期/计数刷新）；SDK 镜像同步对应 `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/xmnpu/notes/*`。
- 根↔SDK 镜像（字节一致，`cmp`）：Q18/Q19/P3/Q23 变更的 tools（`xmnpu_lowering.py`、`xmnpu_onnx_importer.py`、`xmnpu_ops.py`、`xmnpu_runner_preflight.py`、`test_xmnpu_runner_preflight.py`、`test_xmnpu_kgraph_bundle.py`、`test_xmnpu_kgraph_runner_lifecycle.py`、`test_xmnpu_onnx_layernorm_ncl1d.py`、`test_xmnpu_p3_split_contract.py`、`xmnpu_perf_ab.py`、`test_xmnpu_perf_ab.py`）及 `test_xmnpu_onnx_ncl1d_bcast.py`/`test_xmnpu_onnx_ncl1d_maxmin.py`（Q18 适配），以及 7 条源笔记 + 本记录。未同步 artifacts/模型/大文件。
- 计数（`tools/xmnpu_doc_counts.py --json`，worktree 实测）：`tools_top_level_py=323`（+4：`test_xmnpu_onnx_layernorm_ncl1d.py`、`test_xmnpu_p3_split_contract.py`、`test_xmnpu_perf_ab.py`、`xmnpu_perf_ab.py`）、`notes_md=426`、`notes_top_level_files=429`；`sdk_xmnpu.tracked count=881 file_bytes=22060033`、`sdk_xmnpu.disk count=893 file_bytes=22206511`、`sdk_xmnpu.du du_bytes=22250851`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径；commit 后以 main 实测为准）。

## 7. 限制与遗留

- **仅主机/离线**：未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。Q18/Q19/P3 契约为主机 lowering/测试/语义对齐；Q20/Q21/Q22 为只读审计/协议笔记（Q20 基于 243a8f7/R109 前审计口径，集成时点 532a825+本批）；Q23 为离线报告工具，未实测性能。
- **行为边界**：Q18 仅 rank-3 NCL f16 静态 LayerNormalization（axis=1/尾轴归约）+ rank-1 `[L]` 位置偏置广播支持；Q19 仅对齐 preflight budget=0 语义；无新 kernel/ELF/runtime/plan ABI/guard/阈值变更。
- **测试适配**：2 条 bcast/maxmin 负例因 Q18 扩展 rank-1 `[L]` 支持而改为正向断言（§4），属预期语义变化，非放宽验收。
- **验收口径不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。
