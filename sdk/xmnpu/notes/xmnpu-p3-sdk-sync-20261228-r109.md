# Round 109：Q16/Q17 NCL1d maxmin+softmax(axis=2) + P2 codegen/row_fallback/TMA evidence + P3 runner audit 批次集成与 SDK/文档同步（2026-12-28，ice/batch-r109）

> 日期 2026-12-28；分支 `ice/batch-r109`；工作树 `/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r109`（分支 `ice/batch-r109`，从 main 创建）；基线 main `243a8f7`（“AGENTS：子代理优先 ice/beam、尽量不用 ds；补充 Qwen 200K 输出上限”，工作区干净）；TMPDIR `/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/_tmp`（/vol1，避免根分区不足）；**仅主机/离线（无设备/adb/su/NPU）**；不改 guard/preflight/ELF/阈值/默认行为/内核库/plan ABI/模型注册表结论；不 push。

## 1. 背景与集成

- Round 109 按指令顺序 cherry-pick 7 个提交到 `ice/batch-r109`（基线 `243a8f7`），无冲突、无内容取舍冲突（保留 main 既有全部内容与新增内容）。
- cherry-pick 链（新→旧，均在 `ice/batch-r109`）：
  - `25a3872` `notes: 补充 P3 runner 常驻/异步流水离线审计`（源 `86d3f3f`，ice/p3-runner-audit）
  - `1913df8` `P2 TMA字段证据：补充AINR样本审计仍不可审计`（源 `6d1d8e6`，ice/p2-tma-fields）
  - `3b5965b` `P2 TMA字段证据审计：B box8仍阻塞`（源 `f77b802`，ice/p2-tma-fields）
  - `7243d2a` `补充P2 row_fallback GC离线闭环证据与一致性检查`（源 `bb0a55b`，ice/p2-rowfallback；父 9e941e4）
  - `da680a5` `笔记：P2 代码生成能力审计与离线下一步收敛`（源 `9e941e4`，ice/p2-codegen-audit）
  - `748711b` `Q17：rank-3 NCL Softmax axis=2（长度轴 L）主机 lowering`（源 `4ca4125`，qwen/softmax-ncl-axis2）
  - `a0135b8` `P1 Q16: rank-3 NCL 逐点 Max/Min 覆盖验证（无 lowering 代码改动）+ 80 项测试与笔记`（源 `9b79ceb`，qwen/maxmin-ncl1d）
- 代码/测试/笔记 diff vs `243a8f7`：**12 files +2289/-26**（`tools/xmnpu_lowering.py` +118/-26、`tools/test_xmnpu_onnx_ncl1d_maxmin.py` 633 行新建、`tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py` 464 行新建、`tools/test_xmnpu_onnx_ncl1d_softmax.py` +35/-0、`tools/check_xmnpu_p2_tma_field_evidence.py` 132 行新建、`tools/test_xmnpu_p2_rowfallback_gc_evidence.py` 210 行新建、`notes/xmnpu-p1-ncl1d-maxmin.md` 137 行、`notes/xmnpu-p1-ncl1d-softmax-axis2.md` 87 行、`notes/xmnpu-p2-codegen-audit.md` 79 行、`notes/xmnpu-p2-rowfallback-closure.md` 120 行、`notes/xmnpu-p2-tma-field-evidence.md` 159 行、`notes/xmnpu-p3-runner-audit.md` 141 行）。无 ELF/内核库/plan ABI/guard/preflight/阈值/默认行为改动。

## 2. 本轮纳入内容（按源提交）

### 2.1 Q16 rank-3 NCL 逐点 Max/Min 覆盖验证（`a0135b8`，源 9b79ceb）

- 结论：rank-3 NCL `[N,C,L]` f16 逐点 Max/Min 已由既有通用 `_lower_elementwise` 路径完整覆盖，**本提交无 lowering 代码改动**（`ELEMENTWISE` 已含 Max/Min；arity/ncl1d_ctx/Stage B/C 常量广播/动态 operand 校验/左折叠二元 tile 发射与 op 无关）。
- 新增 `tools/test_xmnpu_onnx_ncl1d_maxmin.py`（**80/80 PASS**，全用例最大误差 numpy=0.010704 / onnx=0.010702，ATOL=2e-2）：覆盖同 shape 动态 NCL operand、标量常量、`[C,1]`/`[1,C,1]`/`[C,L]`/`[1,C,L]`/`[1,1,L]`/`[N,C,1]`（N>1）常量广播、variadic 3 输入、Conv1d→Max/Min→Relu/Add/BN1d 链、非对齐 C padding 零填充（`pad_absmax=0.0`）、负例 fail-closed（rank-4 NCHW Max、dtype、动态 shape、形状不兼容等）与 rank-4/rank-3 NLC/rank-2 回归。
- 笔记 `notes/xmnpu-p1-ncl1d-maxmin.md`。限制：仅主机/离线 Stage A interpret 对拍，**未真机验证，不得写 device proven**。

### 2.2 Q17 rank-3 NCL Softmax axis=2（长度轴 L）主机 lowering（`748711b`，源 4ca4125）

- `tools/xmnpu_lowering.py`：`Softmax` rank-3 NCL 输入 `[N,C,L]`（物理 `NHWC [N,1,L,Cp]`）支持 `axis=2`（长度轴 L，负轴 `-1` 等价）：三步物化-归约-写回（per-(n,c) `copy2d` 跨步收集到连续 scratch `[N*C, cpL]` → `softmax_f16(rows=N*C, cols=L, cp=cpL)` 数值稳定 max-shift+exp clamp → per-(n,c) `copy2d` 跨步写回 physical `[N,1,L,Cp]`，`out_bytes=N*L*Cp*2` 保证完整输出缓冲）；新增 `_lower_softmax_ncl_axis2`；NCL 分支 `axis==2` 分派，`axis==1`（C）既有路径不变；`_copy2d` 新增可选 `out_bytes`（既有 plan 属性，零初始化输出），**未新增 kernel/ELF/plan ABI**。
- fail-closed：`axis=0`（N）跨 batch 无 strided-batch 原语 → `E_LOWERING`；越界 axis → `E_ATTR_VALUE`/`E_LOWERING`；超限 `rows=N*C>60000`/`cols=L>65535`/`Cp>65535`/`rows>32768`（防节点爆炸）→ `E_LOWERING`；NLC rank-3 `axis=2`（末轴 C）语义不变；rank-2/4/5 路径不变。
- 测试：新增 `tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py` **32/32 PASS**（max err 0.001510，ATOL=2e-2；对齐/非对齐 C、L 奇偶、N=1/2、axis=-1、极端值、Conv1d→Softmax axis=2、负例）；`tools/test_xmnpu_onnx_ncl1d_softmax.py` 更新 **25/25 PASS**（含 axis=2 正例与原 axis=1 回归）。笔记 `notes/xmnpu-p1-ncl1d-softmax-axis2.md`。限制：仅主机/离线，**未真机验证，不得写 device proven**。

### 2.3 P2 代码生成能力审计（`da680a5`，源 9e941e4）

- 新增 `notes/xmnpu-p2-codegen-audit.md`（79 行，离线读码/读笔记审计）：梳理 TileIR/row_fallback/TileGen/alu_loop_v1/tma_loop_v1(冻结)/convgen/reduce_anyd_v1/guard 准入的能力矩阵（代码入口、真机证据、缺口）与 Gate M2 差距、3–5 个离线下一步。**纯笔记，无代码/行为变更。**

### 2.4 P2 row_fallback GC 离线闭环证据与一致性检查（`7243d2a`，源 bb0a55b）

- 新增 `tools/test_xmnpu_p2_rowfallback_gc_evidence.py`（**PASS 3 cases, 0 failures**）：离线复算 row_fallback GC wrapper（scalar/rowparam/f16→u8 rowparam 3 变体）的 row subbuf offset/size/serial dep 结构，与 `notes/xmnpu-guard.md`/`tools/xmnpu_guard.py` 精确 SHA 登记一致；不生成 ELF、不触设备。
- 新增 `notes/xmnpu-p2-rowfallback-closure.md`（120 行）：记录证据映射与“GC wrapper 本体 device NOT RUN/证据映射 only”现状。**纯离线证据/测试，无代码行为变更。**

### 2.5 P2 TMA 字段证据审计 + AINR 样本审计（`3b5965b`/`1913df8`，源 f77b802/6d1d8e6）

- 新增 `tools/check_xmnpu_p2_tma_field_evidence.py`（离线检查器）：核对 TMA 字段证据/runner builder-only 事实/AB2a plan/ELF sha 与源码锚点；输出 JSON（`ok=true, required_sources=16, ab2a_elf_sha256=7cca64e1..., ab2a_plan_sha256=ac50c5c5..., runner_has_tma_desc_builder_only=true, f00_f10_semantics_decoded=false, b_box8_derivable_from_repo_evidence=false, ab2b_blocked=true`）。
- 新增 `notes/xmnpu-p2-tma-field-evidence.md`（159 行）：TMA 字段证据审计与 AB2b blocker（B box8 无 3-descriptor 样本证据、f00/f10 未解码、runner 仅 builder 形状）；AINR 样本审计仍不可审计。**纯离线证据/笔记，无代码行为变更。**

### 2.6 P3 runner 常驻/异步流水离线审计（`25a3872`，源 86d3f3f）

- 新增 `notes/xmnpu-p3-runner-audit.md`（141 行，离线审计）：梳理 runner R2/R1/R1c/cache-flush 能力与缺口、SIGSEGV/异常/性能根因证据链（已证/推测分离）、最小离线改进入口与单窗设备验证前置条件；设备结果均为既有笔记复述，**不代表本轮真机复测**。**纯笔记，无代码行为变更。**

## 3. 测试与回归（主机/离线，全部 RC=0）

- 环境：`/tmp/xmnpu_ice_batch_r109`，`TMPDIR=/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/_tmp`，`tools/mlvenv/bin/python`（symlink 到主仓 mlvenv）；模型/产物夹具通过**只读临时 symlink** 指向主仓 `models/prepared`/`models/golden`、`artifacts/*`、`tools/fsr4/tests`、`tools/npu/out/xmnpu_kgraph_run`（跑后清理 symlink/恢复 `models/golden/.gitkeep`，未改仓库夹具/大文件）。
- 指定测试：
  - `tools/test_xmnpu_onnx_ncl1d_maxmin.py` → **80 passed, 0 failed**（max err numpy=0.010704 / onnx=0.010702）
  - `tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py` → **32 passed, 0 failed**（max err 0.001510）
  - `tools/test_xmnpu_onnx_ncl1d_softmax.py` → **25 passed, 0 failed**
  - `tools/test_xmnpu_lowering.py` → **311 passed, 0 failed**（`SUMMARY 311 passed, 0 failed`）
  - `tools/test_xmnpu_ir.py` → **36/36 passed**（2.18s；prepared models 22/23 fails `tinyyolov3` E_UNSUPPORTED_OP 为既有预期）
  - `tools/test_xmnpu_p2_rowfallback_gc_evidence.py` → **PASS 3 cases, 0 failures**
  - `tools/check_xmnpu_p2_tma_field_evidence.py` → `ok=true, required_sources=16, ab2a_elf_sha256=7cca64e1..., ab2a_plan_sha256=ac50c5c5..., runner_has_tma_desc_builder_only=true, f00_f10_semantics_decoded=false, b_box8_derivable_from_repo_evidence=false, ab2b_blocked=true`
  - `artifacts/xmnpu/qa/run_local_tests.py`（临时只读 symlink `run_local_tests.py`/`run_device_smoke.sh` + 夹具；跑后清理）→ **26/26 PASS, total 36.5s, FAILS: []**（首次因 worktree 缺 fsr4/quantraw/conv_raw/runner 夹具为 13/26，补只读 symlink 后失败子集 4/4 PASS，最终全量 26/26）
- 相关回归：`tools/test_xmnpu_onnx_conv1d.py` 13/0；`tools/test_xmnpu_onnx_conv1d_batch.py` 19/0；`tools/test_xmnpu_onnx_ncl1d_act.py` 23/0；`tools/test_xmnpu_onnx_transpose_ncl1d.py` 78/0（MAX_ERR=0.017662）。

## 4. 文档/SDK 同步

- 新增本同步记录 `notes/xmnpu-p3-sdk-sync-20261228-r109.md`（根 + `sdk/xmnpu/` 镜像）。
- 更新根 `README.md`（Round 109 节）、`notes/xmnpu-toolchain-status.md`（§163）、`notes/xmnpu-v1-acceptance.md`（顶部 Round109 注）、`notes/xmnpu-p4-doc-count-tool.md`（实测快照日期/计数刷新）；SDK 镜像同步 `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/xmnpu/notes/xmnpu-toolchain-status.md`、`sdk/xmnpu/notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/notes/xmnpu-p4-doc-count-tool.md`。
- 根↔SDK 镜像（逐文件字节一致，`cmp`）：`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_maxmin.py`、`tools/test_xmnpu_onnx_ncl1d_softmax.py`、`tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py`、`tools/check_xmnpu_p2_tma_field_evidence.py`、`tools/test_xmnpu_p2_rowfallback_gc_evidence.py`、`notes/xmnpu-p1-ncl1d-maxmin.md`、`notes/xmnpu-p1-ncl1d-softmax-axis2.md`、`notes/xmnpu-p2-codegen-audit.md`、`notes/xmnpu-p2-rowfallback-closure.md`、`notes/xmnpu-p2-tma-field-evidence.md`、`notes/xmnpu-p3-runner-audit.md`、本同步记录。未同步 artifacts 大文件/模型/产物。

## 5. 计数（`tools/xmnpu_doc_counts.py --json`）

- worktree 实测（`/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r109`，提交后实测（amend 前同口径））：`tools_top_level_py=319`，`notes_md=418`，`notes_top_level_files=421`，`sdk_xmnpu.tracked={count:881,file_bytes:22017791}`，`sdk_xmnpu.disk={count:881,file_bytes:22017791}`，`sdk_xmnpu.du={du_bytes:22061459}`（worktree 检出仅 tracked 文件，故 tracked==disk）。
- 相对 Round 108 基线（tools 315 / notes 410 / notes files 413 / sdk tracked 870）：tools +4（`test_xmnpu_onnx_ncl1d_maxmin.py`、`test_xmnpu_onnx_ncl1d_softmax_axis2.py`、`check_xmnpu_p2_tma_field_evidence.py`、`test_xmnpu_p2_rowfallback_gc_evidence.py`），notes md +8（418-410；6 源笔记 + 本同步记录 + 1 条目增量 = 8），notes 顶层 files +8（421-413）；本次新增 sdk tracked 文件 11 个（4 tools + 7 notes）→ 预期 sdk tracked 881（870+11），需 commit 后复核（§6）。
- 注：本节为 commit 前 worktree 实测（文件已写入/镜像，尚未 git add）；§6 将记录 commit/ff 后最终 main 实测并校准。

## 6. 限制与遗留

- **仅主机/离线**：未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。Q16/Q17 为 Stage A 主机 lowering/interpret 覆盖（Q16 无代码改动），P2/P3 为离线证据/笔记/检查器，无新真机结论。
- **能力边界**：Q17 仅 rank-3 NCL、仅 axis=2/(-1)、仅 f16 静态；axis=0(N) fail-closed；无新 kernel/ELF/runtime/plan ABI。Q16 为既有 Max/Min NCL 路径覆盖验证。
- **P2/P3 结论保持既有**：TMA f00/f10 未解码、B box8 无 3-descriptor 证据（ab2b_blocked=true）；row_fallback GC wrapper 本体仍 device NOT RUN（仅离线结构一致性检查）；runner 审计为既有证据复述，非本轮真机复测。
- **主仓限制**：主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目` 存在与本任务无关的预存脏改/未跟踪项（`M tools/xmnpu_compile.py`、`M tools/xmnpu_lowering.py`、`?? .review_wt/ .tmp_qwen_ln/ .worktrees/` 含 `parent_p3_contracts`），本轮未触碰；因 ff-only 合并需要干净工作区，最终 ff 结果见报告（若受阻则停在分支并报告）。
- **验收口径不变**：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。

---

## 7. 2026-12-28 复核准注（Q26 审计复测；2026-12-28 追加，Q27 文档一致性修正）

- Q26 只读文档一致性审计（`qwen/v1-docs-consistency-audit` @ `7d76bf3`，基线 main `532a825`）在 `532a825` 时点复测 `tools/xmnpu_doc_counts.py --json`：`notes_md=418`、`notes_top_level_files=421`、`sdk_xmnpu.tracked count=881`，**与本记录 §5 计数一致**。
- 字节数复测：`sdk_xmnpu.tracked.file_bytes=22017762`、`sdk_xmnpu.du.du_bytes=22061430`，较 §5 原记录 `22017791`/`22061459` 各差 **29 B**（测量时点/夹具差异，不影响计数结论）。
- 处理：以当轮工具输出为准；§5 原数字保留不改。后续各轮计数以该轮同步记录与当轮 `tools/xmnpu_doc_counts.py` 实测为准（如当前 main `c648143` worktree 实测 `sdk_xmnpu.tracked count=893`、`file_bytes=22206472`）。
