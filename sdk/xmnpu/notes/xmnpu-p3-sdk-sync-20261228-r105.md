# Round 105：Q12 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceProd 主机 lowering 集成与 SDK/文档同步（2026-12-28，flash/integrate-r105）

> 日期 2026-12-28；分支 `flash/integrate-r105`；工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r105`；基线 main `93e4195`（Round 104 校准提交，保留 Round80–R104 全部内容）；源分支 `qwen/reduceprod-ncl1d @ f0c6223`（父 `8a6af50` = Q11 源提交，基线 `6e0a8f5` = Round 102 同步提交；单提交 `f0c6223`）；TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r105`；日志 `.tmp_flash_r105/logs`；**仅主机/离线（无设备/adb/su/NPU）**；不改验收口径/阈值/guard/preflight/默认行为/ELF/内核库/模型注册表结论；不 push。

## 1. 背景与集成

- Round 105 集成 Q12（P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceProd 主机 lowering）与文档/SDK 同步。源分支 `qwen/reduceprod-ncl1d` 基于 `8a6af50`（Q11 源提交），**不含 R104 集成同步提交**；本轮只 cherry-pick 源提交 `f0c6223`（lowering + Q12 新测试 + 旧测试更新 + 笔记更新），**不带 `6e0a8f5` 基线历史**。
- cherry-pick 与 R104 后文件有 **2 处内容冲突**（均为 R104 同步/集成在同一区域追加内容所致，非语义冲突）：`tools/xmnpu_lowering.py` 的 `LOWERING_OPS` 中 `ReduceProd` 行（取 Q12 版，且保留 R103/R104 `InstanceNormalization` 行的 rank-3 NCL 描述）；`notes/xmnpu-p1-ncl1d-reduce.md` 末尾（保留 Q12 新内容/footer 同时保留 R104 集成记录节）。解决后 `py_compile` 通过，`git cherry-pick --continue` → worktree 提交 `c82736e`。
- 集成后 diff vs `93e4195` 恰 **4 files +760/-42**：`tools/xmnpu_lowering.py` +8/-9（移除 `_lower_reduce` NCL 分支的 `mode == "prod"` fail-closed，诊断文案改 `for mean/sum/max/min/prod`，docstring 补 prod 按列独立说明，`LOWERING_OPS["ReduceProd"]` strategy 追加 `rank-3 NCL length axis {2} (keepdims 0/1)`）、`tools/test_xmnpu_onnx_reduce_ncl1d.py` +12/-3（旧负例 `ReduceProd` 改为断言 C 轴 `{1}` 仍拒绝）、新建 `tools/test_xmnpu_onnx_reduceprod_ncl1d.py` 679 行（171 项）、`notes/xmnpu-p1-ncl1d-reduce.md` +61/-30（Q12 笔记重写 + R104 记录保留）。`xmnpu_ir.py`、`xmnpu_onnx_importer.py`、reduce 原语 `xmnpu_ops.reduce`、模型注册表、内核库、ELF/ABI、guard/preflight、阈值、默认行为均未改；`LOWERING_OPS` 49、IR registry 87 不变。
- **R104/R103/R102 保留**：R104 Q11 rank-3 NCL 长度轴 ReduceMean/Sum/Max/Min（`tools/test_xmnpu_onnx_reduce_ncl1d.py` 仍 460/460）、R103 Q10 InstanceNormalization rank-3 NCL（1-D）（`tools/test_xmnpu_onnx_instancenorm1d.py` 45/45）、R102 动态 Gemm `transA=1`（`tools/test_xmnpu_onnx_gemm_transa_dynamic.py` 23/23 worst `max_err=0.006886`、`test_xmnpu_onnx_gemm_transa.py` 63/63）、R101 计数工具、ULP smoke 测试修复、R80–R104 文档/SDK 同步内容不变。
- **文档/SDK 同步**：新增本同步记录；更新根 `README.md`、`notes/xmnpu-toolchain-status.md` §159、`notes/xmnpu-v1-acceptance.md` 顶部 Round 105 注、`notes/xmnpu-p1-ncl1d-reduce.md` 集成记录、`notes/xmnpu-p4-doc-count-tool.md` 实测快照；SDK 镜像 `sdk/xmnpu/` 的 README、CHANGELOG、lowering、新测试、旧测试更新、笔记与状态/验收/计数笔记（字节一致，见 §6）。

## 2. 本轮改动

### 2.1 能力（`tools/xmnpu_lowering.py`，+8/-9；Stage A 主机 lowering）

- ONNX `ReduceProd`（opset 13–17 推理）rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）**长度轴** `axes=[2]` 或 `[-1]`、`keepdims=0/1`：f16 输出、f32 累乘、静态 shape、`N>=1`、`C>=1`、`L>=1`。
- **复用 `xmnpu_ops.reduce`**：`outer=N, D=L, inner=Cp`，与 Q11 Mean/Sum/Max/Min 及 rank-3 NCL GlobalMaxPool 同一原语/调用路径（`mode="prod"`）；`keepdims=1` 输出逻辑 `[N,C,1]`（ncl1d，物理 `[N,1,1,Cp]`，`ncl_logical_shape=(N,C,1)`、ready `_logical_override=(N,C,1,1)`）；`keepdims=0` 输出逻辑 `[N,C]` rank-2 NC（物理 `[N,Cp]`，IO 只读 `:C`，padding 通道不泄入结果/IO）。
- **padding 安全性（Q12 关键）**：`reduce_f16` 的 `_reduce_rows_inner`（`tools/xmnpu_ops.py:490`）按列独立归约，`output[o,c]` = 列 `c` 在 D=L 行上的乘积；padding 列 `C..Cp-1` 输入为零（pack 零填充），乘积为 0 只落在不暴露的 padding 输出列，有效通道 `:C` 只读有效输入列、不被 padding 污染。与通道轴 prod（归约 C，padding 零会乘入结果，要求 `C%16==0`）本质不同，后者保持既有行为。
- **实现**：Q11 的 `elif rank == 3 and r.get("ncl1d")` 分支保留，移除其中 `mode == "prod"` 的 fail-closed；`na != {2}` 诊断文案改 `for mean/sum/max/min/prod`；docstring NCL 条目补 prod 按列独立说明；`LOWERING_OPS["ReduceProd"]` strategy 文案追加 `rank-3 NCL length axis {2} (keepdims 0/1)`；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**；rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce、GlobalAveragePool/GlobalMaxPool、ReduceMean/Sum/Max/Min 不变。

### 2.2 测试与笔记

- 新增自包含测试 `tools/test_xmnpu_onnx_reduceprod_ncl1d.py`（679 行，**171/171 PASS**；独立显式 per-(n,c) 循环 numpy fp64 乘积参考，不依赖 ONNX Runtime；opset 13）：N=1/2、C=5/8/16/17（Cp 对齐/非对齐）、L=1/3/7/33、keepdims 0/1、`axes=[-1]` 等价；全零/负值/大值（f16 溢出 `300*300→inf`）/下溢（`0.001^33→0`）；BN1d(identity/随机仿射)→ReduceProd、Conv1d(k=1/一般)→ReduceProd→Relu、Conv1d→ReduceProd→Add rank-2 常量、BN1d→ReduceProd→Relu；IO 契约/channel_pad、padding 非污染断言；负例 9 项（C 轴 `{1}`/N 轴 `{0}`/多轴/全轴/非 f16/动态 shape/越界 axes/超限等，`ReduceProd` 不再是负例）。全用例最大误差 **0.0256348**（`bn_rand_prod_n2_c5_l33_kd1`，f16 舍入，非 bug；conv_add 0.000291377、conv_relu_prod 0.000357896、large_val 0、zero_prod 0.000469565）。
- 旧测试 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 更新（+12/-3）：`neg ReduceProd` 改为断言 C 轴 `{1}` 仍 fail-closed，长度轴正例移交 Q12 测试；Q11 其余 460 项保持通过。
- 设计笔记 `notes/xmnpu-p1-ncl1d-reduce.md` 更新（+61/-30）：Q11+Q12 合并为 rank-3 NCL 长度轴 ReduceMean/Sum/Max/Min/Prod 支持文档（含 padding 安全性论证、fail-closed 表、Q11/Q12 测试分节、回归、限制、复现）；本轮追加 Round 105 集成记录节。

### 2.3 未改项

- 未改 `tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`、`tools/xmnpu_ops.py`（reduce 原语）、模型注册表/队列、内核库、ELF/ABI、plan、guard/preflight/阈值/默认行为/QA/waiver；rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce、GlobalAveragePool/GlobalMaxPool、R104 Mean/Sum/Max/Min、R103 InstanceNorm1d、R102 动态 Gemm 行为不变。

## 3. 复审要点

- **复用而非复制**：ReduceProd 走 Q11 既有 `ncl1d` 分支与 `xops.reduce(..., "prod", outer=N, D=L, inner=Cp, dtype="f16")` 调用，`keepdims=1` 产出 `[N,1,1,Cp]`、`keepdims=0` 产出 `[N,Cp]`，未新增内核/ELF/plan ABI。
- **布局/padding 安全**：NCL 输入须为 ncl1d lifted rank-4 `[N,1,L,Cp]`；按列独立归约保证 padding 列只产生 padding 输出列，有效通道 `:C` 只读有效输入列；`keepdims=0` 时 IO 只读 `:C`，padding 不泄入；测试逐用例断言输出通道数 == C 与 padding 非污染。
- **既有路径保持**：rank-4 NCHW、rank-3 NLC、rank-2 NC 既有 Reduce 语义与 GAP/GMP 逐字节不变（lowering 311/311、IR 36/36、gmp1d 76/76、gap1d 111/111、reduce_ncl1d 460/460 回归证实）；`LOWERING_OPS` 49、IR registry 87 不变；rank-3 NCL 分支仅由 `ncl1d` 标记与 `rank==3` 限定。
- **fail-closed**（结构化错误码，不崩溃/不静默）：空 axes/全轴（omitted）ncl1d rank-3、C 轴 `{1}`、N 轴 `{0}`、多轴 `{1,2}`、lifted buffer layout/rank/H/W/C/Cp 不符、`inner > MAX_DIM` → `E_LOWERING`；非 f16 `E_LOWERING`/`E_DTYPE`；动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`；越界 axes `E_ATTR_VALUE`/`E_SHAPE_INFER`。详见 `notes/xmnpu-p1-ncl1d-reduce.md` §4。
- **限制**：仅长度轴 `{2}`/`{-1}`；仅 f16、静态 shape；NCL 输入须来自 1-D 生产者（Conv1d/BN1d lift 的 ncl1d rank-4 buffer）；`keepdims=0` 输出 rank-2 NC；ReduceProd 为 f32 累乘+f16 输出（IEEE 溢出→inf、下溢→0）；**仅 Stage A 主机 lowering（`interpret` 对拍），未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出；无新 ELF/kernel/ABI/guard/preflight/waiver。

## 4. 证据与验收状态

- **Q12 测试**：`tools/test_xmnpu_onnx_reduceprod_ncl1d.py` **171/171 PASS**（独立显式循环 numpy fp64 参考；全用例最大误差 `0.0256348`（bn_rand_prod_n2_c5_l33_kd1）；负例全 fail-closed）。
- **全量主机回归**：见 §5；**52 条目（51 测试脚本 + py_compile）+ QA 26/26 全 RC=0**；prod1d 171/171、reduce_ncl1d 460/460、R103 in1d 45/45、R104 Mean/Sum/Max/Min 链保留、R102 动态 Gemm 23/23、常量 Gemm 63/63、lowering 311/311、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、compile 32/32、robustness 40/40、ops_kernels 8/8 通过。ULP：`ulp_report` 23/23、`ulp_accum`/`ulp_phase1` PASS。
- **验收口径/结论不变**（沿用 ULP Path C 顶部裁定）：验收 2 **PASS（Path C 口径）**、验收 3/4 **PARTIAL**；Gate M1 **PASS**；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标；旧“Path A/C 待确认”“验收 2/3/4 PARTIAL”为历史快照。本轮**仅主机/离线，未触设备，无新真机结论，不得写 device proven**。

## 5. 主机回归（Round 105 集成后，全绿）

- 环境：工作树 `.tmp_flash_r105`，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r105`，`tools/mlvenv/bin/python`；fixtures 仅临时只读 symlink：`models/prepared`（23 onnx）、`models/golden`（27 npz）、`tools/fsr4/tests`（4 npz），跑后删除、未入库；`models/reports/p4_robustness.json` 已 `git checkout --` 还原；全部 **RC=0**。
- **52 条目（51 测试脚本 + py_compile）+ QA 26/26**：
  - P1 1-D/算子：prod1d **171/171**（最大误差 0.0256348）、reduce_ncl1d **460/460**、in1d **45/45**（总体最大误差 `3.906e-3`，atol/rtol 2e-2）、bn1d 41/41、conv1d 13/13、conv1d_batch 19/19、conv_batch 15/15、convtranspose 33/33、convtranspose_batch 24/24、convtranspose1d 30/30、convtranspose1d_batch 35/35、pool1d 148/148、pool1d_ext 139/139（max diff 8.90e-4）、gap1d 111/111（max 4.64e-4）、gmp1d 76/76、globalmaxpool 86/86、io_ncl1d 52/52、softmax 25/25、resize 36/36、slice 8/8、slice1d 38/38、split1d 33/33、bcast 35/35（max 0.013078）、bcast_pos 40/40（max 0.011019）、bcast_old 16/16、pad1d 65/65、concat1d 32/32、gemm_transa 63/63、gemm_transa_dynamic 23/23（worst 0.006886）、gemm_rank2_m 46/46、matmul_rank2_m 24/24、matmul_batch 19/19、ir 36/36、lowering 311/311、passes 35/35、guard 209/209（failures=0）、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、doc_counts 15/15、e2e_registry 5/5、e2e_model 29/29、p4_evidence 8/8、compile 32/32、robustness 40/40、ops_kernels 8/8、ulp_report 23/23、ulp_accum PASS、ulp_phase1 PASS、layout_ops 30/30、ncl1d_act 23/23、checker 15/15、py_compile 0 lines、QA **26/26**（FAILS []）。
- 兼容性：`reduce_ncl1d` 460/460 与 R104 `in1d` 45/45、R102 `gemm_transa` 63/63、`gemm_transa_dynamic` 23/23 全过，确认 R104/R103/R102 行为未退化；`lowering` 311/311、`IR` 36/36 确认无回归。

## 6. 计数（`tools/xmnpu_doc_counts.py` 实测）

**口径**：`root/tools` 顶层 `*.py`（非递归）；`root/notes` 顶层 `*.md` 与顶层全部文件；`sdk/xmnpu` 的 `tracked`（`git ls-files`）vs `disk`（`os.walk` 含 ignored）vs `du`（`du -sb` 含目录 inode）；字节为 st_size 表观字节。

- **worktree（同步提交，`--root .../flash_integration_r105`）**：`tools_top_level_py` **312**（R104 为 311；+1 新测试）；`notes_md` **405**（R104 404；+1 本同步记录），`notes_top_level_files` **408**（405 md + 3 txt）；`sdk_xmnpu.tracked` **862** files / **21,618,443** B（R104 860 / 21,539,869 B；+2 新文件：`tools/test_xmnpu_onnx_reduceprod_ncl1d.py`、`notes/xmnpu-p3-sdk-sync-20261228-r105.md`，另 lowering/旧测试/p1 笔记/README/CHANGELOG/状态/验收/计数笔记更新）；worktree `disk` == `tracked`（862 / **21,618,443** B，检出仅含 tracked）；`du_bytes` **21,660,923** B（含目录 inode）。
- **main（ff 到同步提交后、校准提交前）**：`sdk_xmnpu.tracked` **862** / **21,618,443** B；`disk` **1594** files / **300,031,806** B（差 732 文件、约 278MB 为 `sdk/xmnpu/artifacts/`、`out/` 等 gitignore 构建产物）；`du_bytes` **300,099,270** B（比纯文件字节和大 67KB 级目录 inode 开销）。`tools`/`notes` 计数与 worktree 一致（312 / 405 / 408）。
- 交叉校验：`git ls-files -z -- sdk/xmnpu` 计数与 bytes、`find sdk/xmnpu`、`du -sb sdk/xmnpu` 与工具字段一致；SDK 镜像文件用 `cmp`/`diff` 核对与根文件字节一致。历史快照（R104 的 860/21,539,869 B 等）按项目惯例保留为历史，不随活仓库回改。

## 7. 限制与遗留

- **仅主机/离线**：Q12 为 P1 主机 lowering（`interpret` 对拍），未做 plan/ELF 生成与真机执行验证；不触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。后续真机验证需单独排期并持锁。
- **能力边界**：rank-3 NCL `[N,C,L]`、长度轴 `axes=[2]`/`[-1]`、keepdims 0/1、f16 输出/f32 累乘、静态 shape；C 轴/N 轴/多轴/全轴显式拒绝；NCL 输入须来自 1-D 生产者；`keepdims=0` 输出 rank-2 NC；通道轴 prod 仍要求 `C%16==0`；未做训练/反向/动态 shape/多输出。
- **验收结论不变**：Path C 口径；验收 2 PASS、3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。
- **提交链**：`93e4195`（R104 校准）→ `c82736e`（cherry-pick `f0c6223`，lowering + Q12 测试 + 旧测试 + 笔记；2 处冲突已解决）→ 文档/SDK 同步提交 → 计数校准提交（本文件 main 实测回填）。main 以 ff-only 前进（不 push），最终 main/worktree clean；本文件与 SDK 镜像字节一致。
