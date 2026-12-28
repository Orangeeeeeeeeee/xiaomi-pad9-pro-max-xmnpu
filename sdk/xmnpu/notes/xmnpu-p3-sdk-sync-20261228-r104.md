# Round 104：Q11 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceMean/Sum/Max/Min 主机 lowering 集成与 SDK/文档同步（2026-12-28，flash/integrate-r104）

> 日期 2026-12-28；分支 `flash/integrate-r104`；工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r104`；基线 main `1bd8b47`（Round 103 校准提交，保留 Round80–R103 全部内容）；源分支 `qwen/reduce-ncl1d-l @ 8a6af50`（基线 `6e0a8f5` = Round 102 同步提交，单提交 `8a6af50`）；TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r104`；日志 `.tmp_flash_r104/logs`；**仅主机/离线（无设备/adb/su/NPU）**；不改验收口径/阈值/guard/preflight/默认行为/ELF/内核库/模型注册表结论；不 push。

## 1. 背景与集成

- Round 104 集成 Q11（P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceMean/Sum/Max/Min 主机 lowering）与文档/SDK 同步。源分支 `qwen/reduce-ncl1d-l` 基于 `6e0a8f5`（Round 102 同步提交），**不含 Round 103**；本轮只 cherry-pick 源提交 `8a6af50`（lowering + 新测试 + 新笔记），**不带 `6e0a8f5` 基线历史**。该提交在基线 `1bd8b47` 上自动合并无冲突（R103 InstanceNormalization 改动位于 lowering 不同区域），worktree 提交为 `2fff43a`。
- 集成后 diff vs `1bd8b47` 恰 **3 files +822/-5**：`tools/xmnpu_lowering.py` +65/-5、新建 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 641 行（460 项）、新建 `notes/xmnpu-p1-ncl1d-reduce.md` 121 行。`xmnpu_ir.py`、`xmnpu_onnx_importer.py`、模型注册表、内核库、ELF/ABI、guard/preflight、阈值、默认行为均未改；`LOWERING_OPS` 49、IR registry 87 不变。
- **R103/R102 保留**：R103 Q10 InstanceNormalization rank-3 NCL（1-D）主机 lowering（`tools/test_xmnpu_onnx_instancenorm1d.py` 45/45，总体最大误差 `3.906e-3`）、R102 动态 Gemm `transA=1` lowering（`tools/test_xmnpu_onnx_gemm_transa_dynamic.py` 23/23 worst `max_err=0.006886`、`test_xmnpu_onnx_gemm_transa.py` 63/63）、R101 计数工具、ULP smoke 测试修复、R80–R103 文档/SDK 同步内容不变。
- **文档/SDK 同步**：新增本同步记录；更新根 `README.md`、`notes/xmnpu-toolchain-status.md` §158、`notes/xmnpu-v1-acceptance.md` 顶部 Round 104 注、`notes/xmnpu-p1-ncl1d-reduce.md` 集成记录、`notes/xmnpu-p4-doc-count-tool.md` 实测快照；SDK 镜像 `sdk/xmnpu/` 的 README、CHANGELOG、lowering、新测试、新笔记与状态/验收/计数笔记（字节一致，见 §6）。

## 2. 本轮改动

### 2.1 能力（`tools/xmnpu_lowering.py`，+65/-5；Stage A 主机 lowering）

- ONNX `ReduceMean/ReduceSum/ReduceMax/ReduceMin`（opset 13–17 推理）rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）**长度轴** `axes=[2]` 或 `[-1]`、`keepdims=0/1`：f16 计算、静态 shape、`N>=1`、`C>=1`、`L>=1`。
- **复用 `xmnpu_ops.reduce`**：`outer=N, D=L, inner=Cp`，与既有 rank-3 NCL GlobalMaxPool 同一原语/语义；`keepdims=1` 输出逻辑 `[N,C,1]`（ncl1d，物理 `[N,1,1,Cp]`，`ncl_logical_shape=(N,C,1)`、ready `_logical_override=(N,C,1,1)`）；`keepdims=0` 输出逻辑 `[N,C]` rank-2 NC（物理 `[N,Cp]`，IO 只读 `:C`，padding 通道不泄入结果/IO）；**Mean/Sum/Max/Min 四算子全部完成**（无 fail-closed 降级）。
- **实现**：`_lower_reduce` 入口 rank-3 解包按 `r.get("ncl1d")` 区分 `N,C,L = in_shape`（NCL）与 `N,L,C = in_shape`（NLC，既有，逐字节不变）；新增 `elif rank == 3 and r.get("ncl1d")` 分支（校验 lifted buffer 为 rank-4 `H=1` 且 `(N,W,C,Cp)==(N,L,C,Cp)`，`na == {2}`，`mode != "prod"`，空 axes 显式拒绝，复用共享 `_logical_override`/`ncl_logical_shape` IO 机制与既有 `inner > MAX_DIM` 检查）；`LOWERING_OPS` 四条 reduce strategy 文案追加 `rank-3 NCL length axis {2} (keepdims 0/1)`；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**；rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce 与 GlobalAveragePool/GlobalMaxPool 不变。

### 2.2 测试与笔记

- 新增自包含测试 `tools/test_xmnpu_onnx_reduce_ncl1d.py`（641 行，**460/460 PASS**；独立显式 per-(n,c) 循环 numpy fp32 参考，mean/sum float64 累加、max/min NaN 传播，不依赖 ONNX Runtime；opset 13）：N=1/2、C=5/8/16/17（Cp 对齐/非对齐）、L=1/3/7/33、keepdims 0/1、Mean/Sum/Max/Min；BN1d(identity/随机仿射)→Reduce、Conv1d(k=1/一般)→Reduce→Relu、Conv1d→Reduce(keepdims=0)→Add rank-2 常量、BN1d→Reduce→Relu；`axes=[-1]` 与 `[2]` 等价、NaN 传播、IO 契约/channel_pad、padding 非污染断言、负例 9 项（C 轴/N 轴/多轴/全轴/ReduceProd/非 f16/动态 shape/越界 axes/超限）。全用例最大误差 **0.00446606**（`conv_add`：Conv1d f16 舍入 + Reduce f32 累加）；分项 max：bn_id_mean 0.000488、bn_id_sum 0.00238、bn_id_max/min 0、bn_rand_mean 0.000513、bn_rand_sum 0.00162、bn_rand_max 0.000932、bn_rand_min 0.000629、conv_relu_mean 0.000528、conv_relu_sum 0.000316、bn_relu 0.000374、axes_-1 8.26e-05。
- 新增设计笔记 `notes/xmnpu-p1-ncl1d-reduce.md`（121 行；本轮追加 Round 104 集成记录节）。

### 2.3 未改项

- 未改 `tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`、模型注册表/队列、内核库、ELF/ABI、plan、guard/preflight/阈值/默认行为/QA/waiver；rank-4 NCHW / rank-3 NLC / rank-2 NC Reduce、GlobalAveragePool/GlobalMaxPool、R103 InstanceNorm1d、R102 动态 Gemm 行为不变。

## 3. 复审要点

- **复用而非复制**：直接复用 `xmnpu_ops.reduce`（`outer=N, D=L, inner=Cp`），`keepdims=1` 产出 `[N,1,1,Cp]`、`keepdims=0` 产出 `[N,Cp]`，与 rank-3 NCL GMP 同一原语；未新增内核/ELF/plan ABI。
- **布局/padding 安全**：NCL 输入须为 ncl1d lifted rank-4 `[N,1,L,Cp]`；`keepdims=0` 输出物理 `[N,Cp]` 但逻辑 rank-2 `[N,C]`，IO 只读 `:C`，padding 通道不泄入；测试逐用例断言输出通道数 == C。
- **既有路径保持**：rank-4 NCHW、rank-3 NLC、rank-2 NC 既有 Reduce 语义与 GAP/GMP 逐字节不变（lowering 311/311、gmp1d 76/76、gap1d 111/111 回归证实）；`LOWERING_OPS` 49、IR registry 87 不变；rank-3 NCL 分支仅由 `ncl1d` 标记与 `rank==3` 限定。
- **fail-closed**（结构化错误码，不崩溃/不静默，测试负例 9 项断言 code）：空 axes/全轴（omitted）、C 轴 `{1}`、N 轴 `{0}`、多轴 `{1,2}`、ReduceProd（padding 零污染乘积）、lifted buffer layout/rank/H/W/C/Cp 不符、`inner > MAX_DIM` → `E_LOWERING`；非 f16 `E_LOWERING`/`E_DTYPE`；动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`；越界 axes `E_ATTR_VALUE`/`E_SHAPE_INFER`。详见 `notes/xmnpu-p1-ncl1d-reduce.md` §4。
- **限制**：仅长度轴 `{2}`/`{-1}`；仅 f16、静态 shape；NCL 输入须来自 1-D 生产者（Conv1d/BN1d lift 的 ncl1d rank-4 buffer）；`keepdims=0` 输出 rank-2 NC；**仅 Stage A 主机 lowering（`interpret` 对拍），未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出；无新 ELF/kernel/ABI/guard/preflight/waiver。

## 4. 证据与验收状态

- **Q11 测试**：`tools/test_xmnpu_onnx_reduce_ncl1d.py` **460/460 PASS**（独立显式循环 numpy fp32 参考；全用例最大误差 `0.00446606`（conv_add）；负例全 fail-closed）。
- **全量主机回归**：见 §5；**52 条目（51 测试脚本 + py_compile）+ QA 26/26 全 RC=0**；R103 in1d 45/45、R102 动态 Gemm 23/23、常量 Gemm 63/63、lowering 311/311、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、compile 32/32、robustness 40/40、ops_kernels 8/8 通过。ULP：`ulp_report` 23/23、`ulp_accum`/`ulp_phase1` PASS。
- **验收口径/结论不变**（沿用 ULP Path C 顶部裁定）：验收 2 **PASS（Path C 口径）**、验收 3/4 **PARTIAL**；Gate M1 **PASS**；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标；旧“Path A/C 待确认”“验收 2/3/4 PARTIAL”为历史快照。本轮**仅主机/离线，未触设备，无新真机结论，不得写 device proven**。

## 5. 主机回归（Round 104 集成后，全绿）

- 环境：工作树 `.tmp_flash_r104`，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r104`，`tools/mlvenv/bin/python`；fixtures 仅临时只读 symlink：`models/prepared`（23 onnx）、`models/golden`（27 npz）、`tools/fsr4/tests`（4 npz），跑后删除、未入库；`models/reports/p4_robustness.json` 已 `git checkout --` 还原；全部 **RC=0**。
- **52 条目（51 测试脚本 + py_compile）+ QA 26/26**：
  - P1 1-D/算子：reduce_ncl1d **460/460**、in1d **45/45**（总体最大误差 `3.906e-3`，atol/rtol 2e-2）、bn1d 41/41、conv1d 13/13、conv1d_batch 19/19、conv_batch 15/15、convtranspose 33/33、convtranspose_batch 24/24、convtranspose1d 30/30、convtranspose1d_batch 35/35、pool1d 148/148、pool1d_ext 139/139（max diff 8.90e-4）、gap1d 111/111（max 4.64e-4）、gmp1d 76/76、globalmaxpool 86/86、io_ncl1d 52/52、softmax 25/25、resize 36/36、slice 8/8、slice1d 38/38、split1d 33/33、bcast 35/35（max 0.013078）、bcast_pos 40/40（max 0.011019）、bcast_old 16/16、pad1d 65/65、concat1d 32/32、gemm_transa 63/63、gemm_transa_dynamic 23/23（worst 0.006886）、gemm_rank2_m 46/46、matmul_rank2_m 24/24、matmul_batch 19/19、ir 36/36、lowering 311/311、passes 35/35、guard 209/209（failures=0）、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、doc_counts 15/15、e2e_registry 5/5、e2e_model 29/29、p4_evidence 8/8、compile 32/32、robustness 40/40、ops_kernels 8/8、ulp_report 23/23、ulp_accum PASS、ulp_phase1 PASS、layout_ops 30/30、ncl1d_act 23/23、checker 15/15、py_compile 0 lines、QA **26/26**（FAILS []）。
- 兼容性：`reduce_ncl1d` 460/460 与 R103 `in1d` 45/45、R102 `gemm_transa` 63/63、`gemm_transa_dynamic` 23/23 全过，确认 R103/R102 行为未退化；`lowering` 311/311、`IR` 36/36 确认无回归。

## 6. 计数（`tools/xmnpu_doc_counts.py` 实测）

**口径**：`root/tools` 顶层 `*.py`（非递归）；`root/notes` 顶层 `*.md` 与顶层全部文件；`sdk/xmnpu` 的 `tracked`（`git ls-files`）vs `disk`（`os.walk` 含 ignored）vs `du`（`du -sb` 含目录 inode）；字节为 st_size 表观字节。

- **worktree（同步提交，`--root .../flash_integration_r104`）**：`tools_top_level_py` **311**（R103 为 310；+1 新测试）；`notes_md` **404**（R103 402；+1 p1-ncl1d-reduce 笔记 +1 本同步记录），`notes_top_level_files` **407**（404 md + 3 txt）；`sdk_xmnpu.tracked` **860** files / **21,539,869** B（R103 857 / 21,460,893 B；+3 新文件：`tools/test_xmnpu_onnx_reduce_ncl1d.py`、`notes/xmnpu-p1-ncl1d-reduce.md`、`notes/xmnpu-p3-sdk-sync-20261228-r104.md`，另 lowering/README/CHANGELOG/状态/验收/计数笔记更新）；worktree `disk` == `tracked`（860 / **21,539,869** B，检出仅含 tracked）；`du_bytes` **21,582,211** B（含目录 inode）。
- **main（ff 到同步提交后、校准提交前）**：`sdk_xmnpu.tracked` **860** / **21,539,869** B；`disk` **1592** files / **299,953,232** B（差 732 文件、约 278MB 为 `sdk/xmnpu/artifacts/`、`out/` 等 gitignore 构建产物）；`du_bytes` **300,020,696** B（比纯文件字节和大 67KB 级目录 inode 开销）。`tools`/`notes` 计数与 worktree 一致（311 / 404 / 407）。
- 交叉校验：`git ls-files -z -- sdk/xmnpu` 计数与 bytes、`find sdk/xmnpu`、`du -sb sdk/xmnpu` 与工具字段一致；SDK 镜像文件用 `cmp`/`diff` 核对与根文件字节一致。历史快照（R103 的 857/21,460,893 B 等）按项目惯例保留为历史，不随活仓库回改。

## 7. 限制与遗留

- **仅主机/离线**：Q11 为 P1 主机 lowering（`interpret` 对拍），未做 plan/ELF 生成与真机执行验证；不触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。后续真机验证需单独排期并持锁。
- **能力边界**：rank-3 NCL `[N,C,L]`、长度轴 `axes=[2]`/`[-1]`、keepdims 0/1、f16、静态 shape；C 轴/N 轴/多轴/全轴与 ReduceProd 显式拒绝；NCL 输入须来自 1-D 生产者；`keepdims=0` 输出 rank-2 NC；未做训练/反向/动态 shape/多输出。
- **验收结论不变**：Path C 口径；验收 2 PASS、3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。
- **提交链**：`1bd8b47`（R103 校准）→ `2fff43a`（cherry-pick `8a6af50`，lowering + 测试 + 笔记）→ 文档/SDK 同步提交 → 计数校准提交（本文件 main 实测回填）。main 以 ff-only 前进（不 push），最终 main/worktree clean；本文件与 SDK 镜像字节一致。
