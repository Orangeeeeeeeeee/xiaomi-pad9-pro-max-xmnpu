# Round 103：Q10 P1 InstanceNormalization rank-3 NCL（1-D）主机 lowering 集成与 SDK/文档同步（2026-12-28，flash/integrate-r103）

> 日期 2026-12-28；分支 `flash/integrate-r103`；工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r103`；基线 main `6e0a8f5`（Round 102 同步提交，保留 Round80–R102 全部内容）；源分支 `qwen/instancenorm1d @ f9d91de`（基线 `2b59136` = Round 101 校准提交，两提交 `ca1d7e2` lowering、`f9d91de` tests+notes）；TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r103`；日志 `.tmp_flash_r103/logs`；**仅主机/离线（无设备/adb/su/NPU）**；不改验收口径/阈值/guard/preflight/默认行为/ELF/内核库/模型注册表结论；不 push。

## 1. 背景与集成

- Round 103 集成 Q10（P1 InstanceNormalization rank-3 NCL 主机 lowering）与文档/SDK 同步。源分支 `qwen/instancenorm1d` 基于 `2b59136`（Round 101 校准）开发，**不含 Round 102**；本轮只 cherry-pick 两个源提交 `ca1d7e2`（lowering）与 `f9d91de`（tests+notes），**不带 `2b59136` 基线历史**。两个提交在基线 `6e0a8f5` 上自动合并无冲突（R102 动态 Gemm `transA=1` 改动位于 lowering 不同区域），worktree 提交为 `5d8b0b2`（lowering）与 `c7e027b`（tests+notes）。
- 集成后 diff vs `6e0a8f5` 恰 **3 files +970/-30**：`tools/xmnpu_lowering.py` +172/-30、新建 `tools/test_xmnpu_onnx_instancenorm1d.py` 694 行（45 项）、新建 `notes/xmnpu-p1-ncl1d-instancenorm.md` 104 行。`xmnpu_ir.py`、`xmnpu_onnx_importer.py`、模型注册表、内核库、ELF/ABI、guard/preflight、阈值、默认行为均未改；`LOWERING_OPS` 49 不变。
- **R102 保留**：动态 Gemm `transA=1` lowering（`_ensure_ready` + 每输出行 1 个 copy2d、共 M 个，物化 `[M,_align(K)]` f16 复用 rank-2 GEMM 路径）全部保留，`tools/test_xmnpu_onnx_gemm_transa_dynamic.py` 23/23（worst `max_err=0.006886`）、`test_xmnpu_onnx_gemm_transa.py` 63/63 通过；R101 计数工具、ULP smoke 测试修复、R80–R102 文档/SDK 同步内容不变。
- **文档/SDK 同步**：新增本同步记录；更新根 `README.md`、`notes/xmnpu-toolchain-status.md` §157、`notes/xmnpu-v1-acceptance.md` 顶部 Round 103 注、`notes/xmnpu-p1-ncl1d-instancenorm.md` 集成记录、`notes/xmnpu-p4-doc-count-tool.md` 实测快照；SDK 镜像 `sdk/xmnpu/` 的 README、CHANGELOG、lowering、新测试、新笔记与状态/验收/计数笔记（字节一致，见 §6）。

## 2. 本轮改动

### 2.1 能力（`tools/xmnpu_lowering.py`，+172/-30；Stage A 主机 lowering）

- ONNX `InstanceNormalization`（opset 13–17，推理）rank-3 **NCL** `[N,C,L]`（1-D，H=1）主机 lowering：**f16 计算、静态 shape、`N>=1`、单输出 Y**；`scale`/`B` 为常量 rank-1 `[C]` 且 dtype 与输入一致；`epsilon` 默认 `1e-5`（opset 13–15 无属性，opset 16+ 携带）。输出逻辑 `[N,C,L]`、物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`（`PAD_ALIGN=16`）。
- **复用 rank-4 路径**：`_init_state` 的 rank-3 `ncl_lift` 消费者元组追加 `"InstanceNormalization"`（八者），rank-3 IN 图输入 lift 到 rank-4 `[N,C,1,L]`（物理 `[N,1,L,Cp]`），在 lifted NHWC buffer 上以 `H=1, W=L` 调用既有 `xmnpu_ops.instance_norm_f16`；图输入/输出沿用 rank-3 NCL（ncl1d）IO 契约。**不新增 ELF/kernel/runtime/plan、不改 ABI/guard/preflight/阈值/默认行为**。
- **实现**：提取共享 `_instance_norm_channel_const(node,out,role,slot,C,Cp)`（原 rank-4 内嵌 `channel_const`，错误码/消息逐字节不变）；新增 `_ncl_operand_ready_for_in`（接受 lifted rank-4 `[N,C,1,L]` 与 rank-3 GAP 输出 `[N,C,1]`，拒绝 NLC rank-3，几何/Cp 不符 fail-closed）；新增 `_lower_instance_norm_ncl1d`（rank-3 分发、`out_shape==in_shape`、`N,C,L>=1`、`epsilon` 非有限或 `<=0` → `E_LOWERING`、`Cp=_align(C)`、**超限守卫 `N*L*Cp > 512*65535` → `E_LOWERING`**、emit `instance_norm_f16(..., N, C, 1, L, epsilon=eps, scale=..., bias=..., cp=Cp, dtype="f16")`、ready 注册 `{"rank":4,"N","H":1,"W":L,"C","Cp","logical_shape":(N,C,1,L),"ncl1d":True,"ncl_logical_shape":(N,C,L)}`、`stats["instance_norm_ops"]+=1`）；`_lower_instance_norm` 开头 rank-3 分发，**rank-4 NCHW 路径行为逐字节不变**。

### 2.2 测试与笔记

- 新增自包含测试 `tools/test_xmnpu_onnx_instancenorm1d.py`（694 行，**45/45 PASS**；独立 numpy fp32 `_ref_in` + onnx ReferenceEvaluator 对拍，f16 直接跑 ReferenceEvaluator，atol/rtol `2e-2`，固定种子 `20261228`）：基本 N=1/C=5/L=3、N=2/C=8/L=7、C=16/C=17、Cp>C padding、多种 epsilon、L 变体、f16 图输入、极端/负值、rank-3 vs rank-4 逐位一致（0.0）、链式 Conv1d→IN→Relu/Add/BN1d、GAP rank-3→IN（L=1）、IN→IN、pack/unpack roundtrip；负例覆盖 rank-2/rank-5、NLC rank-3、动态 shape、f64、scale 长度/dtype/非常量、epsilon<0/==0、输出 shape、超限张量。最坏误差：总体 `3.906e-3`（Conv1d→IN→BN1d 链），远小于 `2e-2`。
- 新增设计笔记 `notes/xmnpu-p1-ncl1d-instancenorm.md`（104 行；本轮追加 Round 103 集成记录节）。

### 2.3 未改项

- 未改 `tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`、模型注册表/队列、内核库、ELF/ABI、plan、guard/preflight/阈值/默认行为/QA/waiver；rank-4 IN 与 Conv/Pool/BN/Reduce 行为不变。

## 3. 复审要点

- **复用而非复制**：rank-3 NCL 物理 buffer 与 rank-4 lifted `[N,C,1,L]` 的 NHWC 物理布局逐字节相同；IN 的 per-(n,c) 归约只依赖空间维，`H=1, W=L` 在 `H*W=L` 上归约恰等于 1-D 在 L 上归约；实测 rank-3 与 rank-4 物理输出逐位一致（误差 0.0），未引入额外舍入。
- **rank-4 行为保持**：rank-3 分发前置；rank-4 路径仅把内嵌 `channel_const` 闭包提为方法，错误码/消息/输出逐字节不变；`LOWERING_OPS` 49 不变。
- **fail-closed**（结构化错误码，不崩溃/不静默）：rank-2 `E_SHAPE_INFER`（importer）、rank-5 `E_LOWERING`、NLC rank-3 `E_LOWERING`（hint 改写 NCL）、动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`、非 float `E_LOWERING`、scale/B 长度/dtype 错 `E_SHAPE_INFER`/`E_DTYPE`、非常量 scale/B `E_LOWERING`、`epsilon<0` `E_ATTR_VALUE`、`epsilon<=0` 或非有限 `E_LOWERING`、输出 shape 不符 `E_SHAPE_INFER`、超限 `N*L*Cp > 512*65535` `E_LOWERING`（对齐 `xmnpu_ops` dense-cvt dispatch 限制，`tools/xmnpu_ops.py:1043`）。详见 `notes/xmnpu-p1-ncl1d-instancenorm.md` 门禁表。
- **限制**：仅 Stage A 主机 lowering（`interpret` 对拍），**未真机验证，不得写 device proven**；scale/B 必须常量；NLC rank-3 不支持；C 无显式上限（受 dense-cvt 总量守卫约束）；epsilon 必须 > 0；未做训练/反向/动态 shape/多输出；无新 ELF/kernel/ABI/guard/preflight/waiver。

## 4. 证据与验收状态

- **Q10 测试**：`tools/test_xmnpu_onnx_instancenorm1d.py` 45/45 PASS，总体最大误差 `3.906e-3`（atol/rtol 2e-2），rank-3 vs rank-4 0.0，负例全 fail-closed。
- **全量主机回归**：见 §5；**51 条目（50 测试脚本 + py_compile）+ QA 26/26 全 RC=0**；R102 动态 Gemm 23/23、常量 Gemm 63/63、lowering 311/311、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、compile 32/32、robustness 40/40、ops_kernels 8/8 通过。ULP：worktree `ulp_report` 23/23（1 条件 SKIP：无 float npz），main 真实环境 23/23（`ulp_report_main.log`）；`ulp_accum`/`ulp_phase1` PASS。
- **验收口径/结论不变**（沿用 ULP Path C 顶部裁定）：验收 2 **PASS（Path C 口径）**、验收 3/4 **PARTIAL**；Gate M1 **PASS**；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标；旧“Path A/C 待确认”“验收 2/3/4 PARTIAL”为历史快照。本轮**仅主机/离线，未触设备，无新真机结论，不得写 device proven**。

## 5. 主机回归（Round 103 集成后，全绿）

- 环境：工作树 `.tmp_flash_r103`，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r103`，`tools/mlvenv/bin/python`；fixtures 仅临时只读 symlink：`models/prepared`（23 onnx）、`models/golden`（27 npz）、`tools/fsr4/tests`（4 npz），跑后删除、未入库；`models/reports/p4_robustness.json` 已 `git checkout --` 还原；全部 **RC=0**。
- **51 条目（50 测试脚本 + py_compile）+ QA 26/26**：
  - P1 1-D/算子：in1d **45/45**、bn1d 41/41、conv1d 13/13、conv1d_batch 19/19、conv_batch 15/15、convtranspose 33/33、convtranspose_batch 24/24、convtranspose1d 30/30、convtranspose1d_batch 35/35、pool1d 148/148、pool1d_ext 139/139（max diff 8.90e-4）、gap1d 111/111（max 4.64e-4）、gmp1d 76/76、globalmaxpool 86/86、io_ncl1d 52/52、softmax 25/25、resize 36/36、slice 8/8、slice1d 38/38、split1d 33/33、bcast 35/35（max 0.013078）、bcast_pos 40/40（max 0.011019）、bcast_old 16/16、pad1d 65/65、concat1d 32/32、gemm_transa 63/63、gemm_transa_dynamic 23/23（worst 0.006886）、gemm_rank2_m 46/46、matmul_rank2_m 24/24、matmul_batch 19/19、ir 36/36、lowering 311/311、passes 35/35、guard 209/209（failures=0）、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、doc_counts 15/15、e2e_registry 5/5、e2e_model 29/29、p4_evidence 8/8、compile 32/32、robustness 40/40、ops_kernels 8/8、ulp_report 23/23（worktree SKIP real-repo smoke）、ulp_accum PASS、ulp_phase1 PASS、layout_ops 30/30、ncl1d_act 23/23、checker 15/15、py_compile 0 lines、QA **26/26**（FAILS []）。
- ULP 真实环境：main 仓库 `tools/test_xmnpu_ulp_report.py` **23/23 PASS**（`ref_480x360_seed0.npz -> --npz-key input`），日志 `.tmp_flash_r103/logs/ulp_report_main.log`。
- 兼容性：`gemm_transa` 63/63 与 `gemm_transa_dynamic` 23/23 全过，确认 R102 行为未退化；`lowering` 311/311、`IR` 36/36 确认无回归。

## 6. 计数（`tools/xmnpu_doc_counts.py` 实测）

**口径**：`root/tools` 顶层 `*.py`（非递归）；`root/notes` 顶层 `*.md` 与顶层全部文件；`sdk/xmnpu` 的 `tracked`（`git ls-files`）vs `disk`（`os.walk` 含 ignored）vs `du`（`du -sb` 含目录 inode）；字节为 st_size 表观字节。

- **worktree（同步提交，`--root .../flash_integration_r103`）**：`tools_top_level_py` **310**（R102 为 309；+1 新测试）；`notes_md` **402**（R102 400；+本同步记录 + p1-ncl1d 笔记），`notes_top_level_files` **405**（402 md + 3 txt）；`sdk_xmnpu.tracked` **857** files / **21,460,893** B（R102 854 / 21,368,638 B；+3 新文件：`tools/test_xmnpu_onnx_instancenorm1d.py`、`notes/xmnpu-p1-ncl1d-instancenorm.md`、`notes/xmnpu-p3-sdk-sync-20261228-r103.md`）；worktree `disk` == `tracked`（857 / 21,460,893 B，检出仅含 tracked）；`du_bytes` **21,503,057** B（含目录 inode）。
- **main（ff 到同步提交后、校准提交前）**：`sdk_xmnpu.tracked` **857** / **21,460,893** B；`disk` **1,589** files / **299,874,256** B（差 732 文件、约 278MB 为 `sdk/xmnpu/artifacts/`、`out/` 等 gitignore 构建产物）；`du_bytes` **YYY,YYY,YYY** B（比纯文件字节和大 67KB 级目录 inode 开销）。`tools`/`notes` 计数与 worktree 一致（310 / 402 / 405）。
- 交叉校验：`git ls-files -z -- sdk/xmnpu` 计数与 bytes、`find sdk/xmnpu`、`du -sb sdk/xmnpu` 与工具字段一致；SDK 镜像文件用 `cmp`/`diff` 核对与根文件字节一致。历史快照（R102 的 854/21,368,638 B 等）按项目惯例保留为历史，不随活仓库回改。

## 7. 限制与遗留

- **仅主机/离线**：Q10 为 P1 主机 lowering（`interpret` 对拍），未做 plan/ELF 生成与真机执行验证；不触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。后续真机验证需单独排期并持锁。
- **能力边界**：rank-3 NCL `[N,C,L]`、f16、静态 shape、单输出、`scale`/`B` 常量 rank-1 `[C]`；NLC rank-3 显式拒绝；C 受 `N*L*Cp <= 512*65535` dense-cvt dispatch 限制；`epsilon` 必须有限且 > 0；不支持训练/反向/动态 shape/多输出。
- **验收结论不变**：Path C 口径；验收 2 PASS、3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。
- **提交链**：`6e0a8f5`（R102 同步）→ `5d8b0b2`（cherry-pick `ca1d7e2`，lowering）→ `c7e027b`（cherry-pick `f9d91de`，tests+notes）→ 文档/SDK 同步提交 → 计数校准提交（本文件 main 实测回填）。main 以 ff-only 前进（不 push），最终 main/worktree clean；本文件与 SDK 镜像字节一致。
