# Round 108：Q15 P1 rank-3 Transpose NCL [N,C,L] ↔ NLC [N,L,C]（perm=[0,2,1]）零拷贝逻辑重标注集成与 SDK/文档同步（2026-12-28，flash/integrate-r108）

> 日期 2026-12-28；分支 `flash/integrate-r108`；工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r108`；基线 main `0ffa1d7`（Round 107 同步提交，保留 Round80–R107 全部内容）；源分支 `qwen/transpose-ncl1d` 提交 `414f3f7`（基线 `e2df43f` = Round 106 同步提交，未含 R107 同步）；TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r108`；日志 `.tmp_flash_r108/logs`；**仅主机/离线（无设备/adb/su/NPU）**；不改验收口径/阈值/guard/preflight/默认行为/ELF/内核库/模型注册表结论；不 push。

## 1. 背景与集成

- Round 108 集成 Q15（P1 rank-3 Transpose NCL `[N,C,L]` ↔ NLC `[N,L,C]` `perm=[0,2,1]` 零拷贝逻辑重标注，f16 静态）与文档/SDK 同步。源分支 `qwen/transpose-ncl1d` 基于 `e2df43f`（Round 106 同步提交），**不含 R107 同步提交**；本轮只 cherry-pick 源提交 `414f3f7`，**不带源分支基线历史**。与 R107（rank-4 Pad edge/nonzero、rank-3 NCL Pad）无冲突，自动合并。
- cherry-pick：`414f3f7` → `840a0fb`，`git show --stat` = **4 files +616/-3**（`tools/xmnpu_lowering.py` +77、`tools/test_xmnpu_lowering.py` +6/-3、新建 `tools/test_xmnpu_onnx_transpose_ncl1d.py` 420 行（78 项）、新建 `notes/xmnpu-p1-ncl1d-transpose.md` 113 行）。
- **测试适配**：Q15 已把 `tools/test_xmnpu_lowering.py` 的 `transpose_nlc_nonlast_rejected` 改为 perm `[2,1,0]`（非 `[0,2,1]`），无需再改；本轮集成时 `tools/test_xmnpu_onnx_gmp1d.py` 的旧负例 `neg rank3 swap view`（`x[1,4,8] NLC → Transpose [0,2,1] → GlobalMaxPool`，原断言 `E_LOWERING`）随 Q15 失效（该路径现为零拷贝 NCL 视图并经 NCL L 轴归约 = 原 NLC C 轴），改为同位置正例数值校验（Import→lower(f16)→compile→interpret 与 `x.astype(np.float32).max(axis=1).reshape(1,8,1)` 逐位一致，含 ±3.0e4 极值），仍 **76/76**。提交 `480ae98`（`tools/test_xmnpu_onnx_gmp1d.py` +33/-14）。
- 集成后**代码/测试** diff vs `0ffa1d7` 恰 **5 files +649/-17**：`tools/xmnpu_lowering.py` +77、`tools/test_xmnpu_lowering.py` +6/-3、`tools/test_xmnpu_onnx_transpose_ncl1d.py` 420 行新建（78 项）、`tools/test_xmnpu_onnx_gmp1d.py` +33/-14（测试适配）、新建 `notes/xmnpu-p1-ncl1d-transpose.md` 113 行。`xmnpu_ir.py`、importer、registry、内核库、ELF/ABI、guard/preflight、阈值、默认行为均未改；`LOWERING_OPS` 49、IR registry 87 不变。
- **R107/R106 等保留**：R107 Q14 rank-4 NCHW Pad edge/nonzero（`pad_rank4_modes` 49/49）、R106 Q13 rank-3 NCL Pad edge/nonzero（`pad1d_modes` 120/120）、R105 Q12 ReduceProd（`prod1d` 171/171）、R104 Q11 ReduceMean/Sum/Max/Min（`reduce_ncl1d` 460/460）、R103 Q10 InstanceNormalization（`in1d` 45/45）、R102 动态 Gemm `transA=1`（`gemm_transa_dynamic` 23/23 worst `max_err=0.006886`；`gemm_transa` 63/63）、R80–R107 行为不变。
- **文档/SDK 同步**：新增本同步记录、Q15 笔记 `notes/xmnpu-p1-ncl1d-transpose.md`（含 R108 集成记录）；更新根 `README.md`、`notes/xmnpu-toolchain-status.md` §162、`notes/xmnpu-v1-acceptance.md` 顶部 Round 108 注、`notes/xmnpu-p4-doc-count-tool.md` 实测快照；SDK 镜像 `sdk/xmnpu/` 的 README、CHANGELOG、`tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`、`tools/test_xmnpu_onnx_gmp1d.py`、`tools/test_xmnpu_onnx_transpose_ncl1d.py`（新）、`notes/xmnpu-p1-ncl1d-transpose.md`（新）、`notes/xmnpu-p3-sdk-sync-20261228-r108.md`（新）、状态/验收/计数笔记（`cmp`/`diff` 字节一致，见 §6）。

## 2. 本轮改动

### 2.1 能力（`tools/xmnpu_lowering.py` +77；Stage A 主机 lowering）

- rank-3 **NLC → NCL**：`Transpose` `perm=[0,2,1]`，输入 NLC `[N,L,C]`（物理 `[N,L,Cp]`，`Cp=align16(C)`）→ 输出 NCL `[N,C,L]`，经新助手 `_transpose_ncl_to_nlc`/`_transpose_nlc_to_ncl`（`tools/xmnpu_lowering.py`）**零拷贝逻辑重标注**；核心不变量：NCL 物理 NHWC `[N,1,L,Cp]` 与 NLC 物理 `[N,L,Cp]` 逐字节相同（`N*1*L*Cp == N*L*Cp`），因此无需 copy2d/新内核，仅改写 ready 元数据（`rank`/`N`/`C`/`L`/`Cp`/`logical_shape`/`logical_layout`/`physical_shape`/`physical_layout`/`ncl1d`/`ncl_logical_shape`）。
- rank-3 **NCL → NLC**：`Transpose` `perm=[0,2,1]`，输入 ncl1d lifted NCL `[N,C,L]`（物理 `[N,1,L,Cp]`）→ 输出 NLC `[N,L,C]`（逻辑 linear、物理 `[N,L,Cp]`），同上零拷贝重标注。
- `_lower_transpose` 增加三处早退接线（perm 规范化、NLC/NCL 方向分发、既有 rank-2/rank-4 路径保留）；`stats["transpose_ncl_nlc"]` 计数；**无新 kernel/ELF/runtime/plan ABI**，无新 lowering 算子（`LOWERING_OPS` 49 不变）。
- **IO 元数据**：NCL 输出 `logical_layout="NCL"`、物理 NHWC `[N,1,L,Cp]`；NLC 输出 linear/linear `[N,L,Cp]`；图输入 NCL → NCL/NHWC；图输入 NLC → linear/NLC。padding 列保持 0，通道对齐 `Cp=align16(C)`。
- **fail-closed**：NLC 输入仅 `perm=[0,2,1]`（`[2,1,0]`/`[1,2,0]` 等 → `E_LOWERING`）；NLC 非 f16 → `E_LOWERING`/`E_DTYPE`；动态 shape → `E_DYNAMIC_SHAPE`；rank-4 NHWC 配 rank-3 perm、其他 rank/perm/布局 → `E_LOWERING`；不静默降级/错算。既有无负数或非法 perm 诊断保留。
- **下游链**：rank-3 NLC→NCL 视图后可接 NCL 消费者（Softmax `axis=1`/Conv1d/Relu/Add 等）；NCL→NLC 后可接 NLC 消费者（Relu/Add/Conv1d→Transpose→NLC→Relu 等）；rank-4 NCHW/NHWC/NLC、rank-2 Transpose 行为逐字节不变。

### 2.2 测试与笔记

- 新增自包含测试 `tools/test_xmnpu_onnx_transpose_ncl1d.py`（420 行，**78/78 PASS**；独立 numpy 参考 + `GC.interpret` 对拍；全用例最大误差 **0.017662**（NCL→NLC 方向 f16 舍入），纯 Transpose 零拷贝数值 0）：覆盖 NLC→NCL 与 NCL→NLC 双向、`perm=[0,2,1]`、C 对齐/非对齐（Cp=16/32）、L 奇偶、N=1/2、roundtrip、下游 Softmax/Conv1d/Relu/Add 链、IO 契约、负例（`perm=[2,1,0]`/`[1,2,0]`、f64、动态 shape、rank-4 配 rank-3 perm 等 fail-closed）。
- `tools/test_xmnpu_lowering.py`（Q15 更新）`transpose_nlc_nonlast_rejected` 改为 perm `[2,1,0]`；**311/311 PASS**。
- `tools/test_xmnpu_onnx_gmp1d.py`（R108 适配 `480ae98`）：负例 `neg rank3 swap view` 改为正例 `swap view (NLC->Transpose->NCL) supported exact`（含 ±3.0e4 极值、逐位一致）；**76/76 PASS**。
- 设计笔记 `notes/xmnpu-p1-ncl1d-transpose.md`（113 行，Q15 语义/支持矩阵/实现/fail-closed/测试/限制；R108 追加集成记录）。

### 2.3 未改项

- 未改 `tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`、模型注册表/队列、内核库、ELF/ABI、plan、guard/preflight/阈值/默认行为/QA/waiver；rank-4/rank-2/rank-3 NLC 既有 Transpose 行为不变；R107/R106 等行为不变。

## 3. 复审要点

- **零拷贝不变量**：NCL 物理 NHWC `[N,1,L,Cp]` 与 NLC 物理 `[N,L,Cp]` 字节完全一致；实现只改 ready 元数据（`_transpose_ncl_to_nlc` 置 NCL 视图、`_transpose_nlc_to_ncl` 置 NLC 视图），不生成 copy2d/gather、不加节点，因此 `stats` 仅加 `transpose_ncl_nlc`。
- **双向语义**：NLC→NCL 把 C 轴映射到 NCL 的 C、L 轴映射到 NCL 的 L（`logical_shape=(N,C,L)`）；NCL→NLC 反之（`(N,L,C)`），两者在 `perm=[0,2,1]` 下互逆；roundtrip 与下游 NCL/NLC 消费者均有测试覆盖。
- **既有路径保持**：`_lower_transpose` 仅对 rank-3 `perm=[0,2,1]` 且 NLC 或 ncl1d 输入早退分发；rank-2/rank-4 与其它 perm 走原逻辑；`LOWERING_OPS` 49、IR registry 87 不变。
- **fail-closed**：非 `perm=[0,2,1]` 的 NLC 输入、非 f16、动态 shape、rank-4 配 rank-3 perm 等结构化拒绝（`E_LOWERING`/`E_DTYPE`/`E_DYNAMIC_SHAPE`），不静默降级。
- **限制**：仅 rank-3、仅 `perm=[0,2,1]`、仅 f16 静态；零拷贝依赖 NCL/NLC 物理布局不变量（若未来改物理布局须同步更新）；**仅 Stage A 主机 lowering（`interpret` 对拍），未真机验证，不得写 device proven**。

## 4. 证据与验收状态

- **Q15 测试**：`tools/test_xmnpu_onnx_transpose_ncl1d.py` **78/78 PASS**（最大误差 `0.017662`）；`tools/test_xmnpu_lowering.py` **311/311**（`transpose_nlc_nonlast_rejected` 改为 `perm=[2,1,0]`）；`tools/test_xmnpu_ir.py` **36/36**；`tools/test_xmnpu_onnx_gmp1d.py` **76/76**（R108 适配正例）。
- **全量主机回归**：见 §5；**39 条目（38 脚本 + py_compile）+ QA 26/26 全 RC=0**；`pad_rank4_modes` 49/49、`pad1d_modes` 120/120、`pad1d` 65/65、`prod1d` 171/171、`reduce_ncl1d` 460/460、`in1d` 45/45、`bn1d` 41/41、`gemm_transa_dynamic` 23/23、`gemm_transa` 63/63、`guard` 209/209、`preflight` 65/65 通过；ULP `ulp_report` worktree 23/23（条件 SKIP）、main ff 后真实 npz 23/23。
- **验收口径/结论不变**（沿用 ULP Path C 顶部裁定）：验收 2 **PASS（Path C 口径）**、验收 3/4 **PARTIAL**；Gate M1 **PASS**；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。本轮**仅主机/离线，未触设备，无新真机结论，不得写 device proven**。

## 5. 主机回归（Round 108 集成后，全绿）

- 环境：工作树 `.tmp_flash_r108`，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r108`，`tools/mlvenv/bin/python`；日志 `.tmp_flash_r108/logs`；fixtures 仅临时只读 symlink：`models/prepared`（23 onnx）、`models/golden`（27 npz）、`tools/fsr4/tests`（4 npz，先 `mkdir` 后逐文件链接），跑后删除、未入库；`models/reports/p4_robustness.json` 未变；全部 **RC=0**。
- **38 测试脚本 + py_compile + QA 26/26**：transpose_ncl1d **78/78**（最大误差 0.017662）、pad_rank4_modes **49/49**（0.000976562）、pad1d_modes **120/120**（0.009470）、pad1d **65/65**、lowering **311/311**、ir **36/36**、conv1d 13/13、conv1d_batch 19/19、conv_batch 15/15、in1d **45/45**、bn1d **41/41**、softmax 25/25、resize 36/36、slice1d 38/38、split1d 33/33、bcast 35/35（0.013078）、bcast_pos 40/40（0.011019）、concat1d 32/32、pool1d 148/148、pool1d_ext 139/139、gap1d 111/111（max_abs 0.000464）、globalmaxpool 86/86、gmp1d **76/76**（R108 适配后）、io_ncl1d 52/52、reduce_ncl1d **460/460**、prod1d **171/171**、gemm_transa_dynamic **23/23**（worst 0.006886）、gemm_transa 63/63、doc_counts 15/15、ulp_report 23/23（worktree 条件 SKIP；main 真实 npz 23/23）、e2e_registry 5/5、e2e_model 29/29、p4_evidence 8/8、guard **209/209**（failures=0 errors=0）、preflight **65/65**、conv `--local-only` 9/9、p1_lowering_extra 65/65、py_compile 0 err、QA **26/26**（FAILS []，38.1s）。
- 兼容性：`pad_rank4_modes` 49/49、`pad1d_modes` 120/120、`pad1d` 65/65 确认 R107/R106 未退化；`prod1d`/`reduce_ncl1d`/`in1d`/`gemm_transa*` 全过，确认 R105–R102 未退化；`lowering` 311/311、`IR` 36/36 确认无回归；`gmp1d` 76/76（旧负例随 Q15 转为正例）。

## 6. 计数（`tools/xmnpu_doc_counts.py` 实测）

**口径**：`root/tools` 顶层 `*.py`（非递归）；`root/notes` 顶层 `*.md` 与顶层全部文件；`sdk/xmnpu` 的 `tracked`（`git ls-files`）vs `disk`（`os.walk` 含 ignored）vs `du`（`du -sb` 含目录 inode）；字节为 st_size 表观字节。

- **worktree（同步提交，`--root .../flash_integration_r108`）**：`tools_top_level_py` **315**（R107 为 314；+1 新测试 `test_xmnpu_onnx_transpose_ncl1d.py`）；`notes_md` **410**（R107 408；+2：`xmnpu-p1-ncl1d-transpose.md`、本同步记录），`notes_top_level_files` **413**（410 md + 3 txt）；`sdk_xmnpu.tracked` **870** files / 21,816,947 B（R107 867 / 21,749,111 B；+3 新文件：`tools/test_xmnpu_onnx_transpose_ncl1d.py`、`notes/xmnpu-p1-ncl1d-transpose.md`、`notes/xmnpu-p3-sdk-sync-20261228-r108.md`，另 lowering/`test_xmnpu_lowering`/`gmp1d`/README/CHANGELOG/状态/验收/计数笔记更新）；worktree `disk` == `tracked`（870 / **21,816,947** B，检出仅含 tracked）；`du_bytes` **21,859,927** B（含目录 inode）。
- **main（ff 到同步提交后实测）**：`sdk_xmnpu.tracked` **870** / **21,816,947** B；`disk` **1,602** files / **300,230,310** B（diff **732** files / **278,413,363** B 为 `sdk/xmnpu/artifacts/`、`out/` 等 gitignore 构建产物）；`du_bytes` **300,298,222** B（比纯文件字节和多目录 inode 开销）。`tools`/`notes` 计数与 worktree 一致（315 / 410 / 413）。
- 交叉校验：`tools/xmnpu_doc_counts.py --json` 的 tracked/disk/du 与 `git ls-files -z -- sdk/xmnpu`、`find sdk/xmnpu`、`du -sb sdk/xmnpu` 一致；SDK 镜像文件用 `cmp` 核对与根文件字节一致。历史快照（R107 的 867/21,749,111 B、main 1599/300,162,474 B 等）按项目惯例保留为历史，不随活仓库回改。

## 7. 限制与遗留

- **仅主机/离线**：Q15 为 P1 主机 lowering（`interpret` 对拍），未做 plan/ELF 生成与真机执行验证；不触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。后续真机验证需单独排期并持锁。
- **能力边界**：仅 rank-3、仅 `perm=[0,2,1]`（NCL↔NLC）、仅 f16 静态；其他 perm/rank/布局/动态/f32/f64 保持既有或 fail-closed；未做训练/反向/动态 shape/多输出；无新 ELF/kernel/plan ABI。
- **零拷贝不变量**：NCL 物理 NHWC `[N,1,L,Cp]` 与 NLC 物理 `[N,L,Cp]` 逐字节相同；若未来物理布局改变须同步更新两个助手与测试。
- **验收结论不变**：Path C 口径；验收 2 PASS、3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。
- **提交链**：`0ffa1d7`（R107 同步）→ `840a0fb`（cherry-pick `414f3f7`，Q15 lowering/测试/笔记）→ `480ae98`（Round108 测试适配 gmp1d）→ 文档/SDK 同步提交（本文件 worktree 实测回填）→（如需要）main ff 后校准提交。main 以 ff-only 前进（不 push），最终 main/worktree clean；本文件与 SDK 镜像字节一致。
