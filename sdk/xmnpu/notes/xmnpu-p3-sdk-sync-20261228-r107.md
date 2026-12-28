# Round 107：Q14 P1 rank-4 NCHW `[N,C,H,W]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅空间 H/W）集成与 SDK/文档同步（2026-12-28，flash/integrate-r107）

> 日期 2026-12-28；分支 `flash/integrate-r107`；工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r107`；基线 main `e2df43f`（Round 106 同步提交，保留 Round80–R106 全部内容）；源分支 `qwen/pad-rank4` 提交 `5cf5bbb`（基于 `74ab676` = Round 105 校准提交；未含 R106 同步）；TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r107`；日志 `.tmp_flash_r107/logs`；**仅主机/离线（无设备/adb/su/NPU）**；不改验收口径/阈值/guard/preflight/默认行为/ELF/内核库/模型注册表结论；不 push。

## 1. 背景与集成

- Round 107 集成 Q14（P1 rank-4 NCHW `[N,C,H,W]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`，仅空间 H/W）与文档/SDK 同步。源分支 `qwen/pad-rank4` 基于 `74ab676`（Round 105 校准提交），**不含 R106 同步提交**；本轮只 cherry-pick 源提交 `5cf5bbb`，**不带源分支基线历史**。
- cherry-pick：lead 已预 cherry-pick `5cf5bbb` 到 `e2df43f` 之上为 `0574cfc`，与 R106（rank-3 NCL Pad edge/nonzero）**无冲突**；`git show --stat 0574cfc` = 5 files +606/-12。另加 Round107 测试适配提交 `216e5f3`：`tools/test_xmnpu_onnx_pad1d_modes.py` +14/-11 —— R106 时代 rank-4 edge/nonzero 整体拒绝的负例随 Q14 失效，改为 rank-4 **N pad（edge）**与 **C pad（nonzero）**两类 fail-closed `E_LOWERING` 负例并修正输出 shape；不改 lowering/行为/阈值。
- 集成后**代码/测试** diff vs `e2df43f` 恰 **6 files +620/-23**：`tools/xmnpu_lowering.py` +51/-5（rank-4 NCHW Pad 分支新增 edge/nonzero 路径与诊断）、`tools/xmnpu_ops.py` +84（新增主机 interpret 原语 `pad_edge_f16`/`pad_edge`）、`tools/test_xmnpu_lowering.py` +8/-7（`pad_edge_diag`/`pad_cval_diag` 改为断言 N/C pad≠0 拒绝）、新建 `tools/test_xmnpu_onnx_pad_rank4_modes.py` 378 行（49 项）、新建 `notes/xmnpu-p1-pad4d-modes.md` 85 行（Q14 笔记）、`tools/test_xmnpu_onnx_pad1d_modes.py` +14/-11（测试适配）。`xmnpu_ir.py`、importer、registry、内核库、ELF/ABI、guard/preflight、阈值、默认行为均未改；`LOWERING_OPS` 49、IR registry 87 不变。
- **R106/R105/R104/R103/R102/R101 保留**：R106 Q13 rank-3 NCL Pad edge/nonzero（`pad1d_modes` 120/120）、R105 Q12 ReduceProd（`prod1d` 171/171）、R104 Q11 ReduceMean/Sum/Max/Min（`reduce_ncl1d` 460/460）、R103 Q10 InstanceNormalization（`in1d` 45/45）、R102 动态 Gemm `transA=1`（`gemm_transa_dynamic` 23/23 worst `max_err=0.006886`；`gemm_transa` 63/63）、R101 Q8 计数工具与 ULP smoke 修复、R80–R106 文档/SDK 同步内容不变。
- **文档/SDK 同步**：新增本同步记录、Q14 笔记 `notes/xmnpu-p1-pad4d-modes.md`（含 R107 集成注）；更新根 `README.md`、`notes/xmnpu-toolchain-status.md` §161、`notes/xmnpu-v1-acceptance.md` 顶部 Round 107 注、`notes/xmnpu-p4-doc-count-tool.md` 实测快照；SDK 镜像 `sdk/xmnpu/` 的 README、CHANGELOG、`tools/xmnpu_lowering.py`、`tools/xmnpu_ops.py`、`tools/test_xmnpu_lowering.py`、`tools/test_xmnpu_onnx_pad1d_modes.py`、`tools/test_xmnpu_onnx_pad_rank4_modes.py`（新）、`notes/xmnpu-p1-pad4d-modes.md`（新）、`notes/xmnpu-p3-sdk-sync-20261228-r107.md`（新）、状态/验收/计数笔记（`cmp`/`diff` 字节一致，见 §6）。

## 2. 本轮改动

### 2.1 能力（`tools/xmnpu_lowering.py` +51/-5、`tools/xmnpu_ops.py` +84；Stage A 主机 lowering）

- ONNX `Pad`（opset 13–17 推理）rank-4 **NCHW** `[N,C,H,W]` f16、静态 shape、`pads` 长度 8（NCHW 顺序 `[n0,c0,h0,w0,n1,c1,h1,w1]`），**仅空间 H/W 正 pad、N/C pad 必须为 0**：
  - `mode="edge"`（`tools/xmnpu_lowering.py:4629` 分支）：N/C pad≠0 → `E_LOWERING`；调用新增主机 interpret 原语 `xmnpu_ops.pad_edge(self, buf, out_buf, N, H, W, Cp, pt=pt, pl=pl, pb=pb, pr=pr, dtype="f16")`。`tools/xmnpu_ops.py` 新增 `pad_edge_f16`（`OPS` 注册、`expand_ir` 分发、`pad_edge` helper 及 `_edge_map`/`_expand_pad_edge`）：`_edge_map(nd, out_len, dim, left)` 用 `clamp(o-left, 0, dim-1)` 做边界复制（任意非负 pad 合法，无 reflect 的 `pad<dim` 限制）；`_expand_pad_edge` 复用既有 `_horizontal_copy_chunks`/`_vertical_copy_chunks`（gather 列块 K≤32 + copy2d）展开；要求 row 16B 对齐（C%8==0）；**主 host interpret 原语，不入设备 ELF**。
  - `mode="constant"` 且 `constant_value!=0`（`tools/xmnpu_lowering.py:4648` 分支）：N/C pad≠0 → `E_LOWERING`；`cvf` 非有限（NaN/Inf）→ `E_LOWERING`；`cv` 来源为 input2（scalar 常量张量，dtype 匹配 data）或 legacy `value` 属性，`cvf=float(np.float16(cv))` 归一到 f16；输出 buffer 先以 `_materialize_scalar(cvf, OH*OW*Cp)` 填 cv，对每个 N 用 copy2d 把上/下/左/右四个空间条带填入（`rows=pt/pb/pl/pr` 组合），内部有效区由下方既有 copy2d 拷贝（N/C pad=0 故 `pc0=pc1=0`）；通道 padding `[C,Cp)` 由零初始化保持 0。
  - `constant_value==0` 原 copy2d 路径与 `reflect`、rank-4 既有 Layout/ready 元数据逐字节不变；**rank-3 NCL 分支（R106 edge/nonzero）未触碰**；错误文案由 "constant 0/reflect only" 改为 "constant/reflect/edge only"。
- **重要前端限制（ONNX 规范/既有 importer，非本 lowering 缺陷）**：ONNX opset 13–17 的 Pad **不接受 `constant_value` 属性**（onnx 1.24.0 checker 拒绝；importer `check_attrs(("mode","pads","value"))` 同样拒绝）。非零常量须用 **cv 输入（input 2，scalar 常量张量）** 或 legacy `value` 属性表达，且二者均须跳过 `onnx.checker`（`use_checker=False`）才能 import。若上游模型使用 `constant_value` 属性，importer 将拒绝。
- **fail-closed**（`E_LOWERING`/`E_ATTR_VALUE`/`E_SHAPE_INFER`/`E_DTYPE`，不静默降级）：edge 且 N/C pad≠0、constant≠0 且 N/C pad≠0、cv 非有限；负 pads（importer `E_ATTR_VALUE`）；mode=linear/其他；reflect 且 N/C pad≠0；rank-5；非 f16 / 动态 shape。
- **无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**。

### 2.2 测试与笔记

- 新增自包含测试 `tools/test_xmnpu_onnx_pad_rank4_modes.py`（378 行，**49/49 PASS**；独立 numpy f16 参考，无 ONNX ReferenceEvaluator 依赖；TOL_PAD=1e-6、TOL_CHAIN=1e-2；全用例最大误差 **0.000976562**（链式 Conv2D f16 舍入；纯 pad 误差 0））：edge 对称 `[1,1,1,1]`/四边非对称 `[2,1,0,2]`/C=16、17/单侧/N=2；constant_value≠0 正 1.5、负 -2.5、0.5、f16max 65504、f16min -65504、0.1、legacy `value` 属性 2.5、非对称 -3.25；既有 constant0 spatial/all_dims（含 N/C pad）与 reflect 回归；Conv2D(3x3)→Pad(edge)→Relu、Conv2D→Pad(cval2.5)→Add 链；负例：edge/cval 的 N pad 与 C pad、负 pad、linear、reflect N pad、rank5、动态 shape。
- `tools/test_xmnpu_lowering.py` 更新（+8/-7）：`pad_edge_diag`/`pad_cval_diag` 从「整体拒绝」改为断言 N/C pad≠0 拒绝；**311/311 PASS**。
- `tools/test_xmnpu_onnx_pad1d_modes.py` 测试适配（`216e5f3`，+14/-11）：rank-4 负例改为 N pad（edge，`[1,0,0,0,1,0,1,0]`，输出 `[3,3,5,4]`）与 C pad（nonzero，`[0,1,1,0,1,0,1,0]`，输出 `[2,4,6,4]`）两类 `E_LOWERING`；**120/120 PASS**（最大误差 0.009470）。
- 设计笔记 `notes/xmnpu-p1-pad4d-modes.md`（85 行，Q14 语义/支持矩阵/实现/fail-closed/测试/限制；R107 追加 §5 集成记录）。

### 2.3 未改项

- 未改 `tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`、模型注册表/队列、内核库、ELF/ABI、plan、guard/preflight/阈值/默认行为/QA/waiver；rank-3 NCL / rank-3 NLC / rank-2 NC Pad、rank-4 `constant==0`/`reflect` 行为不变；R106–R102 行为不变。

## 3. 复审要点

- **实现复用而非新建内核**：edge 走 `pad_edge_f16` 主机原语（`_edge_map` clamp + 既有 gather(列块 K≤32)/copy2d 展开）；constant≠0 复用 `_materialize_scalar` 常量缓冲 + copy2d；未新增设备 kernel/ELF/plan ABI。
- **padding 安全**：edge `_expand_pad_edge` 走整行 gather/copy，输出通道 padding 由展开逻辑按 Cp 处理；constant≠0 常量条带写入 `OH*OW*Cp` 整行、内部有效区按 Cp 拷贝，通道 padding 保持 0；测试逐用例校验 pad 区与链式误差。
- **既有路径保持**：rank-4 分支仅在 `mode` 分发中新增 `edge` 与 `constant!=0` 子分支，`constant==0`/`reflect` 代码逐行未改；rank-3 NCL 分支未触碰（`pad1d` 65/65、`pad1d_modes` 120/120 回归证实）；`LOWERING_OPS` 49、IR registry 87 不变。
- **fail-closed**：见 §2.1；结构化错误码，不崩溃/不静默；N/C pad≠0 与非有限 cv 显式 `E_LOWERING`。
- **限制**：仅 rank-4 NCHW、仅空间 H/W 轴（N/C pad 必须 0）、正 pad、静态 shape、f16；ONNX opset 13–17 不接受 `constant_value` 属性（用 cv 输入或 legacy `value`，需 `use_checker=False`）；**仅 Stage A 主机 lowering（`interpret` 对拍），未真机验证，不得写 device proven**。

## 4. 证据与验收状态

- **Q14 测试**：`tools/test_xmnpu_onnx_pad_rank4_modes.py` **49/49 PASS**（最大误差 `0.000976562`）；`tools/test_xmnpu_onnx_pad1d_modes.py` **120/120 PASS**（`0.009470`）；`tools/test_xmnpu_onnx_pad1d.py` **65/65**；`tools/test_xmnpu_lowering.py` **311/311**；`tools/test_xmnpu_ir.py` **36/36**。
- **全量主机回归**：见 §5；**36 测试脚本 + `py_compile` + QA 26/26 全 RC=0**；prod1d 171/171、reduce_ncl1d 460/460、in1d 45/45、bn1d 41/41、gemm_transa_dynamic 23/23、gemm_transa 63/63、guard 209/209、preflight 65/65 通过；ULP `ulp_report` worktree 23/23（条件 SKIP）、main ff 后真实 npz 23/23。
- **验收口径/结论不变**（沿用 ULP Path C 顶部裁定）：验收 2 **PASS（Path C 口径）**、验收 3/4 **PARTIAL**；Gate M1 **PASS**；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。本轮**仅主机/离线，未触设备，无新真机结论，不得写 device proven**。

## 5. 主机回归（Round 107 集成后，全绿）

- 环境：工作树 `.tmp_flash_r107`，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r107`，`tools/mlvenv/bin/python`；日志 `.tmp_flash_r107/logs`；fixtures 仅临时只读 symlink：`models/prepared`（23 onnx）、`models/golden`（27 npz）、`tools/fsr4/tests`（4 npz，先 `mkdir` 后逐文件链接），跑后删除、未入库；`models/reports/p4_robustness.json` 未变；全部 **RC=0**。
- **36 测试脚本 + py_compile + QA 26/26**：pad_rank4_modes **49/49**（最大误差 0.000976562）、pad1d_modes **120/120**（0.009470）、pad1d **65/65**（0.011920）、lowering **311/311**、ir **36/36**、conv `--local-only` **9/9**、p1_lowering_extra **65/65**、conv_batch 15/15、conv1d 13/13、conv1d_batch 19/19、in1d **45/45**、bn1d **41/41**、reduce_ncl1d **460/460**、prod1d **171/171**、pool1d 148/148、pool1d_ext 139/139、gap1d 111/111（max_abs 0.000464）、gmp1d 76/76、globalmaxpool 86/86、io_ncl1d 52/52、softmax 25/25、resize 36/36、bcast 35/35（0.013078）、bcast_pos 40/40（0.011019）、slice1d 38/38、split1d 33/33、concat1d 32/32（纯 0，链式 0.00096488）、gemm_transa_dynamic **23/23**（worst 0.006886）、gemm_transa 63/63、doc_counts 15/15、ulp_report 23/23（worktree 条件 SKIP；main 真实 npz 23/23）、e2e_registry 5/5、e2e_model 29/29、p4_evidence 8/8、guard **209/209**（failures=0 errors=0）、preflight **65/65**、py_compile 0 err、QA **26/26**（FAILS []，39.7s）。
- 兼容性：`pad1d` 65/65 与 `pad1d_modes` 120/120 确认 R106 rank-3 NCL edge/nonzero 未退化；`prod1d` 171/171、`reduce_ncl1d` 460/460、`in1d` 45/45、`gemm_transa*` 全过，确认 R105/R104/R103/R102 行为未退化；`lowering` 311/311、`IR` 36/36 确认无回归。

## 6. 计数（`tools/xmnpu_doc_counts.py` 实测）

**口径**：`root/tools` 顶层 `*.py`（非递归）；`root/notes` 顶层 `*.md` 与顶层全部文件；`sdk/xmnpu` 的 `tracked`（`git ls-files`）vs `disk`（`os.walk` 含 ignored）vs `du`（`du -sb` 含目录 inode）；字节为 st_size 表观字节。

- **worktree（同步提交，`--root .../flash_integration_r107`）**：`tools_top_level_py` **314**（R106 为 313；+1 新测试 `test_xmnpu_onnx_pad_rank4_modes.py`）；`notes_md` **408**（R106 406；+2：`xmnpu-p1-pad4d-modes.md`、本同步记录），`notes_top_level_files` **411**（408 md + 3 txt）；`sdk_xmnpu.tracked` **867** files / **21,749,111** B（R106 864 / 21,682,070 B；+3 新文件：`tools/test_xmnpu_onnx_pad_rank4_modes.py`、`notes/xmnpu-p1-pad4d-modes.md`、`notes/xmnpu-p3-sdk-sync-20261228-r107.md`，另 lowering/ops/`test_xmnpu_lowering`/旧 pad 测试/README/CHANGELOG/状态/验收/计数笔记更新）；worktree `disk` == `tracked`（867 / **21,749,111** B，检出仅含 tracked）；`du_bytes` **21,791,901** B（含目录 inode）。
- **main（ff 到同步提交后实测）**：`sdk_xmnpu.tracked` **867** / **21,749,111** B；`disk` **1599** files / **300,162,474** B（差 732 文件 / 278,413,363 B 为 `sdk/xmnpu/artifacts/`、`out/` 等 gitignore 构建产物，与 R106 相同）；`du_bytes` **300,230,386** B（比纯文件字节和多 67,912 B 目录 inode 开销；R106 为 67,730 B，新增 3 个文件使 `sdk/xmnpu/tools` 目录 +68 B、`sdk/xmnpu/notes` 目录 +114 B）。`tools`/`notes` 计数与 worktree 一致（314 / 408 / 411）。
- 交叉校验：`tools/xmnpu_doc_counts.py --json` 的 tracked/disk/du 与 `git ls-files -z -- sdk/xmnpu`、`find sdk/xmnpu`、`du -sb sdk/xmnpu` 一致；SDK 镜像文件用 `cmp` 核对与根文件字节一致。历史快照（R106 的 864/21,682,070 B、main 1596/300,095,433 B 等）按项目惯例保留为历史，不随活仓库回改。

## 7. 限制与遗留

- **仅主机/离线**：Q14 为 P1 主机 lowering（`interpret` 对拍），未做 plan/ELF 生成与真机执行验证；不触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。后续真机验证需单独排期并持锁。
- **能力边界**：仅 rank-4 NCHW `[N,C,H,W]`、仅空间 H/W 轴、N/C pad 必须为 0、正 pad、静态 shape、f16；rank-3 NCL / NLC / rank-2 / rank-5、edge/nonzero 带 N/C pad、非有限 cv 显式拒绝；未做训练/反向/动态 shape/多输出。
- **ONNX 前端限制**：opset 13–17 不接受 `constant_value` 属性，非零常量须用 cv 输入（input 2）或 legacy `value` 属性且 `use_checker=False`；`constant_value` 属性的模型会被 importer 拒绝（既有行为，未改）。
- **验收结论不变**：Path C 口径；验收 2 PASS、3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。
- **提交链**：`e2df43f`（R106 同步）→ `0574cfc`（cherry-pick `5cf5bbb`，Q14 lowering/ops/测试/笔记）→ `216e5f3`（Round107 测试适配 pad1d_modes）→ 文档/SDK 同步提交（本文件 worktree 实测回填）→（如需要）main ff 后校准提交。main 以 ff-only 前进（不 push），最终 main/worktree clean；本文件与 SDK 镜像字节一致。
