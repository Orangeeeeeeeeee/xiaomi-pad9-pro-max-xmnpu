# Round 106：Q13 P1 rank-3 NCL `[N,C,L]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅 L 轴）集成与 SDK/文档同步（2026-12-28，flash/integrate-r106）

> 日期 2026-12-28；分支 `flash/integrate-r106`；工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r106`；基线 main `74ab676`（Round 105 校准提交，保留 Round80–R105 全部内容）；源分支 `qwen/pad-edge-const @ 80785a3`（父 `93e4195` = Round 104 校准提交，已在 main；1 commit，4 files +666/-29；源分支未含 R105 同步）；TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r106`；日志 `.tmp_flash_r106/logs`；**仅主机/离线（无设备/adb/su/NPU）**；不改验收口径/阈值/guard/preflight/默认行为/ELF/内核库/模型注册表结论；不 push。

## 1. 背景与集成

- Round 106 集成 Q13（P1 rank-3 NCL `[N,C,L]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`，仅 L 轴）与文档/SDK 同步。源分支 `qwen/pad-edge-const` 基于 `93e4195`（Round 104 校准提交），**不含 R105 集成同步提交**；本轮只 cherry-pick 源提交 `80785a3`（lowering + Q13 新测试 + 旧测试更新 + 笔记更新），**不带源分支基线历史**。
- cherry-pick：`git cherry-pick 80785a3` 与 `74ab676` **自动合并无冲突** → worktree 提交 `09f192f`；`py_compile` 通过。
- 集成后 diff vs `74ab676` 恰 **4 files +666/-29**：`tools/xmnpu_lowering.py` +90/-18（rank-3 NCL Pad 分支新增 edge/constant_value!=0 路径）、`tools/test_xmnpu_onnx_pad1d.py` +9/-7（负例改为 pads 含 N/C pad 仍拒绝）、新建 `tools/test_xmnpu_onnx_pad1d_modes.py` 492 行（120 项）、`notes/xmnpu-p1-pad1d.md` +75/-4（Q13 笔记 + R106 集成记录）。`xmnpu_ir.py`、importer、registry、内核库、ELF/ABI、guard/preflight、阈值、默认行为均未改；`LOWERING_OPS` 49、IR registry 87 不变。
- **R105/R104/R103/R102 保留**：R105 Q12 rank-3 NCL 长度轴 ReduceProd（`reduceprod_ncl1d` 171/171）、R104 Q11 ReduceMean/Sum/Max/Min（`reduce_ncl1d` 460/460）、R103 Q10 InstanceNormalization rank-3 NCL（`in1d` 45/45）、R102 动态 Gemm `transA=1`（`gemm_transa_dynamic` 23/23 worst `max_err=0.006886`；`gemm_transa` 63/63）、R101 计数工具、R80–R105 文档/SDK 同步内容不变。
- **文档/SDK 同步**：新增本同步记录；更新根 `README.md`、`notes/xmnpu-toolchain-status.md` §160、`notes/xmnpu-v1-acceptance.md` 顶部 Round 106 注、`notes/xmnpu-p1-pad1d.md` 集成注、`notes/xmnpu-p4-doc-count-tool.md` 实测快照；SDK 镜像 `sdk/xmnpu/` 的 README、CHANGELOG、lowering、新测试、旧测试更新、笔记与状态/验收/计数笔记（`cmp`/`diff` 字节一致，见 §6）。

## 2. 本轮改动

### 2.1 能力（`tools/xmnpu_lowering.py` +90/-18；Stage A 主机 lowering）

- ONNX `Pad`（opset 13–17 推理）rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）**仅 L 轴、N/C pad=0** 扩展（在 R91 既有 `constant`(0)/`reflect`(仅 L 轴) 基础上）：
  - `mode="edge"`：`edge_idx=[0]*pl0+arange(L)+[L-1]*pl1`；按 `_EDGE_K_MAX=32` 分 band（`bands=(OL+31)//32`）复用既有 `gather` 内核（`outer=N, D=L, inner=Cp, K=cnt`，`stats["gather_nodes"]+=1`）生成 `tmp`，再逐 batch `copy2d` 写入输出 NHWC；上限 `N>60000 or bands*(N+1)>4096` → `E_LOWERING`。
  - `mode="constant"` 且 `constant_value!=0`：有效区逐 batch copy2d；pad 区用 `_materialize_scalar(cvf, max(pl0,pl1)*C)` 常量缓冲逐 batch `copy2d` **仅写有效通道 `C`**，通道 padding `[C,Cp)` 保持 0；上限 `N>4096 or pl0+pl1>65535` → `E_LOWERING`。
  - `constant_value==0` 原 copy2d 路径与 `reflect`、rank-4 NCHW / rank-3 NLC / rank-2 NC / rank-5 Pad 逐字节不变；输出保持 ncl1d lifted-ready 元数据。
- **fail-closed**（`E_LOWERING`/`E_ATTR_VALUE`/`E_SHAPE_INFER`/`E_DTYPE`，不静默降级）：edge/nonzero 带 N/C pad；rank-4 NCHW / rank-3 NLC / rank-2 NC 的 edge/nonzero；rank-5；f64；动态 shape；负 pads；`constant_value` 多元素/f64；图节点上限。
- **无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**。

### 2.2 测试与笔记

- 新增自包含测试 `tools/test_xmnpu_onnx_pad1d_modes.py`（492 行，**120/120 PASS**；独立 numpy fp32 参考 + ONNX ReferenceEvaluator 交叉验证 + `GC.interpret` 对拍，pad 区逐位校验）：C=5/8/16/17（Cp 对齐/非对齐）、L=1/3/7、N=2、双侧非对称/单侧 pad、Conv1d→Pad→Relu/Add/BN1d 链、edge/constant!=0/constant==0/reflect 组合、16 项 fail-closed 负例；全用例最大误差 **0.009470**（atol=2e-2），pad 区 maxdev 0。
- 旧测试 `tools/test_xmnpu_onnx_pad1d.py` 更新（+9/-7）：负例改为 pads 含 N/C pad 仍拒绝；**65/65 PASS**。
- 设计笔记 `notes/xmnpu-p1-pad1d.md` 更新（+75/-4）：Q13 edge/constant_value!=0 语义、fail-closed 表、上限、测试、回归、限制、复现；本轮追加 §8 集成注。

### 2.3 未改项

- 未改 `tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`、`tools/xmnpu_ops.py`、模型注册表/队列、内核库、ELF/ABI、plan、guard/preflight/阈值/默认行为/QA/waiver；rank-4 NCHW / rank-3 NLC / rank-2 NC / rank-5 Pad、`constant==0`/`reflect` 行为不变；R105–R102 行为不变。

## 3. 复审要点

- **实现复用而非新建内核**：edge 复用既有 `gather` 内核（按 band 切 K≤32）+ `copy2d`；constant!=0 复用 `_materialize_scalar` 常量缓冲 + `copy2d`；未新增 kernel/ELF/plan ABI。
- **padding 安全**：gather 的 `inner=Cp` 覆盖整行，输出 `Cp_out` 行宽，逐 batch 写入；constant!=0 仅写有效通道 `C`，通道 padding `[C,Cp)` 保持 0；测试逐用例校验 pad 区与通道 padding。
- **既有路径保持**：rank-4/NLC/rank-2 Pad 分支未改（lowering 311/311、IR 36/36、pad1d 65/65 回归证实）；`LOWERING_OPS` 49、IR registry 87 不变；rank-3 NCL 分支仅由 `ncl1d` 标记与 `rank==3` 限定。
- **fail-closed**：见 §2.1；结构化错误码，不崩溃/不静默；超限（N、bands*(N+1)、pl0+pl1）显式 `E_LOWERING`。
- **限制**：仅 rank-3 NCL `[N,C,L]`、仅 L 轴（N/C pad 必须 0）、静态 shape、f16；`edge` band 上限与 `constant!=0` 行/批上限；**仅 Stage A 主机 lowering（`interpret` 对拍），未真机验证，不得写 device proven**。

## 4. 证据与验收状态

- **Q13 测试**：`tools/test_xmnpu_onnx_pad1d_modes.py` **120/120 PASS**（16 项 fail-closed 负例；全用例最大误差 `0.009470`，pad 区逐位 0）；`tools/test_xmnpu_onnx_pad1d.py` **65/65 PASS**。
- **全量主机回归**：见 §5；**30 测试脚本 + `py_compile` + QA 26/26 全 RC=0**；prod1d 171/171、reduce_ncl1d 460/460、in1d 45/45、gemm_transa_dynamic 23/23、gemm_transa 63/63、lowering 311/311、IR 36/36、guard 209/209、preflight 65/65 通过；ULP `ulp_report` 23/23。
- **验收口径/结论不变**（沿用 ULP Path C 顶部裁定）：验收 2 **PASS（Path C 口径）**、验收 3/4 **PARTIAL**；Gate M1 **PASS**；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。本轮**仅主机/离线，未触设备，无新真机结论，不得写 device proven**。

## 5. 主机回归（Round 106 集成后，全绿）

- 环境：工作树 `.tmp_flash_r106`，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r106`，`tools/mlvenv/bin/python`；fixtures 仅临时只读 symlink：`models/prepared`（23 onnx）、`models/golden`（27 npz）、`tools/fsr4/tests`（4 npz），跑后删除、未入库；`models/reports/p4_robustness.json` 已 `git checkout --` 还原；全部 **RC=0**。
- **30 测试脚本 + py_compile + QA 26/26**：pad1d_modes **120/120**（最大误差 0.009470）、pad1d **65/65**、lowering **311/311**、ir **36/36**、conv1d 13/13、bn1d 41/41、p1_lowering_extra 65/65、reduce_ncl1d **460/460**、prod1d **171/171**、in1d **45/45**、gap1d 111/111（max_abs 0.000464）、gmp1d 76/76、conv_batch 15/15、conv1d_batch 19/19、pool1d 148/148、pool1d_ext 139/139（max 0.000890）、softmax 25/25、resize 36/36、globalmaxpool 86/86、io_ncl1d 52/52、gemm_transa_dynamic **23/23**（worst 0.006886）、gemm_transa 63/63、doc_counts 15/15、ulp_report 23/23、e2e_registry 5/5、e2e_model 29/29、p4_evidence 8/8、guard **209/209**（failures=0 errors=0）、preflight **65/65**、py_compile 0 lines、QA **26/26**（FAILS []，37s）。
- 兼容性：`pad1d` 65/65 与 R105 `prod1d` 171/171、R104 `reduce_ncl1d` 460/460、R103 `in1d` 45/45、R102 `gemm_transa*` 全过，确认 R105/R104/R103/R102 行为未退化；`lowering` 311/311、`IR` 36/36 确认无回归。

## 6. 计数（`tools/xmnpu_doc_counts.py` 实测）

**口径**：`root/tools` 顶层 `*.py`（非递归）；`root/notes` 顶层 `*.md` 与顶层全部文件；`sdk/xmnpu` 的 `tracked`（`git ls-files`）vs `disk`（`os.walk` 含 ignored）vs `du`（`du -sb` 含目录 inode）；字节为 st_size 表观字节。

- **worktree（同步提交，`--root .../flash_integration_r106`）**：`tools_top_level_py` **313**（R105 为 312；+1 新测试）；`notes_md` **406**（R105 405；+1 本同步记录），`notes_top_level_files` **409**（406 md + 3 txt）；`sdk_xmnpu.tracked` **864** files / **21,682,070** B（R105 862 / 21,618,443 B；+2 新文件：`tools/test_xmnpu_onnx_pad1d_modes.py`、`notes/xmnpu-p3-sdk-sync-20261228-r106.md`，另 lowering/旧测试/p1 笔记/README/CHANGELOG/状态/验收/计数笔记更新）；worktree `disk` == `tracked`（864 / **21,682,070** B，检出仅含 tracked）；`du_bytes` **21,724,678** B（含目录 inode）。
- **main（ff 到同步提交后）**：`sdk_xmnpu.tracked` **864** / **21,682,070** B；`disk` **1596** files / **300,095,433** B（差 732 文件、约 278MB（278,413,363 B）为 `sdk/xmnpu/artifacts/`、`out/` 等 gitignore 构建产物）；`du_bytes` **300,163,163** B（比纯文件字节和大 67KB 级目录 inode 开销）。`tools`/`notes` 计数与 worktree 一致（313 / 406 / 409）。
- 交叉校验：`git ls-files -z -- sdk/xmnpu` 计数与 bytes、`find sdk/xmnpu`、`du -sb sdk/xmnpu` 与工具字段一致；SDK 镜像文件用 `cmp`/`diff` 核对与根文件字节一致。历史快照（R105 的 862/21,618,443 B、main 1594/300,031,806 B 等）按项目惯例保留为历史，不随活仓库回改。

## 7. 限制与遗留

- **仅主机/离线**：Q13 为 P1 主机 lowering（`interpret` 对拍），未做 plan/ELF 生成与真机执行验证；不触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。后续真机验证需单独排期并持锁。
- **能力边界**：rank-3 NCL `[N,C,L]`、仅 L 轴（N/C pad 必须 0）、`mode=edge` 与 `mode=constant`（`constant_value!=0`，f32 标量）、静态 shape、f16；rank-4/NLC/rank-2/rank-5 与 edge/nonzero 带 N/C pad 显式拒绝；未做训练/反向/动态 shape/多输出。
- **验收结论不变**：Path C 口径；验收 2 PASS、3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。
- **提交链**：`74ab676`（R105 校准）→ `09f192f`（cherry-pick `80785a3`，lowering + Q13 新测试 + 旧测试 + 笔记）→ 文档/SDK 同步提交（本文件 worktree 实测回填）→（如需要）计数校准提交。main 以 ff-only 前进（不 push），最终 main/worktree clean；本文件与 SDK 镜像字节一致。
