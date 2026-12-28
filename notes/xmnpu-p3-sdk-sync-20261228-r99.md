# Round 99：P1 Gemm transA=1 常量 A 主机 lowering 集成与 SDK 同步记录（2026-12-28，flash/integrate-r99）

> 日期：2026-12-28 · 分支/worktree：`flash/integrate-r99`（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r99`） · 基线 main `c626990`（Round 98 校准提交 = Round 98 集成 `2fff8d9` + 计数校准；含 Q5 `b136f42` Pool1d dilation/ceil 扩展） · TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r99` · **仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不得写 device proven。

## 1. 背景与集成

- 源分支：`qwen/gemm-transa` @ `064c664`（基于 `69212df`）；只 cherry-pick `2a0ee21`（lowering：`_attr_bool01` + Gemm 常量 A transA=1 物化 A^T）→ 本 worktree 提交 `9a5803e`，与 `064c664`（新 `tools/test_xmnpu_onnx_gemm_transa.py` 63 项 + `notes/xmnpu-p1-matmul-batch.md` 追加）→ 提交 `6509f04`；两提交无冲突自动应用；**未带源分支基线历史**；保留 main 的 R98/Q5 `xmnpu_lowering.py` 改动、`LOWERING_OPS["Pool"]` 等全部既有内容。
- 复核：diff vs `c626990` 恰为 3 files +656/-20：`tools/xmnpu_lowering.py` +79/-20、`tools/test_xmnpu_onnx_gemm_transa.py` 477 行新建（diffstat +477）、`notes/xmnpu-p1-matmul-batch.md` +100/-0；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/内核库/ELF/guard/preflight 未改；IR registry 87、`LOWERING_OPS` 49 不变。

## 2. 本轮改动

- `tools/xmnpu_lowering.py`（+79/-20）：
  - 新增 `_attr_bool01(attrs, key, node, out)`：严格布尔整型读取（`bool` 与 int `0/1` 接受；缺省 0；其它值如 `2`/`-1`/`1.0`/`"1"`/`None`/tuple/list 一律 `E_ATTR_VALUE`，绝不静默当成 0/1）；`_lower_gemm` 的 `transA`/`transB` 经它读取（MatMul 恒 0/0）。
  - `_lower_gemm`：仅 `transA=1`、rank-2、A 为常量（initializer/Constant/常量折叠子图）时，要求 A shape `(K, M)`，物化 `A^T` 为物理 NLC rank-2 f16 缓冲 `phys_a=zeros((M, _align(K)), f16)`（通道零填充；`_hex_buf` 内容寻址 + `logical_shape=(M,K)`），复用既有 rank-2 Gemm / 1x1-conv GEMM 路径；`alpha` 作用在权重（与 transA=0 的 f16 舍入语义一致），`beta`/`C` 支持矩阵与 transA=0 一致。
  - 动态 A + `transA=1` → `E_LOWERING`（消息含 `transA=1 requires A to be a constant initializer (dynamic A with transA=1 is unsupported)`，hint：主机侧 Transpose 常量折叠或给 `[M,K]` + transA=0）；`transA=1` 常量 A 非 rank-2 / shape 不兼容 → `E_SHAPE_INFER`（防御）。
  - `transA=0` Gemm 与 MatMul 路径不移除/不改写；`LOWERING_OPS["Gemm"]` 仅更新 strategy 说明文字。
- `tools/test_xmnpu_onnx_gemm_transa.py`（477 行新建）：**63/63 PASS**（正例 26 组 + 负例 9 组 + `_attr_bool01` 单元 + 参考自校验；对拍 ONNX ReferenceEvaluator + 独立 numpy fp64 显式循环参考，实测最大误差 0.01023，atol/rtol 2e-2；参考自校验 worst 4.768e-07）。
- `notes/xmnpu-p1-matmul-batch.md`（+100）：由源提交追加「扩展：Gemm transA=1 常量 A」节（语义/支持矩阵/失败诊断/实现/测试/复现/限制），本集成在末尾追加「Round99 集成记录」。
- 文档/SDK：`README.md`（Round 99 节 + notes 计数）、`notes/xmnpu-toolchain-status.md` §153、`notes/xmnpu-v1-acceptance.md` 顶部 Round99 注（不改验收口径）、本记录、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；SDK 镜像 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_gemm_transa.py`、`notes/xmnpu-p1-matmul-batch.md`、`notes/xmnpu-p3-sdk-sync-20261228-r99.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`。

## 3. 复审要点

- **范围**：仅 rank-2 Gemm；A 必须常量；物化 `A^T` 后复用现有 Gemm/1x1 conv 路径（`res.stats["gemm_fused_conv"] >= 1`、输出 NC，测试断言）。rank-3/batched Gemm（`transA=1` 与 `transA=0`）仍在 importer 即 fail-closed：`E_SHAPE_INFER`，消息 `Gemm requires 2-D A and B (use MatMul for batched inputs), got shapes ...`（独立 API 探针确认，行为与基线一致）。
- **动态 A fail-closed**：动态 A + `transA=1`（含动态 C）→ `E_LOWERING`；`_attr_bool01` 只接受 0/1（bool 亦仅取 int 值）；importer 已先拒绝 `transA=2/-1`（`E_ATTR_VALUE`，`must be 0 or 1`）。
- **transA=0/MatMul 与 legacy IR 字节不变**：worktree 与主仓基线 `c626990` 比对 5 个模型 `mlp_tabular`、`mnist`、`mobilenetv2`、`googlenet`、`efficientnet_lite4` 的 `lower_graph(precision="f16").legacy_ir`（JSON canonical）逐字节一致（sha256 与字节数逐一相同；详见 §4）。`PAIR` 测试（gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19）全过。
- **R98 Pool1d 保留**：worktree vs `c626990` diff 仅上列 3 文件；`LOWERING_OPS["Pool"]` 未变；`pool1d` 148/148、`pool1d_ext` 139/139、`conv1d` 13 等 R98 回归全绿。
- 拒绝/限制：仅 rank-2 Gemm；A 必须常量；动态 A transA=1 fail-closed；rank-3 batched Gemm transA=1（及 0）fail-closed；无新 ELF/kernel/runtime/ABI/guard/preflight/阈值/默认行为/验收口径变更；无 fake PASS。

## 4. 证据与验收状态

- 验收状态沿用 R96/R95/R94 与 ULP Path C 结论：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单独列出；tinyyolov3 非目标；原 23 注册表 22 device_pass = 17+5。**口径不变**。
- 本轮为 P1 主机/离线 lowering 扩展，**未触设备；不得写 device proven**；Gemm transA=1 未真机验证。
- 测试证据（TMPDIR 日志）：gemm_transa **63/63**（max_abs 0.01023）、gemm_rank2_m **46/46**、matmul_rank2_m **24/24**、matmul_batch **19/19**、lowering **311/311**、IR **36/36**、passes **35/35**、guard **209/209**、preflight 65、runner_preflight 14、frame_manifest 13、QA **26/26**（37.0s，FAILS []）、ulp_report **23/23**（根临时单数组 npz 使 `test_real_repo_smoke` 实际运行 PASS；临时文件已删）。
- 5 模型 legacy IR 对比（基线 `c626990` vs worktree `6509f04`，JSON canonical 逐字节相同）：

  | 模型 | bytes | sha256 |
  |---|---|---|
  | mlp_tabular | 19,247 | df5e79bd6b633ebd404dae01277c4577d8c24862c42d238cf455aa3092a9d910 |
  | mnist | 132,981 | d1638761ba4511e4475e417a3caa412d8bed953cbe9ae361e9779f452e9baffb |
  | mobilenetv2 | 218,599,641 | 96deaf2c82cba5510b040d833a506da2c580bae7da13dbfb036fe87473a81e33 |
  | googlenet | 56,126,322 | 0f1f6605de7a6bb331053f2ad9b0ac7ad995317e61a8b6774173855969d7cadf |
  | efficientnet_lite4 | 306,057,204 | 22072d18c7db05888cca48516cad29df3fe074271eab4f679dffaf6ca1e6e696 |

## 5. 主机回归

- TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r99`；fixtures（`models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 及根临时单数组 npz）仅临时只读逐文件 symlink，跑后删除；无漏入提交的 symlink/tmp/onnx/npz/__pycache__。
- **45 条目（44 个测试脚本 + py_compile）全部 RC=0**：gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、QA 26、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23、e2e_registry 5、e2e_model 29；另附加 `test_xmnpu_bcast.py` 16/16 PASS。
- 说明：首次批量脚本中 `convtranspose` 路径误写为不存在的 `tools/test_xmnpu_onnx_convtranspose.py`（RC=2，非测试失败）；改为实际文件名 `tools/test_xmnpu_convtranspose.py` 补跑 **33/33 RC=0**。`robustness` 经 symlink 写回 `models/reports/p4_robustness.json`，已 `git checkout --` 还原。`test_xmnpu_ulp_report.py` 的 `test_real_repo_smoke` 需根单数组 npz（已临时置入并删除）。
- 环境：`tools/mlvenv/bin/python`；非设备；`g++` 未触发新编译。

## 6. 计数（tracked 与主仓磁盘含 ignored artifacts 口径）

- 本轮 worktree 实测：根 `tools/*.py` **305**（基线 `c626990` 304 + 新增 `test_xmnpu_onnx_gemm_transa.py` 1）；根 `notes/*.md` **395**（基线 394 + 本记录 1），`notes/` 共 **398** 文件（基线 397 + 1）；`git ls-files sdk/xmnpu` **845** files（基线 843 + 新增 `tools/test_xmnpu_onnx_gemm_transa.py`、`notes/xmnpu-p3-sdk-sync-20261228-r99.md` 2）；SDK tracked 字节合计 **21,182,197** B；`du -sb sdk/xmnpu` **21,223,623** B；worktree `find sdk/xmnpu -type f` 845（tracked == 磁盘，无 ignored 残留）。
- 基线 main `c626990`：`git ls-files sdk/xmnpu` 843 files / 21,122,176 B；根 tools 304 py、notes 394 md / 397 files；根目录 `git diff --stat` 3 files +656/-20（本轮集成后）。
- 主仓 main ff 后实测（`/vol1/1000/DeepSeek 工作区/小米Pad项目`）：`git ls-files sdk/xmnpu` **845** files；主仓磁盘 `find sdk/xmnpu -type f` **1,577** files（tracked + ignored/untracked **732**）；`du -sb sdk/xmnpu` = **299,662,108** B（含 ignored 产物/工具链，与 R98 同口径）；根 tools **305** py、notes **395** md / **398** files。
- **R99 计数笔误更正（Round100，非验收结论变化）**：本记录原写根 `tools/*.py` 348（基线 347），实测 main 顶层 `tools/*.py` = **305**（基线 `c626990` = **304**，新增 `test_xmnpu_onnx_gemm_transa.py`）；已按实测改为 305/304。notes 计数（395 md / 398 files）与 `git ls-files sdk/xmnpu`（845 / 21,182,197 B）实测不变；验收口径/证据结论不变。
- 提交链：`c626990 → 9a5803e`（cherry-pick `2a0ee21`）`→ 6509f04`（cherry-pick `064c664`）`→ 423c89b`（文档/SDK 同步）`→ 校准提交（本节计数，HEAD）。

## 7. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。
- 仅 rank-2 Gemm；A 必须常量；动态 A transA=1 fail-closed；rank-3 batched Gemm transA=1 fail-closed；transA=0 Gemm/MatMul 与 legacy IR 不变（5 模型逐字节一致）。
- 无新 ELF/kernel/runtime/ABI/guard/preflight/阈值/默认行为/验收口径变更；不改模型注册表结论。
- 主仓仅 `git merge --ff-only`（不 push）；ff 后确认 worktree 与 main 均为 clean。
