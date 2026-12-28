# Round 102：Q9 P1 Gemm transA=1 动态 A 主机 lowering 集成与 SDK/文档同步（2026-12-28，flash/integrate-r102）

> 日期：2026-12-28 · 分支/worktree：`flash/integrate-r102`（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r102`） · 基线 main `2b59136`（Round 101 校准提交） · TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r102`
>
> 范围：**仅主机/离线**（不触设备/adb/su/NPU/重启；不 push；不改验收口径/guard/preflight/阈值/默认行为/ELF/内核库/模型注册表结论）。Q9 源提交只改主机侧 lowering 与主机测试。

## 1. 背景与集成

- 源分支：`qwen/gemm-transa-dyn` @ `7f05794`（父 `cacf090` = Round 99 校准，已在 main；不含 R100/R101 内容）。本轮**仅 cherry-pick `7f05794`** → 本 worktree `e84533a`，无冲突；未带源分支基线历史。
- Q9 diff vs `2b59136` 恰为 3 files +589/-22：
  - `tools/xmnpu_lowering.py` +86/-22：Gemm `transA=1` 支持动态 A（只有 `transA=1` 分支扩展；`transA=0`/MatMul/常量 A 路径不变）；
  - `tools/test_xmnpu_onnx_gemm_transa_dynamic.py`（新建，402 行，23 项测试）；
  - `notes/xmnpu-p1-matmul-batch.md` +101/-0（动态 A 语义/限制/fail-closed 追加说明）。
- 保留基线 `2b59136`（R101）的全部内容：R99 常量 A transA=1、R100 Q7 设备队列校验脚本、R101 Q8 文档计数工具 + 15 项测试、R101 ULP smoke 测试环境缺陷修复（`tools/test_xmnpu_ulp_report.py` 的 `test_real_repo_smoke`）等。
- 未改 `tools/xmnpu_ir.py`、ONNX importer、`xmnpu_ir_registry.py`、内核库、ELF/ABI、guard/preflight、阈值、默认行为、模型注册表结论；IR registry 87、`LOWERING_OPS` 49 不变。无新 kernel/ELF/runtime 功能。
- 复核 diff vs `2b59136` = 3 files +589/-22（含本笔记与 SDK 镜像前）。

## 2. 本轮改动：Gemm `transA=1` 动态 A（主机 lowering）

- 能力：Gemm `transA=1` 在原有「A 为常量」基础上新增「A 为动态值」（图输入或上游 op 输出、f16、静态、rank-2，逻辑 shape `[K,M]`），B 为常量 `[K,N]`（`transB=0`）或 `[N,K]`（`transB=1`），输出 `[M,N]` f16；alpha/beta/C（omit/标量/向量/行/全广播）语义与 transA=0、常量 transA=1 完全一致。
- 实现（`tools/xmnpu_lowering.py` 的 Gemm 分支）：
  - 常量 A 路径保持 `_const_array`（rank-2，否则 `E_SHAPE_INFER`）→ 物化 `A^T` 后复用 rank-2 Gemm/1x1-conv GEMM（R99 行为不变）；
  - 动态 A 路径先 `_ensure_ready(a)` 取 ready rank-2 f16 物化 buffer（N=K、C=M、通道对齐 Cp=`_align(M)`，逻辑 `[K,M]`）；
  - lowering 生成**每输出行 1 个 copy2d 节点、共 M 个**（零初始化 scratch `gemm_at_*` 保证通道 padding 为 0，并补全 `out_bytes`），把 A^T 物化为物理 `[M, _align(K)]` f16；随后构造 `transA_mat={buf: at_buf, rank:2, H:1, W:1, ...}` 复用既有 rank-2 Gemm/1x1-conv GEMM 路径；
  - 无新 kernel/ELF/runtime/ABI；`LOWERING_OPS` 不变。
- fail-closed（全部结构化诊断，不静默把 `transA=1` 当 0）：
  - 动态 A 非 rank-2 → `E_LOWERING`（常量 A 非 rank-2 仍 `E_SHAPE_INFER`）；
  - 动态 A 为 f32/f64 → `E_LOWERING`（提示使用常量 A 或 f16 动态 A）；动态 A 为 view 结果 → `E_LOWERING`；ready buffer 布局不符 → `E_LOWERING`；
  - 形状与输出所需 `[K,M]` 不符 → `E_SHAPE_INFER`；动态 B、`transA∉{0,1}`、非法 C → 既有结构化诊断；rank-3/4 动态 A 在导入期 `E_SHAPE_INFER`。
- 限制：
  - 仅 rank-2 Gemm（rank-3/4 A 不支持）；
  - 动态 A 仅 f16 rank-2 物化 buffer（图输入/上游 op 输出）；不支持 view 操作数/转置链；
  - 物化引入 **O(M) 个 copy2d 节点**（M 大时节点数线性增长）；
  - **仅主机 `interpret` 对拍，未真机验证，不得写 device proven**。

## 3. 复审要点

- 仅 `tools/xmnpu_lowering.py` 一个源文件改动；`transA=0`/MatMul/legacy IR 代码路径未触碰。
- 新增 `tools/test_xmnpu_onnx_gemm_transa_dynamic.py`：1 项参考自校验（显式 fp64 循环 == numpy == ONNX ReferenceEvaluator）+ 14 项正例（M=1/2/3/5、K=1/3/16 对齐/非对齐、N=1/4/16、transB=0/1、alpha/beta、C omit/向量/标量/全图/单行/单列、A 来源图输入与上游 Add/Mul）+ 8 项负例 fail-closed（A rank3、A rank4、动态 B、`transA=2`、`transA=-1`、非法 C、f32 动态 A、MatMul 带 transA）= 23 项；最坏正例 `max_err=0.006886`（atol/rtol 2e-2）。
- 未改 guard/preflight/阈值/默认行为/验收口径/模型注册表；Q9 无设备/ELF/内核库改动。

## 4. 证据与验收状态

- Q9 主机测试 `tools/test_xmnpu_onnx_gemm_transa_dynamic.py`：**23/23 PASS**，最坏正例 `max_err=0.006886`；负例全部 fail-closed。
- 文档/计数：新增本同步记录；更新根 README（Round 102 节）、`notes/xmnpu-toolchain-status.md` §156、`notes/xmnpu-v1-acceptance.md` 顶部 Round 102 注（**验收口径/结论不改**）、`notes/xmnpu-p4-doc-count-tool.md` 实测快照；SDK 镜像（`sdk/xmnpu/`）同步 lowering、新测试、p1-matmul 笔记、sync note、toolchain/acceptance/p4-doc 笔记、SDK README 与 CHANGELOG。
- 验收状态沿用顶部 ULP Path C 裁定与 R101 结论：验收 2 PASS、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8（另 5 合成非 CNN 单列、tinyyolov3 非目标）。**本轮不触碰真机，无新设备证据。**
- 设备约束：本轮仅主机/离线，未触设备/adb/su/NPU/重启；不 push。

## 5. 主机回归

- 工作树 `flash_integration_r102`（TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r102`）内，50 条目（49 测试脚本 + py_compile）全部 RC=0，另 QA 26/26：见下表。
- fixtures（`models/prepared`、`models/golden`、`tools/fsr4/tests`）仅临时只读逐文件 symlink，跑后删除；`models/reports/p4_robustness.json` 被改写后用 `git checkout --` 还原。

| 测试 | 结果 | 测试 | 结果 |
|---|---|---|---|
| `py_compile` | OK | `test_xmnpu_onnx_gemm_transa_dynamic.py` | 23/23，max_err 0.006886 |
| gemm_transa | 63 | gemm_rank2_m | 46 |
| matmul_rank2_m | 24 | matmul_batch | 19 |
| IR | 36 | passes | 35 |
| lowering | 311 | guard | 209 |
| preflight | OK | runner_preflight | 14 |
| frame_manifest | 13 | doc_counts | 15/15 |
| ulp_report（worktree） | 23/23（SKIP） | ulp_report（main 真实环境） | 23/23 |
| e2e_registry | 5 | e2e_model | 29 |
| p4_evidence | 8 | conv1d | 13 |
| conv1d_batch | 19 | conv_batch | 15 |
| convtranspose | 33 | convtranspose_batch | 24 |
| convtranspose1d | 30 | convtranspose1d_batch | 35 |
| pool1d | 148 | gap1d | 111 |
| gmp1d | 76 | globalmaxpool | 86 |
| bn1d | 41 | io_ncl1d | 52 |
| softmax | 25 | resize | 36 |
| slice1d | 38 | split1d | 33 |
| bcast | 35 | bcast_pos | 40 |
| pad1d | 65 | concat1d | 32 |
| layout_ops | 30 | compile | 32 |
| robustness | 40 | ops_kernels | 8 |
| QA（`run_local_tests.py`） | 26/26 | 附加：checker / ncl1d_act / pool1d_ext / slice / bcast_old | 15 / 23 / 139 / 8 / 16 |

- ULP smoke：worktree 缺 artifacts 多 key npz 时按 R101 修复 SKIP；在 main 真实环境（含 artifacts 多 key npz）运行 `test_xmnpu_ulp_report.py` **23/23 PASS**，保持 R101 修复有效。

## 6. 计数（实测）

- 计数工具：`tools/mlvenv/bin/python tools/xmnpu_doc_counts.py --json`（全程只读）；并用独立 `find`/`git ls-files`/`du -sb` 交叉核对 main。
- 本轮 vs R101 基线：新增 1 个测试脚本（`tools/` 309）、1 篇 sync note（`notes/` 400 md / 403 顶层文件）、SDK 新增 2 个 tracked 文件（新测试 + sync note；趁同步更新 lowering 与文档，追踪总数 854、字节数见校准提交）。
- 最终计数（worktree=main 一致，校准提交后实测）：与 `notes/xmnpu-p4-doc-count-tool.md` 示例快照一致（见下）。

**最终实测**（`xmnpu_doc_counts.py --json`，worktree 与 main 一致）：

- `tools_top_level_py`：309
- `notes_md`：400；`notes_top_level_files`：403
- `sdk_xmnpu.tracked`：854 files / 21,368,638 B；`disk`（worktree 检出，tracked==disk）：854 / 21,368,638 B；`du`：21,410,608 B
- 主仓 `小米Pad项目` 实测（含 gitignore 的 `sdk/xmnpu/artifacts/`、`out/` 等构建产物）：`sdk_xmnpu.disk` 1,586 files / 299,782,001 B，`du` 299,849,093 B；`tracked` 与 worktree 一致（854 / 21,368,638 B）；根 `tools/*.py` 309、`notes/*.md` 400 / 顶层 403 文件与 worktree 一致。
- 独立交叉核对：`git ls-files sdk/xmnpu | wc -l` = 854；`find tools -maxdepth 1 -name '*.py' | wc -l` = 309；`find notes -maxdepth 1 -type f | wc -l` = 403（`*.md` = 400）；`du -sb` 与工具 `du_bytes` 一致。

## 7. 限制与未做

- 仅主机/离线：无真机验证、无新设备证据、无 push；Q9 仅主机 `interpret` 对拍。
- 能力边界：rank-2 Gemm only；动态 A 仅 f16 rank-2 物化 buffer；f32/f64/view fail-closed；O(M) copy2d 节点；无新 kernel/ELF/ABI；rank-3/4 A 不支持。
- 验收口径/阈值/guard/preflight/模型注册表结论未改；未触设备/adb/su/NPU/重启。
- 提交链：`2b59136 → e84533a`（cherry-pick `7f05794`）`→ 文档/SDK 同步提交` `→ 校准提交（本文件）`；分支 `flash/integrate-r102`，main 基线 `2b59136`，提交后 ff-only 到 main。
