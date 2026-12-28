# Round 97 P1 rank-3 NCL Softmax + Resize 主机 lowering 集成与 `_expand_resize_nearest` 修正及 SDK 同步记录（2026-12-28，flash/integrate-r97）

> 日期：2026-12-28（Asia/Shanghai）· 分支/worktree：`flash/integrate-r97` / `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r97` · 基线 main `6c571b5`（Round 96 同步 + ULP Path C 文档 `5c66a2b` + AB2b 备注）· TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r97` · **仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不得写 device proven。

## 1. 背景与集成

- 仅 cherry-pick `qwen/resize-softmax@54a220f`（lowering+ops）→ `8a70636` 与 `1875b9d`（tests+note）→ `85aed8c` 到 `flash/integrate-r97`，**未带源分支基线历史**。两提交均**无冲突**自动应用；源基线 `7d280de` 与 main `6c571b5` 之间仅多 ULP Path C 文档（`5c66a2b`）与 AB2b 备注（`6c571b5`），与本改动无重叠；main 既有 Round 94/95/96、ULP Path C 口径与 AB2b 备注**全部保留**。**仅这两个 cherry-pick 提交的 diff vs `6c571b5` = 5 files +1096/-7**：`tools/xmnpu_lowering.py` +115/-6、`tools/xmnpu_ops.py` +10/-1、`tools/test_xmnpu_onnx_ncl1d_resize.py` 452 行新建、`tools/test_xmnpu_onnx_ncl1d_softmax.py` 373 行新建、`notes/xmnpu-p1-ncl1d-resize-softmax.md` 146 行新建。
- 说明：上游 `notes/xmnpu-p1-ncl1d-resize-softmax.md` §3 曾写 `tools/xmnpu_lowering.py` +121/−7、`tools/xmnpu_ops.py` +11/−1；实测本提交 `git diff --numstat` 为 **+115/−6** 与 **+10/−1**（121/11 为增删变更行数合计），本轮同步已修正该两行，不改代码语义。
- IR registry **87 不变**、`LOWERING_OPS` **49 不变**；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/模型注册表结论未改。仅主机 lowering/`interpret` 对拍；**无新 ELF/kernel/runtime/plan ABI**；不改 guard/preflight/waiver/阈值/默认行为/融合框架/QA。

## 2. 本轮改动

- `tools/xmnpu_lowering.py`（+115/-6）：
  - **Softmax rank-3 NCL 分支**：rank-3 且输入 ready 带 `ncl1d` → 按 NCL 分解 `N,C,L`，`axis` 归一化后仅 `axis=1 (C)` 走 `softmax_f16(rows=N*L, cols=C, cp=Cp)`；`axis=0/2` 抛 `E_LOWERING`「NCL rank-3 supports axis=1 (C) only」；NLC（无 ncl1d）维持旧分支：仅 `axis=2`，否则「rank-3 (NLC) supports last axis=2 only」。输出 ready 写 rank-4 lifted ncl1d（逻辑 `[N,C,L]`、`logical_layout=NCL`、物理 `[N,1,L,Cp]`、`Cp=_align(C)`）。rank-2/rank-4 路径不变。
  - **`_lower_resize` rank-3 分发**：`len(in_shape)==3 and len(out_shape)==3` → `_lower_resize_ncl1d`；否则要求 rank-4（旧路径），其它 rank 抛 `E_LOWERING`。
  - **`_lower_resize_ncl1d`（新函数）**：校验 mode/coordinate_transformation_mode/nearest_mode 子集（仅 nearest/asymmetric/floor）；`(ON,OC)!=(N,C)` → `E_SHAPE_INFER`「N/C changed」；`_ensure_ready` 后要求 `r.get("ncl1d")`，否则 `E_LOWERING`「not a lifted NCL buffer」（普通 rank-3 NLC 输入被拒）；`_ncl1d_geom` 取 `N,C,L,Cp,L_phys`；scales 输入校验 `len==3`、`scales[0]/[1]==1.0`、`scales[2]` 有限 >0，`sw=scales[2]`；否则 `sw=OL/L`。调 `XOPS.resize_nearest(..., N,1,L_phys,Cp, 1,OL, scale_h=1.0, scale_w=sw, dtype="f16")`；输出 ready 写 rank-4 lifted ncl1d（`ncl_logical_shape=out_shape`）。
- `tools/xmnpu_ops.py`（+10/-1）：`_expand_resize_nearest` 的 `hsrc == x` 修正（详见 §3）。
- `tools/test_xmnpu_onnx_ncl1d_softmax.py`（新增，373 行，**25/25 PASS**）：正例 Conv1d/BN1d/GAP1d→Softmax(a=1)、链 Conv1d→Softmax→Relu/Add(标量)、行内和为 1 性质、NLC 回归（a=2/a=−1）、输出 IO 契约（logical/layout/phys/Cp/stats `softmax_ops==1`）、负例 NCL a=0/2 与 NLC a=0/1 fail-closed、NCL a=−2→1 成功。最大误差 ≤**0.001247**，NLC 回归 ≤0.000292，行内和 `max|sum−1|=0.000250`。
- `tools/test_xmnpu_onnx_ncl1d_resize.py`（新增，452 行，**36/36 PASS**）：NCL scales 正例 10、NCL sizes 正例 7、链式 3；NCL 负例 10（mode linear/cubic、ctm half_pixel/align_corners、nearest_mode round_prefer_floor/round_prefer_ceil/ceil、scales 改 N/C、非 ncl1d 输入）；**rank-4 回归 6 例**（`rank4_regression`，:381）。最大误差 NCL scales ≤8.58e-03、NCL sizes ≤1.51e-02、链式 ≤3.92e-03、rank-4 回归 ≤9.76e-04；numpy 公式 vs ONNX ReferenceEvaluator 一致性 ≤**2.86e-06**。
- `notes/xmnpu-p1-ncl1d-resize-softmax.md`（新增 146 行 + §9 集成记录 45 行，共 188 行）：新增 §9 Round 97 集成记录与复审结论，并校准 §3.1/§3.3 diffstat 为 +115/−6 / +10/−1（不含 §9 时 146 行）。
- `notes/xmnpu-toolchain-status.md`：新增 §151。
- `notes/xmnpu-v1-acceptance.md`：新增 Round 97 顶部注、更新时间行（不改验收口径）。
- `README.md`：新增 Round 97 节、更新 `notes/` 计数（390 md/393 files → **392 md/395 files**）。
- `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`：新增 Round 97 节。
- SDK 镜像：新增 `tools/test_xmnpu_onnx_ncl1d_softmax.py`、`tools/test_xmnpu_onnx_ncl1d_resize.py`、`notes/xmnpu-p1-ncl1d-resize-softmax.md`、`notes/xmnpu-p3-sdk-sync-20261228-r97.md`；更新 `tools/xmnpu_lowering.py`、`tools/xmnpu_ops.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`；`diff -q` 校验字节一致。

## 3. `_expand_resize_nearest` 修正复审

- `tools/xmnpu_ops.py` 中 `_horizontal_copy_chunks(nodes, used, x, target, M, W, OW, C, cmap, target_bytes=None)` 仅在 `OW == W and cmap == list(range(W))` 时 `return x`（不发节点），否则生成 gather/copy2d 写 `target` 并 `return None`；调用处 `hsrc = _horizontal_copy_chunks(...)`，`if hsrc is None: hsrc = htarget`。
- 旧代码 `elif hsrc is not None:` 恒真：vertical-identity（`OH==H, ymap==range(H)`）且 horizontal 非 identity（`OW!=W`）时，`htarget==out`，已由 gather/copy2d 写入 out，随后又发 `_copy2d(x, out, "f16", N*H, OW*C, W*C, OW*C, 0,0, out_bytes=total_out)` 覆盖（`OW<W` 静默截断损坏、`OW>W` TMA box-width 错误）。
- 修正为 `elif hsrc == x:`：仅当水平真 identity（`_horizontal_copy_chunks` 返回源 `x` 未发节点）才发直拷 x→out；水平非 identity 时 `hsrc==htarget`，展开已完成，不再发尾拷。vertical 非 identity 路径 `_vertical_copy_chunks(hsrc, out, ...)` 不变；`_expand_pad_reflect` 用自身 `src is not None` 逻辑，不受影响。
- **结论**：只修复既有损坏用例（vertical identity + horizontal 非 identity），正确旧行为逐字节不变；rank-4 回归 6 例（双 identity、vertical-identity+horizontal upscale 2x（FIX）、vertical-identity+horizontal downscale 0.5x（FIX）、vertical-upscale+horizontal-identity、双 2x、双 mixed vert 2x/horiz 1.5x）全部对拍 numpy 公式与 ONNX ReferenceEvaluator 一致。

## 4. 证据与验收状态（当前口径，保留 R96/R95/R94 与 ULP Path C）

- **验收口径不变**（按 `notes/xmnpu-v1-acceptance.md` 顶部 ULP Path C 裁定）：验收 2 **PASS（Path C 口径）**、验收 3/4 **PARTIAL**；Gate M1 **PASS**、Gate M4 项1 **PASS** 项2/3/4 **PARTIAL**；真实模型真机通过 = **17 = 15 f16 + 2 int8**；P4 **5 个合成非 CNN 单列**（不计入 17）；`tinyyolov3` = v1 非目标 local fail；23 模型注册表 device_pass 条目 22 = 17 + 5。本轮不改任何验收口径/阈值/guard/模型注册表结论。
- 新增能力（主机/离线，**未真机验证**）：rank-3 NCL `[N,C,L]` f16 `Softmax` 仅 `axis=1 (C)`（NLC 仅 `axis=2`）；rank-3 NCL `Resize` 仅 nearest/asymmetric/floor、N/C 不变、需 lifted ncl1d；`_expand_resize_nearest` rank-4 vertical-identity+horizontal-非-identity 修正。

## 5. 主机回归（TMPDIR=`.tmp_flash_r97/`，fixtures 仅临时只读 symlink 后全部删除；37 条目 + QA 全部 RC=0）

- py_compile（`tools/xmnpu_lowering.py`、`tools/xmnpu_ops.py`、2 新测试）：PASS
- softmax（`test_xmnpu_onnx_ncl1d_softmax.py`）：**25/25 PASS**（最大误差 0.001247）
- resize（`test_xmnpu_onnx_ncl1d_resize.py`）：**36/36 PASS**（max 1.51e-02，rank-4 回归 ≤9.76e-04）
- lowering：**311/311 PASS**；IR：**36/36 PASS**；passes：**35/35 PASS**；ops_kernels：**8/8 operator groups**（21 诊断负例）
- ncl1d_act：**23/23 PASS**；bn1d：41/41；conv1d：13/13；conv1d_batch：19/19；conv_batch：15/15
- convtranspose：33/33；convtranspose_batch：24/24（另 convtranspose1d 30/30、convtranspose1d_batch 35/35）
- concat1d：32/32；pad1d：65/65；pool1d：144/144；gap1d：111/111（max_abs 0.000464）；gmp1d：76/76；globalmaxpool：86/86；io_ncl1d：52/52；slice1d：38/38；split1d：33/33；slice：8/8；bcast：35/35；bcast_pos：40/40；layout_ops：30/30；compile：32/32；robustness：40/40
- guard：**209/209 PASS**；preflight：**65/65 PASS**；runner_preflight：**14/14 PASS**；frame_manifest：**13/13 PASS**
- p4_evidence：8/8；e2e_registry：5/5；e2e_model：29/29
- ulp_report：**23/23 PASS**（1 条件 SKIP：仓库无 .npy/.npz）；**先在无夹具状态下运行**以覆盖无 npz 条件
- QA（`artifacts/xmnpu/qa/run_local_tests.py`）：**26/26 PASS**（36.0s，FAILS []）
- 环境说明：按任务指示用主仓只读逐文件 symlink 临时补齐 `models/prepared` 23 个 onnx、`models/golden` 27 个 npz、`tools/fsr4/tests` 4 个 npz；跑完已删除全部 symlink 与空目录，worktree 无残留夹具，`__pycache__` 已清理；未提交 symlink/tmp/`__pycache__`。

## 6. 计数（worktree 实测；main ff 后实测）

- root（基线 `6c571b5` → 本轮）：顶层 tools **301 → 303** py（+2 新测试）；notes **390 md / 393 files → 392 md / 395 files**（+p1 note + 本记录）。
- worktree（本记录与镜像计入）：`git ls-files sdk/xmnpu` **840** files / **21,062,311** B；`find sdk/xmnpu -type f` **840** files / **21,062,311** B（worktree 内无未跟踪产物，find==tracked）；`du -sb sdk/xmnpu` **21,103,435** B（含目录元数据）。
- 基线（main `6c571b5`，主仓实测）：顶层 tools **301** py；notes **390 md / 393 files**；sdk/xmnpu tracked **836** files / **20,971,604** B；主仓磁盘 `find sdk/xmnpu -type f` **1568** files / **299,384,967** B、`du -sb sdk/xmnpu` **299,450,957** B——额外 **732** files / **278,413,363** B 为 main 既有 ignored 未跟踪产物（`sdk/xmnpu/artifacts/`、`sdk/xmnpu/tools/npu/out/`），不进入提交、不计入 tracked 口径。
- SDK 增量：tracked **+4**（`tools/test_xmnpu_onnx_ncl1d_softmax.py`、`tools/test_xmnpu_onnx_ncl1d_resize.py`、`notes/xmnpu-p1-ncl1d-resize-softmax.md`、`notes/xmnpu-p3-sdk-sync-20261228-r97.md`）；镜像更新 6 文件（`tools/xmnpu_lowering.py`、`tools/xmnpu_ops.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`）。
- **main ff 后口径（主仓实测）**：root 顶层 tools **303** py；notes **392 md / 395 files**；sdk/xmnpu tracked **840** files / **21,062,311** B（与 worktree 实测一致）；主仓磁盘 `find sdk/xmnpu -type f` **1,572** files / **299,475,674** B、`du -sb sdk/xmnpu` **299,541,920** B——额外 **732** files / **278,413,363** B 为 main 既有 ignored 未跟踪产物，不进入提交、不计入 tracked 口径；worktree 内 find==tracked。
- **校准说明**：本记录写入并镜像后，sdk/xmnpu tracked bytes 与 `du` 以 `git ls-files`/`find`/`du -sb` 实测终值为准（本记录自身字节已计入）；main ff 后按主仓实测校准并补充上文口径（校准提交仅更新本记录及镜像，不改代码）。

## 7. 限制与未做

- 仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。
- Softmax：rank-3 NCL 仅 `axis=1 (C)`；NCL `axis=0/2` fail-closed（无 strided-reduce/transpose 原语）；NLC 仅 `axis=2`（`axis=0/1` fail-closed）；rank-2/rank-4 不变；未真机验证。
- Resize：仅 nearest/asymmetric/floor；linear/cubic、half_pixel/align_corners/pytorch_half_pixel、round_prefer_floor/round_prefer_ceil/ceil fail-closed（无专用内核）；N/C 必须不变；输入必须 lifted ncl1d（普通 rank-3 NLC 直接喂 Resize 被拒）；scales/sizes 必须 const（importer 要求）；`nearest_mode="nearest"` 非合法 ONNX 值（importer 拒绝），lowering 的 `"nearest"` 分支为防御性死代码；未真机验证。
- rank-4 `_expand_resize_nearest` 修正仅修复 vertical-identity+horizontal-非-identity 的既有损坏用例，其他 rank-4 行为不变；未真机验证。
- 无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/waiver/阈值/默认行为/融合框架/QA/验收口径/模型注册表结论；`xmnpu_ir.py`/importer/registry 未改。
- 预存在 `RuntimeWarning`（dense f32→f16 cast overflow / invalid-value-in-multiply，源于 tile 算子 padding 区 0x55 垃圾）在基线即出现，非本轮引入。
- 主仓 ff 仅 ff（不 push）；最终 commit 以本记录校准后的 main 实测计数为准。
