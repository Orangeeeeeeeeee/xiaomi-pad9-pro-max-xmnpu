# P1 rank-3 NCL（1-D）Softmax 与 Resize 主机 lowering 补齐

> 分支 `qwen/resize-softmax`，基线 main `7d280de`。仅主机/离线，不触设备/adb/su/NPU，不 push。
> 本文记录范围、语义、实现、精度、限制与测试证据。接续上一 Qwen 的 WIP（`tools/xmnpu_lowering.py`
> 含 rank-3 NCL Softmax axis=1 与 rank-3 NCL Resize nearest 路径、`_lower_resize_ncl1d`；
> `tools/xmnpu_ops.py` 含 `_expand_resize_nearest` 的 `hsrc == x` 修正），本任务审查正确性、补测试与笔记。

## 1. 背景与问题

rank-3 NCL 图上的 Conv1d / Pool1d / GAP1d / BN1d 输出 ready 是 `ncl1d` lifted 表示（物理 rank-4
`[N,1,L,Cp]`，逻辑 `[N,C,L]`）。本任务补齐两个 1-D 算子在该契约上的主机 lowering：

- **Softmax**：ONNX opset13 `Softmax` 在 rank-3 NCL 上的 `axis` 语义。通道 C 在物理 NHWC
  `[N,1,L,Cp]` 中于每 `(n,l)` 行内连续，故 `axis=1 (C)` 可精确走 `softmax_f16(rows=N*L, cols=C, cp=Cp)`；
  `axis=0 (N)` / `axis=2 (L)` 跨行跨 Cp 步长归约，无 strided-reduce/transpose 原语，fail-closed。
- **Resize**：ONNX opset13 `Resize` nearest/asymmetric/floor 在 rank-3 NCL 上的 1-D 重采样。复用既有
  `xmnpu_ops.resize_nearest` 展开（H=1、OH=1，仅 L 轴放大/缩小），N/C 不变。

## 2. 范围

- **Softmax（已完成）**：rank-3 NCL `axis=1 (C)` 走 `softmax_f16`；axis 归一化（负轴 += rank）；
  `axis=0/2` fail-closed `E_LOWERING`；输出逻辑 NCL `[N,C,L]`、`logical_layout=NCL`、物理 `[N,1,L,Cp]`、
  ncl1d ready（可被下游 1-D 算子与边界 IO 消费）。**NLC（rank-3 linear）旧行为不变**：仅 `axis=2 (C)`
  支持，`axis=0/1` fail-closed。rank-2 / rank-4 路径不变。
- **Resize（已完成）**：rank-3 NCL 仅 lifted ncl1d 输入；`mode=nearest` +
  `coordinate_transformation_mode=asymmetric` + `nearest_mode=floor/nearest`；N/C 必须不变；
  scales 输入（const，`[1,1,sl]`，sl 有限 >0）或 sizes 输入（const，scale=OL/L）。
  linear/cubic、half_pixel/align_corners/pytorch_half_pixel、round_prefer_floor/round_prefer_ceil/ceil
  均 fail-closed。**rank-4 NCHW 旧路径不变**，但修正了 `_expand_resize_nearest` 的 vertical-identity
  + horizontal-非-identity 用例（见 §3.3）。
- **不做**：不重写布局框架；不新增 ELF/kernel/runtime/plan ABI；不改 `xmnpu_ir.py`/importer/guard/
  阈值/默认行为；不改主仓/其他 worktree/README/SDK/docs。

## 3. 实现

### 3.1 `tools/xmnpu_lowering.py`（+115/−6）

- **Softmax rank-3 NCL 分支**：rank-3 且输入 ready 带 `ncl1d` → 按 NCL 分解 `N,C,L`，`axis` 归一化后
  仅 `axis=1` 走 `softmax_f16(rows=N*L, cols=C, cp=Cp)`；`axis=0/2` 抛 `E_LOWERING`
  「NCL rank-3 supports axis=1 (C) only」。NLC（无 ncl1d）维持旧分支：仅 `axis=2`，否则
  「rank-3 (NLC) supports last axis=2 only」。输出 ready 写 rank-4 lifted ncl1d。
- **`_lower_resize` rank-3 分发**：`len(in_shape)==3 and len(out_shape)==3` → `_lower_resize_ncl1d`；
  否则要求 rank-4（旧路径），rank 其它抛 `E_LOWERING`。
- **`_lower_resize_ncl1d`（新函数）**：校验 mode/ctm/nearest_mode 子集；`(ON,OC)!=(N,C)` →
  `E_SHAPE_INFER`「N/C changed」；`_ensure_ready` 后要求 `r.get("ncl1d")`，否则 `E_LOWERING`
  「not a lifted NCL buffer」（普通 rank-3 NLC 输入被拒）；`_ncl1d_geom` 取 `N,C,L,Cp,L_phys`；
  scales 输入校验 `len==3`、`scales[0]/[1]==1.0`、`scales[2]` 有限 >0，`sw=scales[2]`；否则
  `sw=OL/L`。调 `XOPS.resize_nearest(..., N,1,L_phys,Cp, 1,OL, scale_h=1.0, scale_w=sw, dtype="f16")`。
  输出 ready 写 rank-4 lifted ncl1d（`ncl_logical_shape=out_shape`）。

### 3.2 语义口径（与 ONNX ReferenceEvaluator 逐位一致，probe 验证 maxerr=0）

- nearest/asymmetric：源坐标 `x_ori = y / scale`；`nearest_mode=floor` → `src = floor(x_ori)`。
- scales 输入：`out_len = floor(L*sl)`（截断），坐标 scale = `sl`。
- sizes 输入：`out_len` 给定，坐标 scale = `out_len/L`。
- 实现侧 `_nearest_map`：`s = floor(o/scale + 1e-12)`，clamp `[0, dim-1]`，与参考一致。

### 3.3 `tools/xmnpu_ops.py`（+10/−1）：`_expand_resize_nearest` 的 `hsrc == x` 修正

- 旧代码 `elif hsrc is not None:` 在 vertical identity（`OH==H`）且 horizontal 非 identity（`OW!=W`）
  时，会用 `_copy2d(x, out, ...)` 连续 strided 截断**覆盖**已由 gather/copy2d 写入 `htarget(==out)` 的
  列（`OW<W` 静默损坏；`OW>W` TMA box-width 错误）。
- 修正为 `elif hsrc == x:`：仅当水平 truly identity（`_horizontal_copy_chunks` 返回源 `x` 未发节点）
  才发直拷；水平非 identity 时 `hsrc==htarget`，展开已完成，不再发尾拷。
- **影响面**：仅「`OH==H` 且 `OW!=W`」用例由损坏变为正确；其余 rank-4 用例（双 identity / 双 resize /
  vertical resize + horizontal identity）行为不变。测试 §6 rank-4 回归 6 例覆盖并确认。

## 4. 精度

- 对拍口径：独立 numpy fp32 参考 + ONNX `ReferenceEvaluator`（fp32 逻辑）+ `GC.interpret`（f16），
  f16 容差 `atol=2e-2`；numpy 公式 vs ReferenceEvaluator 一致性 `1e-4`（实测 ≤2.86e-06）。
- **Softmax**（`tools/test_xmnpu_onnx_ncl1d_softmax.py`，25 例全过）最大误差：
  - Conv1d→Softmax：≤0.001247（N=2 C=16 L=7 OC=12 最大）；BN1d→Softmax ≤0.000292；
    GAP1d→Softmax ≤0.000059；Conv1d→Softmax→Relu 0.000498；→Add(标量) 0.000986；
    行内 softmax 和 max|sum−1|=0.000250；NLC 回归 ≤0.000292。
- **Resize**（`tools/test_xmnpu_onnx_ncl1d_resize.py`，36 例全过）最大误差：
  - NCL scales：≤8.58e-03（C=16 L=7 sl=2.0 OL=14 最大）；NCL sizes：≤1.51e-02（C=16 L=7 OL=7）；
    链式（Relu/Add/Softmax）≤3.92e-03；rank-4 回归 ≤9.76e-04。
- 全部 < 2e-2，符合 f16 累加口径。

## 5. 限制 / 已知边界

- **Softmax**：rank-3 NCL 仅 `axis=1 (C)`；`axis=0/2` fail-closed（无 strided-reduce/transpose 原语）。
  NLC 仅 `axis=2`。rank-2/rank-4 不变。
- **Resize**：仅 nearest/asymmetric/floor；linear/cubic、half_pixel/align_corners、
  round_prefer_floor/round_prefer_ceil/ceil fail-closed（无专用内核）。N/C 必须不变；输入必须 lifted
  ncl1d（普通 rank-3 NLC 直接喂 Resize 被拒）。scales/sizes 必须 const（importer 要求）。
  `nearest_mode="nearest"` 非合法 ONNX 值（importer 拒绝），lowering 的 `"nearest"` 分支为防御性死代码。
- 未新增 ELF/kernel/runtime/plan ABI；未改 importer/guard/`xmnpu_ir.py`/阈值/默认行为。
- 主机/离线验证，**待真机验证**（本任务不触设备）。
- 预存在 `RuntimeWarning`（dense f32→f16 cast overflow / invalid-value-in-multiply，源于 tile 算子
  padding 区 0x55 垃圾）在基线即出现，非本改动引入，有效列计算正确。

## 6. 测试证据

新增两个自包含测试（独立 numpy fp32 参考 + ReferenceEvaluator 对拍，临时模型，无缺失 fixture 依赖）：

- `tools/test_xmnpu_onnx_ncl1d_softmax.py`（**25 passed, 0 failed**）：
  - 正例：Conv1d→Softmax(a=1) N=1/2、C=5/8/16（含 Cp==C 与 padding）、L=3/7、OC 变体 6 组；
    BN1d→Softmax 3 组；GAP1d→Softmax(L=1) 2 组；Conv1d→Softmax→Relu / →Add(标量) 链；行内和为 1 性质。
  - NLC 回归：NLC a=2 3 组 + a=−1 归一化。
  - 输出 IO 契约：logical `[N,OC,L]`/layout=NCL/phys `[N,1,L,Cp]`/Cp=_align(OC)/stats softmax_ops==1。
  - 负例：NCL a=0、a=2 fail-closed；NCL a=−2→1 成功（归一化）；NLC a=1、a=0 fail-closed。
- `tools/test_xmnpu_onnx_ncl1d_resize.py`（**36 passed, 0 failed**）：
  - NCL scales 正例 10（放大/缩小/非整数 scale，N=1/2，C 非对齐）；NCL sizes 正例 7；
    链式 Conv1d→Resize→Relu/→Add/→Softmax 3；每例对拍 numpy 公式 + ReferenceEvaluator。
  - NCL 负例 10：mode=linear/cubic、ctm=half_pixel/align_corners、nearest_mode=round_prefer_floor/
    round_prefer_ceil/ceil、scales[0]!=1(N 变)/scales[1]!=1(C 变)、非 ncl1d（普通 NLC）输入。
  - **rank-4 回归 6**（确认 `hsrc==x` 修正）：双 identity（直拷）、vertical-identity+horizontal
    upscale 2x（**修正用例**）、vertical-identity+horizontal downscale 0.5x（**修正用例**）、
    vertical-upscale+horizontal-identity、双 2x（既有）、双 mixed（vert 2x horiz 1.5x）。

回归（无退化；mnist 与 FSR4 fixture 为 gitignored，临时只读 symlink 后删除）：

| 套件 | 结果 |
|---|---|
| test_xmnpu_lowering | 311/311 |
| test_xmnpu_onnx_conv1d | 13/13 |
| test_xmnpu_onnx_ncl1d_act | 23/23 |
| test_xmnpu_ops_kernels | 8/8 operator groups |
| 本地 QA（run_local_tests.py） | 26/26 |

`py_compile` 通过（`tools/xmnpu_lowering.py`、`tools/xmnpu_ops.py`）。
`test_xmnpu_onnx_softmax.py` / `test_xmnpu_onnx_resize.py` 基线不存在（由本文两个新测试覆盖）。

> 备注：本地 QA 首跑 17/26，9 项失败（exactconv、fsr402_*）均为 `tools/fsr4/tests/` gitignored
> fixture 缺失（FileNotFoundError），非本改动引入；临时链接 4 个 fsr4 fixture 后 26/26 全过。
> 我的 diff 不含任何 fsr4 文件。

## 7. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_resize_softmax"
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/xmnpu_ops.py
tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_softmax.py   # 25/25
tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_resize.py    # 36/36
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py             # 311/311（需临时链接 mnist fixture）
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py    # 26/26（需临时链接 fsr4 fixture）
```

## 8. 集成说明

本分支仅提交本任务增量（`tools/xmnpu_lowering.py`、`tools/xmnpu_ops.py`、两个新测试、本笔记），
不改基线之外已有提交或主仓。`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/LOWERING_OPS/guard/
preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver 未改。rank-2/rank-3 NLC/rank-4 既有
行为保留；`_expand_resize_nearest` 修正仅修复 vertical-identity+horizontal-非-identity 的损坏用例。
## 9. Round 97 集成记录（`flash/integrate-r97`，2026-12-28，仅主机/离线）

- **集成**：仅 cherry-pick `qwen/resize-softmax@54a220f`（lowering+ops）→ `8a70636` 与 `1875b9d`
  （tests+note）→ `85aed8c` 到 main `6c571b5` 之上的 `flash/integrate-r97`；**未带源分支基线历史**。
  两提交均**无冲突**自动应用；diff vs `6c571b5` 为 **5 files +1096/-7**（`tools/xmnpu_lowering.py`
  +115/-6、`tools/xmnpu_ops.py` +10/-1、`tools/test_xmnpu_onnx_ncl1d_resize.py` 452 行新建、
  `tools/test_xmnpu_onnx_ncl1d_softmax.py` 373 行新建、本笔记 146 行新建）。基线 `7d280de` 与 main
  `6c571b5` 之间仅多 ULP Path C 文档（`5c66a2b`）与 AB2b 备注（`6c571b5`），与本改动无重叠；main
  既有 Round 94/95/96、ULP Path C 口径与 AB2b 备注**全部保留**。
- **笔记校准**：§3.1/§3.3 原写「+121/−7」「+11/−1」为变更行数合计，按仓库 `git diff --numstat`
  确认口径修正为 **+115/−6** 与 **+10/−1**（文件增删行数不变，无代码语义改动）。
- **`_expand_resize_nearest` 修正复审确认**：`tools/xmnpu_ops.py` 中 `_horizontal_copy_chunks`
  仅在 `OW==W and cmap==range(W)` 时返回 `x`，否则写 `target` 并返回 `None`；调用处
  `hsrc = _horizontal_copy_chunks(...)`，`if hsrc is None: hsrc = htarget`。旧 `elif hsrc is not None:`
  在 vertical-identity（`OH==H`/`ymap==range(H)`）且 horizontal 非 identity 时恒真，会再用
  `_copy2d(x, out, "f16", N*H, OW*C, W*C, OW*C, 0,0, out_bytes=...)` 覆盖已写入 `out` 的列
  （`OW<W` 静默截断、`OW>W` TMA box-width 错）。修正为 `elif hsrc == x:`（仅水平真 identity 才直拷
  x→out）；vertical 非 identity 的 `_vertical_copy_chunks(hsrc, out, ...)` 不变，`_expand_pad_reflect`
  自带 `src is not None` 逻辑不受影响。结论：**只修复既有损坏用例（vertical identity + horizontal
  非 identity），正确旧行为逐字节不变**；rank-4 回归 6 例（双 identity、vertical-identity+horizontal
  upscale 2x、vertical-identity+horizontal downscale 0.5x、vertical-upscale+horizontal-identity、
  双 2x、双 mixed 2x/1.5x）在 `tools/test_xmnpu_onnx_ncl1d_resize.py:381 rank4_regression` 全部通过
  （`vs_np`/`vs_ref` 一致，FIX 上采样/下采样误差 ≤9.76e-04、formula 一致性 ≤2.86e-06）。
- **Round 97 主机回归（全部 RC=0，37 条目 + QA）**：py_compile；softmax **25/25**；resize **36/36**；
  lowering **311/311**；ncl1d_act 23/23；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；
  convtranspose 33/33；convtranspose_batch 24/24；convtranspose1d 30/30；convtranspose1d_batch 35/35；
  concat1d 32/32；pad1d 65/65；pool1d 144/144；gap1d 111/111（max_abs 0.000464）；gmp1d 76/76；
  globalmaxpool 86/86；bn1d 41/41；io_ncl1d 52/52；ops_kernels 8/8 operator groups（21 诊断负例）；
  IR 36/36；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；
  p4_evidence 8/8；ulp_report 23/23（1 条件 SKIP：无 npz，先在无夹具状态下运行）；e2e_registry 5/5；
  e2e_model 29/29；slice1d 38/38；split1d 33/33；slice 8/8；bcast 35/35；bcast_pos 40/40；
  layout_ops 30/30；compile 32/32；robustness 40/40；本地 QA **26/26 PASS**（36.0s，FAILS []）。
  fixtures（`models/prepared` 23 onnx、`models/golden` 27 npz、`tools/fsr4/tests` 4 npz）仅临时只读
  逐文件 symlink，跑后删除；未提交 symlink/tmp/`__pycache__`。
- **限制（准确口径）**：Softmax 仅 **rank-3 NCL `axis=1 (C)`**（NLC 仅 `axis=2`；NCL `axis=0/2` 与
  NLC `axis=0/1` fail-closed）；Resize 仅 **nearest/asymmetric/floor**、**N/C 必须不变**、输入必须是
  **lifted ncl1d**（普通 rank-3 NLC 被拒），linear/cubic/half_pixel/align_corners/pytorch_half_pixel/
  round_prefer_floor/round_prefer_ceil/ceil 等 fail-closed；rank-2/rank-4 路径不变（仅
  `_expand_resize_nearest` 修正损坏的 rank-4 vertical-identity+horizontal-非-identity 用例）；无新
  ELF/kernel/runtime/plan ABI；不改 guard/preflight/阈值/默认行为/验收口径；未改 `xmnpu_ir.py`/
  importer/registry。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**。
- 文档/SDK 同步见 `notes/xmnpu-p3-sdk-sync-20261228-r97.md`。
