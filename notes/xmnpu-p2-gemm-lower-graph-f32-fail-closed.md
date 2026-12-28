# P2-1：`lower_graph(precision="f32")` 非量化 MatMul/Gemm fail-closed（2026-12-29）

目标：修 Q70 P2-1。直接 API `lower_graph(precision="f32")` 对非量化 MatMul/Gemm
曾静默落到 f16 1x1 conv，与 `compile_model/CLI` 已有 E_DTYPE fail-closed 不一致；
本修复只消除该直接 API 静默降级，不新增 f32 计算实现。

## 根因

- `tools/xmnpu_lowering.py:303-305`：`Lowerer.__init__` 接受 `precision="f32"`（仅提示
  “f32 is legacy-only”），未对非量化图拒绝。
- `tools/xmnpu_lowering.py:7369`（修复前 `_lower_gemm` 入口）：不检查 `self.precision`，
  直接把 A/B 转成 F16 并走 stock/row-split f16 conv（`gemm_fused_conv` 记数）。
- `tools/xmnpu_lowering.py:8644 needs_int8_lowering()`：非量化 f32 图返回 False，故不会
  走 `xmnpu_onnx_int8.lower_int8_graph`，而是进入 Lowerer 的 f16 conv 路径。
- 对照：`tools/xmnpu_compile.py:536-539` 的 P1 f16-only 门已对 `compile_model(precision="f32", lowering="p1")`
  抛 E_DTYPE；缺口仅在直调 `lower_graph`。

## 修复（最小，单点）

- `tools/xmnpu_lowering.py:7369-7379`（`_lower_gemm` 入口）：当 `self.precision == "f32"`
  直接 `raise _err("E_DTYPE", ...)`，诊断包含 node/op、说明“非量化 f32 MatMul/Gemm 会
  静默落 f16 conv”，hint 指向 `precision="f16"` / P1（`--precision f16`）以及“P1 f32
  compute path 未实现；量化(QDQ/QLinear*) f32 走 quant route”。
- 未改 `Lowerer.__init__` 签名/接受范围、未改 `needs_int8_lowering`、未改 compile/CLI
  路由与默认、未加 f32 计算实现、未加静默 f16 fallback、未改 `xmnpu_guard.py`/内核库/
  合同/waiver/阈值/验收/AGENTS/roadmap。

## 修复前/后（同一最小图，`lower_graph` 直调，PYTHONPATH=tools）

图：`A float32[2,3] x B const float32[3,4] -> MatMul/Gemm -> Y float32[2,4]`。

- 修复前（main 6a118e5）：`precision="f32"` 返回 `ops=[('conv','f16')]`，
  `gemm_fused_conv=1`（静默 f16 conv；无警告）。
- 修复后：`precision="f32"` 抛 `XmnpuError E_DTYPE`：
  `[E_DTYPE] node='Y' op=MatMul MatMul 'Y': P1 lowering computes in f16 only; precision='f32' for a non-quantized MatMul/Gemm would silently fall back to f16 conv (hint: use precision='f16' (or lowering='p1' with --precision f16); a P1 f32 compute path is not implemented yet — use a quantized (QDQ/QLinear*) model for the f32 quant route)`
  （Gemm 同口径）。
- `precision="f16"` MatMul/Gemm：仍 `ops=[('conv','f16')]`，`gemm_fused_conv=1`（行为/plan 字节语义不变）。

## compile_model/CLI

- `compile_model(..., precision="f32", lowering="p1")` 对同类非量化 f32 MatMul 已在
  `tools/xmnpu_compile.py:536-539` fail-closed（E_DTYPE “P1 lowering computes in f16 only…”），
  本次确认无需修改；CLI 默认/auto 行为未改。

## 测试

新增 `tools/test_xmnpu_lower_graph_f32_failclosed.py`（6 项）：非量化 f32 MatMul/Gemm
`lower_graph` 抛 E_DTYPE + 结构化 hint；f16 MatMul/Gemm 仍产出 f16 conv plan；`needs_int8_lowering`
对 quant 图仍 True、对非量化 f32 MatMul 仍 False。

回归（worktree；缺失 gitignored 夹具用临时只读 symlink 指向主仓 artifacts/models/tools/npu/out/fsr4 fixtures，结束已清理，`git status` 干净；TMPDIR=/tmp）：

- `test_xmnpu_lower_graph_f32_failclosed.py` 6/6 PASS
- `test_xmnpu_gemm_chunking.py` 67/67 PASS
- `test_xmnpu_onnx_matmul_rank2_m.py` 24/24 PASS
- `test_xmnpu_guard.py` 214/214 PASS
- `test_xmnpu_p3_compat.py` 6/6 PASS（含 f32 quant 路由/`lower_graph(...,precision="f32")` int8 图）
- `test_xmnpu_passes.py` 34/35 PASS；1 失败 `test_conv_affine_densenet_local` 为本 worktree 缺
  `models/golden/densenet121.npz` 的夹具缺失（非本改动；临时补 golden 后可复核）
- `artifacts/xmnpu/qa/run_local_tests.py` 30/30 PASS（含 fsr402/full/fast/exact/e2e/scale/body/ct2d/p0/p36 等）
- `git diff --check` PASS

## 限制/兼容性

- 仅阻断“非量化 f32 MatMul/Gemm 经 Lowerer 走 f16 conv”的静默降级；不支持/不新增 f32
  MatMul 计算。quantized f32（QDQ/QLinear*，`needs_int8_lowering`）路径不受影响。
- CLI `--precision auto` 仍不自动把 f32 MatMul 路由到 Route A f16（维持现状）；显式
  `--precision f16`/`--lowering p1` 为受支持路径。
- 发现的兼容性影响：仓内无“非量化 f32 MatMul/Gemm 直调 lower_graph 期望成功”的测试；
  现有 f32 lower_graph 用例为 int8/量化图（`p3_compat`/`passes`/int8 相关）均保持 PASS。
