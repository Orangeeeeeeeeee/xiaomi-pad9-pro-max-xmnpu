# Q74：Q70 Route A 精度/CLI 契约备忘独立复核
- 只复核（不改代码/测试/验收/AGENTS/roadmap、不触设备、不 push）。基线 `f0c8ac2`（R127），分支 `qwen/p2-gemm-precision-memo-review`。复核对象 `qwen/p2-gemm-precision-memo`@`afa7914` 备忘（60 行，仅新增笔记、无代码改动——已确认）。
- 环境主仓 `tools/mlvenv/bin/python`（只读）；探针 `/tmp/q74-probe`（用后删）；TMPDIR=/vol1。模型：最小 f32 MatMul（A[2,3]f32 图输入 × B[3,4]f32 常量 → Y[2,4]）。
## §0 结论
**PASS（有条件）**：Q70 三大断言（P1-1/P1-2/P2-1）在基线 `f0c8ac2` 实测全部复现，行号/常量吻合；三建议合理且最小。条件：P1-2 AGENTS 措辞改动需用户/lead 批准；P2-1 fix 正在另一任务实施（本任务不实施）。
## §1 实测结果
| 断言 | 命令/方法 | 结果 | 判定 |
|---|---|---|---|
| P1-1 auto/f32 不走 Route A、无静默降级 | `xmnpu_compile.py mm.onnx [--precision f32]` | rc=3 `[E_LOWERING] op 'MatMul' no legacy P0 lowering`，无 plan.xkg（仅 report/IR 诊断件） | ✓ |
| P1-1 显式 f16/p1 产 plan | `--precision f16`/`--lowering p1` | rc=0，plan=1075B（与备忘一致） | ✓ |
| P1-1 全常量折叠图 | `mm_const.onnx` 默认 | rc=2 legacy P0 前端拒 MatMul | ✓ |
| P1-2 契约=Path C 2e-2；AGENTS:14/:78 仍 ULP | grep 常量+文档比对 | 3 测试文件 ATOL=RTOL=2e-2；roadmap/acceptance/p4-ulp-fix §0 已 Path C；AGENTS:14/:78 仍 ≤1–2 ULP | ✓ 冲突属实 |
| P2-1 直调 lower_graph(f32) 静默 f16 conv | `lower_graph(import_onnx(mm),precision="f32")` | ops=[('conv','f16')]、gemm_fused_conv=1、diagnostics=[] 无警告、与 f16 逐同 | ✓ |
| P2-1 compile_model 层 fail-closed | `compile_model(precision="f32",lowering="p1")` | E_DTYPE "P1 lowering computes in f16 only" | ✓ |
| P2-1 现有 f32 lower_graph 测试不受影响 | p3_compat:179/passes:1655 | 均 int8/QDQ 量化图，走 needs_int8_lowering | ✓ |
行号核对（f0c8ac2）：compile.py:42/483/536-539/543/595-610/1013-1015/1167-1168、lowering.py:303-305/7366/8644、exit 0/2/3 全部吻合（Q70 基线 6a118e5→R127 无偏移）。
## §2 问题分级
- **P0**：无（无崩溃、无静默成功、无验收误判）。
- **P1**：① AGENTS.md:14/:78 ULP 措辞与 roadmap/验收 Path C 不一致（入口提示误导验收口径）；② 直调 lower_graph(f32) 静默 f16，违反"禁止静默降级"硬约束（fix 另一任务进行中）。
- **P2**：① P1-1 诊断 hint 未指向 `--precision f16`/`--lowering p1`（易用性）；② "无产物"宜精确为"无 plan.xkg/ELF，仅 report/IR 诊断件"（实测 auto/f32 写 compile_report.json+ir_v2.json）。
## §3 Q70 三建议核对
- **P1-1=A（显式+文档）**：✓ 合理且最小（零行为变更/零回归）。README:52 已说明。可选小改进：E_LOWERING hint 补"use --precision f16/--lowering p1"。B（auto 接受 f32）触及精度契约，留 v1.x——同意。
- **P1-2=统一 AGENTS**：✓ 位置正确（AGENTS 为入口硬约束文件，:14 虽声明"以 roadmap §0 为准"但行内摘要过期）。仅改 README/验收不解决入口文件矛盾，故推荐 AGENTS 最小补丁（§4）；需用户/lead 批准。**严禁把 strict ULP Fail 写成 PASS**。
- **P2-1=fail-closed**：✓ 1 处、低风险、现有测试不受影响（实测），需新增 1 条负向测试。allow_f16_fallback 留 v1.x——同意。需确认无外部 API 用户依赖 f32 静默 f16（仓内测试无此依赖）。
## §4 AGENTS.md 最小措辞补丁草案（不实施，需批准）
```diff
--- a/AGENTS.md
+++ b/AGENTS.md
@@ -14 +14 @@
-- 验收口径以 `notes/xmnpu-general-compiler-roadmap.md` §0 为准：≥15 个真实模型真机通过、浮点 ≤1–2 ULP、
+- 验收口径以 `notes/xmnpu-general-compiler-roadmap.md` §0 为准：≥15 个真实模型真机通过、浮点按声明 atol/rtol 容差（v1.0 模型级门禁默认 0.02/0.02+已声明特例；严格 ≤1–2 ULP 仅诊断指标，Path A 通用 f32 累加列 v1.x，见 `notes/xmnpu-p4-ulp-fix.md` §0），
@@ -78 +78 @@
-- **精度约定**：浮点对比 ONNX Runtime/NumPy 参考需声明累加顺序与容差（f16 目标 ≤1–2 ULP）；
+- **精度约定**：浮点对比 ONNX Runtime/NumPy 参考需声明累加顺序与容差（v1.0 模型级 f16 门禁为声明 atol/rtol Path C，默认 0.02/0.02；严格 ≤1–2 ULP 仅诊断指标，见 `notes/xmnpu-p4-ulp-fix.md` §0 与验收 §0）；
```
注：此补丁仅对齐 AGENTS 行内摘要与已裁定 roadmap §0 Path C（2026-12-28 用户 m27439），不改验收口径/阈值/默认行为；保留 ≤1–2 ULP 为 v1.x/严格诊断目标。
## §5 需用户/lead 裁决点
1. **P1-2**：是否批准按 §4 草案改 AGENTS.md:14/:78 为 Path C 口径（硬约束文件）？
2. **P2-1**：fail-closed（推荐）还是 allow_f16_fallback？（fix 另一任务进行中，本任务不实施）
3. **P1-1**：选项 A（显式，推荐）还是 B（auto 接受 f32，需用户确认 f32 输入可接受 f16 计算）？
- 本任务未改任何代码/测试/验收/AGENTS/roadmap；未触设备；不 push；探针已删；工作树 clean。