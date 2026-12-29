# P2-1 评审：`lower_graph(f32)` 非量化 MatMul/Gemm fail-closed（2026-12-29）

评审者：beam-f32-review（只读，worktree `beam/p2-f32-failclosed-review`，基线 `f37a0d0` vs `6a118e5`）。

## 结论：PASS（可进入 R129 集成）

## Diff 审查
- 变更仅 `tools/xmnpu_lowering.py` +11 行 + 测试 126 行 + 笔记 70 行；`git diff --check` 通过。
- Gate 位于 `_lower_gemm` 入口、分支前，覆盖 MatMul/Gemm 的 rank2/rank3/batched/transA 路径；
  `self.precision == "f32"` 时抛结构化 `E_DTYPE`，节点/op/hint 完整；f16 路径字节语义不变。
- 路由正确：`needs_int8_lowering` 先分流 QDQ/QLinear*（含 QLinearMatMul）到 int8 路由，
  非量化 f32 才进入 Lowerer；gate 不误伤量化路径或其它算子。
- 未改 Lowerer 签名/默认/guard/合同/waiver/验收/AGENTS/roadmap；符合 AGENTS 硬约束。

## 实测
- `test_xmnpu_lower_graph_f32_failclosed.py` 6/6 PASS；独立探针：f32 MatMul/Gemm → E_DTYPE+hint；
  f16 → `conv f16`、`gemm_fused_conv=1`；`F32` 大小写亦拦截；`probe_lowering` → supported=False。
- `test_xmnpu_gemm_chunking.py` 67/67；`test_xmnpu_onnx_matmul_rank2_m.py` 24/24；
  `test_xmnpu_guard.py` 214/214；`test_xmnpu_p3_compat.py` 6/6；`run_local_tests.py` 30/30；
  `test_xmnpu_passes.py` 35/35（symlink 补齐 gitignored 夹具后）。

## 问题分级
- P0：无。
- P1：无（阻断性）。
- P2（建议后续，不阻断集成）：
  1. 测试 `test_f16_plan_bytes_stable_for_matmul` 断言较弱（无 meta 时仅断言输出名）；
     可加强为断言 `legacy_ir` 节点/IO dtype=f16、shape [2,4]。
  2. `lower_graph(precision="f32")` 对非 MatMul 算子（如 Conv）仍静默落 f16；与 compile_model
     P1 f16-only 门一致的“全图 fail-closed”未覆盖。属 P2-1 范围外，留后续或 v1.x。
  3. precision 别名 `"fp32"/"float32"` 在 `__init__` 即 E_LOWERING（非 gate），与 compile 侧一致；
     若需统一可加别名归一，但非本任务范围。

## 对 R129 集成与残余风险
- 建议集成：改动最小、回归全绿、无静默降级；R129 合入前再跑一遍 worktree 全量即可。
- 残余：f32 计算路径仍未实现（P1-1/P1-2/P2-1 方案仍待用户/lead 裁决）；
  严格 ULP 仍 Fail，文档不得写达标；CLI `--precision auto` 不自动路由 f32 MatMul 至 Route A。
