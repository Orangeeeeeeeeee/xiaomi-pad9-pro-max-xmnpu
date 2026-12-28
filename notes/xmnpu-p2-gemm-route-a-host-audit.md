# Q57：Route A（f16 conv GEMM）主机端到端覆盖/差距审计

- 任务：Q57 只读主机审计（不触设备、不改代码、不 push）。基线 main `c45838b`（R120），分支 `qwen/p2-gemm-route-a-audit`。
- 输入：Q47 `notes/xmnpu-p2-ab2b-compiler-production-gaps.md`、Q56 笔记（`f6cbe45`，分支 `qwen/p2-ab2b-prod-gap-refresh`，未合入 main）、`notes/xmnpu-p2-gemm-shapes.md` §5、当前 main 代码。
- 环境：统一 `tools/mlvenv/bin/python`（numpy 2.4.6 / onnx 1.24.0）。worktree 缺 gitignored 夹具（`artifacts/`）：guard registry 测试需主仓夹具只读 symlink（用后已删）；临时产物在 worktree `.audit-tmp`（用后已删）。**未触设备**（dev_verify 仅主机模式，无 `--run-device`）。

## §0 结论摘要

Route A（ONNX MatMul/Gemm rank-2/3 → `xmnpu_lowering._lower_gemm` → `xmnpu_convgen.lower_gemm` → 1×1 stock conv f16）主机端到端**可用**：importer→lowering→compile→interpret→guard 全链路通过；9 个专用测试脚本共 **316 项全 PASS**；dev_verify 主机单窗 PASS（M=4,K=64,N=32，plan/ELF 产出，guard plan/elf/host 全 PASS）。所有不支持变体均给**结构化诊断**（E_* 错误码），未发现静默接受。设备侧仅引用 Q47 既有单窗证据（max_abs 0.00088，2026-12-28），本审计未新增真机证据。主要差距不在 Route A 路径本身，而在：CLI 默认 precision 不把 f32 MatMul 路由到 P1、精度契约（2e-2 vs ULP）未入验收口径、K≥8177 无 split-K、f32 API 直调静默走 f16 conv。

## §1 代码路径与支持面（file:line）

- importer：`tools/xmnpu_onnx_importer.py:3293 _op_MatMul`（rank≥1、batch 广播 :3315、dtype 一致 :3302、FLOAT_DTYPES={f32,f16,f64}（`xmnpu_ir.py:91`）、max_rank/max_numel :3324/:3326）；`:3337 _op_Gemm`（仅 2-D :3353、alpha/beta float、transA/transB `bool_attr_int` :650 仅 0/1 否则 E_ATTR_VALUE、C dtype :3349、C 广播 :3370/:3374）。QLinearMatMul 独立 int8 路由 `:3047`（本审计不覆盖）。
- lowering：dispatch `tools/xmnpu_lowering.py:8281`（MatMul/Gemm→`_lower_gemm`）；`:7318 _lower_gemm`：rank-3→`:7667 _lower_matmul_batch`（shared/per-batch B、batch=1 广播）；rank≠2 拒绝 :7326；B 必须常量 :7333/:7709；MatMul 强制 alpha=beta=1/transA=transB=0 :7338；transA=1 常量 A 物化转置 :7347+、动态 A（f16 rank-2）copy2d 转置 :7438+；transB 权重 :7392；Gemm C 常量 :7480、形状 scalar/[N]/[1,N]/[M,N]/[M,1] :7492-7515；flatten 视图全窗 conv 融合 :7527+；rank-2 物化 A 1×1 conv（M>1 行）:7596+；stock smem 溢出→convgen `rows=True, oc_chunk_policy="balanced"` :7620+。precision 门 :300-305（f16；f32 legacy-only）。
- convgen：`tools/xmnpu_convgen.py:1365 lower_gemm`（仅 f16 :1380；rows=True :1408+；flatten 全窗 :1432+；gemm_f16 回退 :1456+）；限额 `:1063 gemm_f16_limits`、诊断包装 `:1098 _gemm_wrap_error`。安全域（shapes §5）：任意 M≥1、N≥1、**1≤K≤8176**；K≥8177 清晰拒绝（需 split-K，未实现）。
- 图编译器无 gemm IR 节点：`tools/xmnpu_graph_compiler.py:233 OPS`（Q47 G-P0-1）；interpret 参考 `:1242`（经 conv 参考覆盖 1×1 GEMM）。
- CLI：`tools/xmnpu_compile.py:483 use_p1=(lowering=="p1") or (lowering=="auto" and precision=="f16")`；`:42 VALID_PRECISIONS`；`:49 EXIT_LOWERING_UNSUPPORTED=3`。

## §2 覆盖矩阵（主机实测）

| 变体 | 状态 | 证据（脚本/探针 → 结果） |
|---|---|---|
| MatMul rank-2 f16 M=1 / M>1 非 16 对齐 (3,3,4)(4,5,6)(5,4,3)(3,8,6)(4,7,5) | ✅ | test_matmul_rank2_m 24 PASS（max_abs 0.002198/0.0007451） |
| MatMul 动态 A（图输入 rank-2）/ 常量 A | ✅ | 同上（A 为图输入）；常量 A 经折叠 nodes=0（探针 P13） |
| Gemm rank-2 M>1 transB=0/1、alpha(0.5/2.0)/beta(1/2)、C=omitted/scalar/[N]/[1,N]/[M,N]/[M,1] | ✅ | test_gemm_rank2_m 46 PASS |
| Gemm transA=1 常量 A / 动态 A(f16 rank-2) | ✅ | test_gemm_transa 63 PASS；transa_dynamic 23 PASS（worst 0.006886） |
| MatMul batch rank-3 [B,M,K]×rank-2/rank-3 B、batch=1 广播 | ✅ | test_matmul_batch 19、b3 30、bcast 37 PASS |
| 超 stock smem 大形状→convgen 行/OC 分块（(8,1024,256)(32,512,512)(2,8000,16) 等） | ✅ | test_gemm_chunking 67 PASS |
| K≥8177 | ❌ 清晰拒绝 | chunking budget reject K=10000/8192；shapes §5 |
| rank-1 / rank-4+ MatMul | ❌ 清晰拒绝 | 探针 P4/P7（E_LOWERING） |
| 动态 B / 动态 C | ❌ 清晰拒绝 | 探针 P5/P6/P14（E_LOWERING） |
| transA/transB∉{0,1}、dtype 不一致、f64 | ❌ 清晰拒绝 | 探针 P8/P9/P3（E_ATTR_VALUE/E_DTYPE/E_LOWERING） |
| 动态 shape：未绑定符号 | ❌ importer E_DYNAMIC_SHAPE | 探针 P10 |
| 动态 shape：`--shape` 绑定后 | ✅ | 探针 P10 shape-bound LOWER-OK |
| CLI `--precision f16` 编译（plan/ir/report，--reference interpret fnv64） | ✅ exit 0 | cli_f16（status=ok，plan 1075B） |
| CLI 默认 auto / `--precision f32` + f32 MatMul | ❌ P0 legacy 无 MatMul，exit 3 + 诊断 | cli_auto/cli_f32 |
| interpret 参考（f16 conv 路径） | ✅ | 测试经 `GC.interpret`（graph_compiler:1242） |
| dev_verify 主机单窗（compile_model+bundle+ELF+guard plan/elf/host） | ✅ exit 0 | xmnpu_dev_verify_gemm_conv.py（waived=31） |
| guard gemm v5 registry（S1/K2/K4 fail-closed、static8 pass） | ✅ 7/7（需夹具） | test_guard_gemm_v5_registry |

## §3 失败/诊断表（均为结构化错误码，无静默）

| 场景 | 错误码 | 诊断点 |
|---|---|---|
| rank-4 MatMul | E_LOWERING | lowering:7326 |
| rank-1 MatMul | E_LOWERING | 图输入 rank 诊断先触发（generic，非 MatMul 专属） |
| 动态 B（MatMul/Gemm/batch） | E_LOWERING | lowering:7333/7709 |
| 动态 C（rank-2） | E_LOWERING | lowering:7480 "C operand must be constant" |
| transA/transB∉{0,1} | E_ATTR_VALUE | importer:650 |
| A/B dtype 不一致 | E_DTYPE | importer:3302/3347 |
| C 不可广播 | E_SHAPE_INFER | importer:3370/3374 |
| f64 输入 | E_LOWERING | lowering:300-305 precision 门 |
| K≥8177 | E_LOWERING（ConvGenError 包装，含 GEMM 上下文/smem 数） | convgen:1098 |
| 未绑定动态 shape | E_DYNAMIC_SHAPE | importer |

## §4 缺口与建议（不实施，按风险排序）

- **P1-1 CLI 默认路由**：`--precision auto`（默认）不把 f32 MatMul/Gemm 路由到 P1（compile:483），默认调用得 lowering_unsupported exit 3。诊断清晰但默认体验差。建议：README/验收文档明确 `--precision f16`（或 `--lowering p1`）；或评估 auto 对非量化 f32 图解析到 P1 f16（涉及精度契约，需 lead 裁决）。
- **P1-2 精度契约未入验收**：Route A 数值容差 ATOL=RTOL=2e-2（Path C，shapes §5/测试），roadmap §0 口径为"浮点 ≤1–2 ULP"。两者不一致，需在验收文档显式声明 GEMM 适用 Path C 契约（f16 累加顺序+容差），避免验收歧义。
- **P2-1 f32 API 静默 f16**：`lower_graph(precision="f32")` 直调对 MatMul 发 f16 conv 且无警告（探针 P2，conv dtype=f16）；CLI 安全（f32→P0 拒绝）。建议 Lowerer 加 precision/dtype 一致性诊断或 note。
- **P2-2 K≥8177 无 split-K**：大 K 模型不可用，需新内核/ELF（Gate M2 生成式后端）。当前拒绝诊断清晰。
- **P2-3 rank-1 诊断欠专属**：拒绝经 generic 图输入 rank 消息，可补 MatMul 专属提示（低优先）。
- **P2-4 QLinearMatMul 未审计**：int8 路由独立（importer:3047/onnx_int8:1103），量化 GEMM 验收需另立审计。

## §5 证据与复现命令

- 测试（均 exit 0，TMPDIR=worktree `.audit-tmp`）：`tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_rank2_m.py`（24）、`test_xmnpu_onnx_gemm_rank2_m.py`（46）、`test_xmnpu_onnx_matmul_batch.py`（19）、`test_xmnpu_onnx_matmul_bcast.py`（37）、`test_xmnpu_onnx_matmul_b3.py`（30）、`test_xmnpu_onnx_gemm_transa.py`（63）、`test_xmnpu_onnx_gemm_transa_dynamic.py`（23）、`test_xmnpu_gemm_chunking.py`（67）、`test_xmnpu_guard_gemm_v5_registry.py`（7，需 `artifacts/xmnpu/{p2gemm_static,p2tmaloop_v5}` 主仓夹具 symlink，无夹具时 5 FAIL=GUARD_IO_ERROR，纯夹具问题）。
- dev_verify 主机：`tools/mlvenv/bin/python tools/xmnpu_dev_verify_gemm_conv.py --out-dir .audit-tmp/dev_verify` → HOST/OFFLINE PRECHECK PASS，plan 1076B/elf 5168B/guard plan+elf+host PASS waived=31，exit 0（未触设备）。
- CLI：`tools/xmnpu_compile.py <p1.onnx> --precision f16 --out .audit-tmp/cli_f16 --reference` → status=ok exit 0（plan.xkg/ir_v2.json/compile_report.json 含 fnv64）；`--precision f32`/默认 auto → lowering_unsupported exit 3 + E_LOWERING 诊断（hint 列 P0 可 lower 算子）；`--analyze-only` → 仅诊断。
- 探针矩阵：临时脚本 `.audit-tmp/probe_route_a.py`（P1–P14，import_onnx+lower_graph 接受/拒绝实测；用后删除，不入仓库）。
- 夹具依赖：仅 guard registry 测试需主仓 artifacts 夹具；其余测试自包含（tempfile）。设备证据全部引用 Q47/Q56 既有记录，本审计未新增。

---
_最后更新：2026-12-29（Q57 只读主机审计；基线 c45838b）。仅新增本笔记，未触设备、未改代码、未 push。_
