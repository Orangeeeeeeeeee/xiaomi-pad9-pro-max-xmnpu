# Q70：Route A（f16 conv GEMM）精度/CLI 契约决策备忘

- 只写备忘（不改代码/测试/验收/AGENTS/roadmap、不触设备、不 push）。基线 main `6a118e5`（R126），分支 `qwen/p2-gemm-precision-memo`。
- 环境 `tools/mlvenv/bin/python`（numpy 2.4.6/onnx 1.24.0）；探针在 worktree `.q70-tmp`（用后已删）。输入：Q57 审计、Q65/Q66/OC 单窗、`notes/xmnpu-p4-ulp-fix.md` §0、`notes/xmnpu-v1-acceptance.md`、roadmap §0、AGENTS.md。

## §0 结论摘要（main 6a118e5 实测复核，最小 f32 MatMul 模型，主机）

- **P1-1**：CLI 默认 `--precision auto` 与 `--precision f32` 对 f32 MatMul **不自动走 Route A**，给结构化 E_LOWERING 诊断（列 P0 可 lower 算子）；动态输入图 exit 3、常量折叠图 exit 2；**无静默降级**。显式 `--precision f16`（或 `--lowering p1`）exit 0、plan 1075B。
- **P1-2**：f16 GEMM 数值契约实为 **Path C**（atol/rtol=2e-2；mobilenetv2 0.05、candy/mosaic 0.6 特例）；严格 ≤2 ULP 仅诊断且当前不达标。roadmap §0/验收/p4-ulp-fix §0 **已采纳 Path C**（2026-12-28 用户 m27439）；**唯一残留旧措辞在 AGENTS.md:14 与 :78**（仍写"浮点 ≤1–2 ULP"）。
- **P2-1**：直接 API `lower_graph(precision="f32")` 对非量化 MatMul **静默落 f16 conv**（dtype=f16、gemm_fused_conv=1、无警告），与 f16 输出逐同；CLI/`compile_model` 层已 fail-closed，缺口仅在直调 `lower_graph`。
- P2-2 K≥8177 清晰拒绝（split-K 未实现）；P2-3 rank-1 给通用图输入 rank 诊断。均非崩溃。

## §1 三条行为实测（file:line + 命令/输出）

**P1-1**：解析 `tools/xmnpu_compile.py:42` VALID_PRECISIONS、`:1013-1015` `--precision` 默认 `auto`；路由 `:483` `use_p1=(lowering=="p1") or (lowering=="auto" and precision=="f16")` → auto+f32 走 P0；`:543` 非 P1 算 `lowerable_diagnostics`；`:595-610` 有 diags→`lowering_unsupported`；`:1167-1168`→exit 3；`:536-539` P1 f16-only 门（仅 use_p1）。实测 `mm_dyn.onnx`（图输入 A[2,3]f32×常量 B[3,4]）：默认 auto→`rc=3`+`[E_LOWERING] op 'MatMul' ... no legacy P0 lowering`；`--precision f32`→同 `rc=3`；`--precision f16 --reference`→`rc=0, plan=1075B`。边界：全常量模型折叠后走 `to_legacy_ir`→旧前端拒 MatMul→`rc=2`。两路径均结构化诊断、无静默接受。**不存在自动降级**。

**P1-2**：契约常量 `test_xmnpu_onnx_gemm_rank2_m.py:54-55`、`test_xmnpu_gemm_oc_flatten_batch.py:70-71`、`test_xmnpu_gemm_chunking.py:58-59` 均 `ATOL=RTOL=2e-2`；特例见 `notes/xmnpu-candy-mosaic-f16-tolerance.md`/验收 §0。roadmap §0、`xmnpu-v1-acceptance.md` 顶、`xmnpu-p4-ulp-fix.md` §0 已写 Path C（默认 0.02/0.02；严格 ≤2 ULP 仅诊断、当前全量 strict Fail；Path A 通用 f32 累加 conv 列 v1.x 不阻断）。**冲突仅余 AGENTS.md:14（"浮点 ≤1–2 ULP"）与 :78（"f16 目标 ≤1–2 ULP"）**。严格 ULP：`tools/xmnpu_ulp_report.py` host-only；R125 单窗 max=64 ULP、>2=57（不达 ≤1–2），**不得写 PASS**。

**P2-1**：`tools/xmnpu_lowering.py:303-305` `Lowerer.__init__` 接受 f32（hint 却写"f32 is legacy-only"）；`:7366 _lower_gemm` **不检查 self.precision**，恒 `.astype(F16)` 走 f16 conv；`:8644 needs_int8_lowering` 对非量化 f32 返 False→进 Lowerer。实测 `lower_graph(g,precision="f32")`→`ops=[('conv','f16')]`、`gemm_fused_conv=1`、note `MatMul lowered as 1x1 conv`，**无警告**，与 f16 逐同。对照：`compile_model(precision="f32",lowering="p1")` 非量化图已 fail-closed（`xmnpu_compile.py:536-539` E_DTYPE，`test_xmnpu_onnx_gap1d.py:425` 已断言）。测试影响：现有 `lower_graph(f32)` 调用（`test_xmnpu_p3_compat.py:179`、`test_xmnpu_passes.py:1655`）均 int8/量化图经 `needs_int8_lowering` 路由，**不受 f16 路径 fail-closed 影响**；无测试对非量化 MatMul 期望 f32 静默 f16。

**P2-2/P2-3**：`xmnpu_convgen.py:1063 gemm_f16_limits`→`max_k_by_n.n_ge_9=8176`（实测）；shapes §5：K≤8176 支持、K≥8177 拒绝（需 split-K，未实现）；`:1098 _gemm_wrap_error` 包装 GEMM 上下文+`0x80000` hint。实测 K=10000→`E_LOWERING ... cannot satisfy p5+p6+p7<0x80000`。rank-1 MatMul→`E_LOWERING graph input 'A' has unsupported rank 1 ([3]); P1 lowering handles rank-4/3/2`（通用图输入 rank 诊断先于 `_lower_gemm`）；`_lower_gemm:7373-7374` 亦拒 rank≠2。均清晰诊断、非崩溃。

## §2 冲突矩阵

| 项 | 现状（实测） | 冲突/风险 | 涉及文件 |
|---|---|---|---|
| P1-1 | auto/f32 不路由 Route A，exit 3/2 清晰诊断；需显式 f16 | 易用性：f32 输入不能自动接受 | xmnpu_compile.py:483/536/1167；README:52 |
| P1-2 | 契约=Path C 2e-2；严格 ULP 仅诊断且 Fail | **AGENTS.md:14/:78 仍写 ULP ≤1–2**，与 roadmap/验收不一致 | AGENTS.md:14,78；roadmap §0；acceptance；p4-ulp-fix §0 |
| P2-1 | 直调 lower_graph(f32) 静默 f16 conv，无警告 | 违反"禁止静默降级"；API 用户误得 f16 | xmnpu_lowering.py:303-305,7366,8644 |
| P2-2 | K≥8177 拒绝（split-K 未实现） | 大 K 模型不可编译（清晰诊断） | xmnpu_convgen.py:1063,1098 |
| P2-3 | rank-1 通用 rank 诊断 | 诊断非 MatMul 专属（可读性） | xmnpu_lowering.py:7373 |

## §3 选项与推荐

- **P1-1**：A 保持显式+强化诊断/文档（**推荐**，零行为变更/零回归，仅 README/验收/`--help` 明确"f32 MatMul 需 `--precision f16`/`--lowering p1`"）；B `auto` 接受 f32 输入并提示/记录"Route A f16 计算"（改 `:483`，需新增 note/报告字段+测试，触及精度契约，风险中，留 v1.x 待用户确认）；C 其它。
- **P1-2**：统一口径=把 AGENTS.md:14/:78 更新为"模型级 Path C（声明 atol/rtol，默认 0.02/0.02+已声明特例）；严格 ≤2 ULP 仅诊断"，与 roadmap §0/验收/p4-ulp-fix §0 对齐。**需用户/lead 授权**（AGENTS 属硬约束，本任务不实施）；涉及 AGENTS.md:14,78（最小 diff），可选同步 README:35。**严禁把诊断 ULP Fail 写成 PASS**。替代（仅 v1.0 声明 Path C 不改 AGENTS）会留旧措辞误导，**不推荐**。
- **P2-1**：fail-closed（**推荐**）vs 显式 `allow_f16_fallback`。fail-closed：在 `lower_graph`（`:8644` 后）或 `Lowerer.__init__`（`:303`）对非量化 f32 图 raise E_DTYPE/E_LOWERING（与 compile:536-539 同口径），最小 1 处；现有 f32 lower_graph 测试均 int8 图不受影响，需新增 1 条负向断言；风险低。`allow_f16_fallback` 更灵活但增 API 面/测试，留 v1.x。
- **P2-2/P2-3**：P2-2 split-K=v1.x 新功能（新内核/ELF，工作量大，当前清晰拒绝可接受）；P2-3 rank-1 诊断专属化=v1.x 可读性（当前通用诊断已 fail-closed，非阻断）。均**不列 v1.0 前必须**。

## §4 最小 diff 草案（不实施，供裁决）

- P1-2（AGENTS.md，需授权）：`:14` "浮点 ≤1–2 ULP"→"浮点按声明 atol/rtol 容差（默认 0.02/0.02+已声明特例；严格 ≤2 ULP 仅诊断）"；`:78` "（f16 目标 ≤1–2 ULP）"→"（f16 模型级门禁为声明 atol/rtol；严格 ≤2 ULP 仅诊断指标，见 notes/xmnpu-p4-ulp-fix.md §0）"。
- P2-1（xmnpu_lowering.py，1 处）：`lower_graph` 在 `needs_int8_lowering` False 且 `precision=="f32"` 时 `raise _err("E_DTYPE","P1 lowering computes in f16 only; precision='f32' requires a quantized (int8/u8) graph", hint="use precision='f16', or a QDQ/QLinear* model for the f32 quant route")`；新增 1 条负向测试。
- P1-1（文档，零代码）：README/验收/`--help` 补"f32 MatMul 需显式 `--precision f16`/`--lowering p1`"。

## §5 发布前决策清单

| 项 | v1.0 前必须 | 可带限制发布 | v1.x | 拍板人 | 所需证据 |
|---|---|---|---|---|---|
| P1-2 口径统一（AGENTS:14/78） | **是**（防验收歧义） | — | — | 用户/lead（AGENTS 授权） | 本备忘+p4-ulp-fix §0 |
| P2-1 fail-closed | 建议是（防静默降级，1 处低风险） | 否（违反硬约束） | — | lead | 负向测试+现有 f32 测试不受影响 |
| P1-1 显式路由 | 否（文档说明即可） | **是**（带"需显式 f16"限制） | auto 接受 f32（选项 B） | lead/用户 | README/验收措辞 |
| P2-2 split-K | 否 | **是**（K≥8177 清晰拒绝） | 是 | lead | shapes §5+convgen 限额 |
| P2-3 rank-1 诊断专属化 | 否 | **是**（通用诊断已 fail-closed） | 是 | lead | 实测诊断 |

## §6 残留风险 / 待用户决策

- **待裁决**：① P1-2 是否授权改 AGENTS.md:14/78 为 Path C 口径（硬约束文件）；② P2-1 用 fail-closed 还是 `allow_f16_fallback`；③ P1-1 选项 A（显式，推荐）还是 B（auto 接受 f32，需确认 f32 输入可接受 f16 计算）。
- 残留风险：P1-1 选 B 触及精度契约（f32 输入得 f16 计算），须用户确认；P2-1 fail-closed 须确认无外部 API 用户依赖 f32 静默 f16（仓内测试无此依赖）；严格 ULP 当前全量 Fail，**任何文档/报告不得写成达标**。
- 本备忘未改任何代码/测试/验收/AGENTS/roadmap；未触设备；未 push；临时探针 `.q70-tmp` 已删。