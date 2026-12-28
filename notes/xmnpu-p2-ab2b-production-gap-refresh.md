# Q56：AB2b 生产化差距审计基线刷新（c45838b）

- 任务：Q56 只读离线审计（主机侧；不触设备、不改代码、不 push）。基线 main `c45838b`（R120），分支 `qwen/p2-ab2b-prod-gap-refresh`。
- 输入：Q47 差距表（`notes/xmnpu-p2-ab2b-compiler-production-gaps.md`，基于 `cf7dcee`）、Q55 字段假设（`4be3a1f`，未合入）、W4b 设计（`117de46`，未合入）、Q53/Q54 审计（main）、当前 main 代码。
- 范围：仅离线代码/笔记核对，**未触设备、未新增真机证据**；设备结论引用既有笔记。

## §0 结论摘要

R118–R120 已把 M8N/W2/W3/W4a 的 guard 合同、生成器、runner、测试脚本与文档/SDK 全部集成入 main（Q47 G-P0-5/G-P2-2 闭合，G-P1-3 部分闭合）。**生产化核心差距未变**：生成式后端仍硬限 box_rows=1/拒 row_tiles>1（发不出 B box8）、无 GEMM f32 IR 节点、无 8 节点共享 B lowerer、oracle/interpret 不覆盖 AB2b f32、guard 不校验 p3[1]/f00/f10、无性能 A/B。Q53-P2 三项修复在 `ice/batch-r121`（`444b187`）/`ice/p2-ab2b-w4a-p2fix`（`ffb068f`）**待集成**（非 c45838b 祖先）。推荐第一增量＝**Route A**（现有 f16 conv GEMM 路线，已 dev-verify）；**Route B（M8N f32 IR 路径）暂不投入**。

## §1 Q47 条目现状核对表（c45838b）

| # | 状态 | 当前证据（file:line） |
|---|------|----------------------|
| G-P0-1 无 GEMM/MatMul f32 IR 节点 | **仍开放** | `tools/xmnpu_graph_compiler.py:233` OPS 无 gemm；MatMul/Gemm 为图级 op（`xmnpu_onnx_importer.py:3293/3337`），经 `xmnpu_lowering.py:7318 _lower_gemm`→`xmnpu_convgen.py:1365 lower_gemm`→1×1 conv f16；AB2b f32 3-desc 无 IR 节点 |
| G-P0-2 K=8 静态展开仅手写探针 | **仍开放** | `tools/xmnpu_tilegen.py:66-72` LIMITS box_rows=1；`tools/xmnpu_tileir.py:574-592` 拒 row_tiles>1（c29 设备证据）；M8N 生成器 `tools/xmnpu_p2_tma_probe_m8n.py`（1161 行）已入 main 但为手写探针，非生成式后端 |
| G-P0-3 B box8/窗口 0x8000 无生产 lowerer | **仍开放** | `tools/xmnpu_tileir.py:28` 硬编码 B 窗口 0x2000（另 :847-848/:1188/:1284-1288）；runner `tools/npu/src/xmnpu_kgraph_run.cpp:851-878 build_tma_desc`（p3[1]@:875-876）通用、box8 可用（M8N 验证）；阻塞在无 lowerer |
| G-P0-4 8 节点共享 B 布局无 lowerer | **仍开放** | `xmnpu_graph_compiler.py:555-566 add_alias`/`:1224-1234` plan writer subbuf 可用；runner `xmnpu_kgraph_run.cpp:1544-1553` subbuf 可用；无 op 发出 8 GEMM 共享 B+逐节点 A/C subbuf（M8N plan 手写） |
| G-P0-5 M8N/W2 guard 合同未合并 | **已闭合** | M8N `tools/xmnpu_guard.py:8058/8064`、W2 :8133/8139、W3 :8197/8201、W4a :8234/8238；plan-check :12384-12825；REVIEWED_P1 :742；R118/R119/R120 序贯集成，Q53 实跑 guard 214 全过 |
| G-P1-1 oracle/interpret 缺口 | **仍开放** | M8N oracle 为生成器内独立标量 f32 两步舍入；`xmnpu_graph_compiler.py:1242 interpret()` 不覆盖 AB2b 3-desc f32；精度契约 f16 Path C ≠ 探针 bit-exact f32 |
| G-P1-2 guard 不校验 p3[1]/f00/f10 | **仍开放** | `xmnpu_guard.py:10276-10283` 仅查 p3[3]==1、p3[2]∈{1,4}（:278）；无 p3[1] 校验、无 f00/f10 解码；waiver 文案 "device NOT RUN"（:860-880）未更新 |
| G-P1-3 测试未入 QA | **部分闭合** | 测试脚本已入 main（`test_xmnpu_p2_tma_probe_m8n/w2/w3/w4a.py`，M8N 16/W4a 34/W2 18/W3 30 项）；但 QA 清单 `artifacts/xmnpu/qa/run_local_tests.py:22-49`（26 项）不含；Q53 独立跑全过 |
| G-P1-4 runner SHA 窗前重测 | **证据已变** | 设备 runner 已更新 `6cccfb7a…`/179896B（与仓库副本一致，旧 `ae37d85a` 被覆盖，§172 lead 持锁确认）；W4a 持锁重测 RUNNER_SHA_VERIFIED=1；代码级 G1（旧脚本仅记录）部分残留，Q53-P2① R121 待集成 |
| G-P2-1 性能无受控 A/B | **仍开放** | 无 K=8 静态展开 vs dispatch=8×box1 vs conv 路径对比；验收 3 PARTIAL |
| G-P2-2 文档/SDK 入册 | **已闭合** | R118/R119/R120 同步 `sdk/xmnpu/notes/`（m8n/w4a/w2/w3/ledger/gaps 等）、toolchain-status §172-174、roadmap/final-report/README；注：Q55（4be3a1f）/W4b（117de46）仍在分支未入 main/SDK |

## §2 仍开放核心差距（按优先级）

1. **G-P0-1/3/4 生成式后端发 B box8 + 8 节点共享 B（P0）**：`xmnpu_tileir.py:28`（B 窗 0x2000 硬编码）、`:574-592`（拒 row_tiles>1）、`xmnpu_tilegen.py:72`（box_rows=1）、`xmnpu_graph_compiler.py:233`（无 gemm 节点）。最小改动：tileir B 窗口参数化 + 受控几何（dispatch=1）下允许 box8；新增 gemm IR 节点 + lowerer 发 M8N 布局。测试：tileir/guard 单测 + plan SHA 门。风险：row_tiles>1 泛化未证（L3），仅 M8N 几何（M=8/K=8/N=512、dispatch=1）安全；不改冻结合同（新节点/新分支，旧 conv 路径不动）。
2. **G-P1-1 oracle/interpret 覆盖 AB2b f32（P1）**：`xmnpu_graph_compiler.py:1242`。最小改动：interpret 覆盖新 gemm 节点（两步 f32 舍入 oracle，无 FMA）。测试：bit-exact 对比。风险：需声明精度契约（f32 bit-exact vs f16 Path C）。
3. **G-P1-2 guard p3[1]/f00/f10 校验（P1）**：`xmnpu_guard.py:10276-10283`。最小改动：p3[1]∈{1,8} 白名单（设备证据）+ f00/f10 与注册值等值校验（不解码）。测试：guard 单测 + fail-closed 探针。风险：f00/f10 语义未解码，只能等值不能语义校验。
4. **G-P1-3 AB2b 测试入 QA（P1）**：`run_local_tests.py:22-49`。最小改动：TESTS 增 m8n/w2/w3/w4a 四项。风险低（脚本已独立全过）。
5. **G-P2-1 性能受控 A/B（P2）**：无对比脚本。最小改动：受控频率/多 run/同精度 A/B。风险：需设备窗，lead 批准。

## §3 M8N 生产化最小第一增量建议

**推荐 Route A（第一增量，最小）**：复用已 dev-verify 的 f16 conv GEMM 路线（MatMul/Gemm rank-2→`_lower_gemm`→`convgen.lower_gemm`→1×1 conv f16，单窗 PASS max_abs 0.00088）。改哪些文件：**无需改核心代码**（路径已存在）；增量＝确认 ONNX MatMul/Gemm importer 覆盖（`xmnpu_onnx_importer.py:3293/3337`，测试 `test_xmnpu_onnx_matmul_rank2_m/gemm_rank2_m` 已在）+ 离线测试 + 可选单窗（复用 `xmnpu_dev_verify_gemm_conv.py` 框架）。验收：f16 atol/rtol Path C 不变。**不改冻结合同、无需设备步骤（离线先行）**。估时/难度：低（0.5–1 天）。理由：已设备验证、不依赖 AB2b、不触未解码语义。

**Route B（M8N f32 模板/IR 路径）暂不投入**，理由：(1) 需新 IR 节点+lowerer+192 词内核生成器+guard 合同+oracle+测试，工程量大；(2) M8N 为固定几何探针（M=8/K=8/N=512），**不能作通用 GEMM**，通用 GEMM 需生成式内核（Gate M2），被 f00/f10/C box>1/dispatch 语义阻塞；(3) B box8/窗口 0x8000/dispatch 行偏移泛化未证（L3）；(4) W4b-full 不建议（H1 下 d≥1 消费 B 行越界，OOB）。若后续投入，分阶段：Phase1＝tileir B 窗参数化+box8（仅 M8N 几何、dispatch=1）；Phase2＝IR 节点+lowerer+oracle。但 Phase1 收益有限（仅固定几何），**建议等权威证据（f00/f10 解码或 C box>1 样本）再启动**。不为探针造生产路径。

## §4 阻塞与证据需求

- **f00/f10 语义**：未解码（`xmnpu_isa.py:236-237` 仅 CFG 分类；`xmnpu_asm.py` 无解码器）。Q55 H0 已否证（低字段≠box 行数，行数由 plan P3[1] 承载）。**必须等**权威样本或解码；**禁止**盲扫/猜低字段值。
- **C box>1/C_SETUP**：零样本（992 全 P3[1]=1、C 恒 box1 f10=0x1006）；2-desc C_SETUP 不可搬（21/21 前置词全不同）。**必须等**权威 3-desc C box>1 样本或 f10 解码。
- **B 窗口 0x8000**：立即数语义推断（M8N 验证操作但未解码字段；Q55 H3 中置信＝低 32-bit 为窗口基址）。**必须等**权威样本或受控窗口差分。
- **dispatch 行偏移泛化**：W3（dispatch=2,H1）+W4a（dispatch=8,d=0..7）证单位步长，但泛化到其它几何/dispatch 未证（L3）。**W4b-full 禁止**（OOB）；**W4b-lite 可选**（dispatch=2+K=2，界内），需新 ELF/合同+lead 单独批准，不阻塞生产，建议缓行。
- **现在可安全做（离线）**：Route A 离线测试确认；guard p3[1] 等值校验（基于注册值）；QA 清单增补；Q55/W4b 笔记入册 main/SDK；R121（Q53-P2）集成。
- **必须等权威证据/lead 批准**：f00/f10 解码或权威样本；C box>1 样本；B 窗口 0x8000 差分；dispatch 泛化探针；任何设备单窗；runner SHA 窗前持锁重测。
- **禁止猜测**：B/C box8 的 f00/f10 低字段值；搬 stock 2-desc setup 到 3-desc；设备盲扫字段；把 dispatch 行偏移写成已完全证明；把 W4a PASS 当生产/Gate M2；假设 C box8 f10=0x1006/0x100c。

---
_最后更新：2026-12-29（Q56 只读离线基线刷新；基线 c45838b）。仅新增本笔记，未触设备、未改代码、未 push。_