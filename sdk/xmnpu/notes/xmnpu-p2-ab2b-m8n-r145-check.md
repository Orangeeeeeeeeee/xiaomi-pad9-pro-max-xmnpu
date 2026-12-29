# R145 M8N 生产化验收/复核清单（Q126，主机只读，仅新增本笔记）

> 基线 main `f61f763`(R144)+Q123/Q124/Q125；只列可核对项/证据/SHA/命令，分析见三篇笔记不重复。关键工具文件 worktree≡main 已核，行号对 main 同效。

## 1 冻结证据核对（已直证；R145 须复assert并钉扎）
- 工件 `artifacts/xmnpu/p2gemm_static/ab2b_m8n/`（SHA256SUMS 实测全符）：ELF `fa430f55…`3160B / plan `4293a675…`3607B / input `b762a11c…` / expected `6a421aa8…`16384B / meta `3a8f870f…` / SUMS `8ac1242b…`。
- 设备证据 `artifacts/xmnpu/qa/ab2b_m8n_evidence_20261229_004200/`（8 文件）：result.json `ok/match=True`、`out.bin` sha=`6a421aa8…`=expected、`undefined_rows=[]`、16384/16384 bit-exact、ts `20261229_004200`、boot_id `26dedf3e-…` 前后未变、attempts=1/retry=false。
- runner 二进制 `tools/npu/out/xmnpu_kgraph_run` sha256=`6cccfb7a…`（实测一致；同记录 notes/xmnpu-int8-device-probe-audit.md:44）。
- R145 生产断言：plan/ELF 字节=冻结 SHA；ELF token 钉扎 `probe_ProbeAb2bM8K8N512F32_fa430f5545.elf`（plan 字节依赖 elf_name，probe:604，名变→plan sha 变→guard 失败）；guard strict PASS `waived=18`、`--no-waiver` FAIL 18（2×d4c/06+16×d60）；证据迁移=同 input/expected/runner sha→逐位迁移、固定几何免新窗（Q124 §4）。

## 2 实现验收点（Q123/Q124/Q125 裁定）
- 默认 conv 不变：f32 MatMul/Gemm 仍 E_DTYPE（lowering `_lower_gemm`:7366，f32 fail-closed :7369-7378）；仅 `gemm_backend='ab2b-m8n'` 触发单节点 MatMul/Gemm→新 IR op `gemm_f32_m8k8_ab2b`。
- A 运行时/B initializer；双常量→importer 先 fold（:5130）无节点可转=负例；Gemm 负例 transA/transB≠0、alpha≠1、bias(C且beta≠0)、batch(rank-3)、f16/f64、几何≠[8,8]×[8,512]、动态维(E_DYNAMIC_SHAPE)。
- 诊断码 E_GEMM_M8N_GEOMETRY / E_DTYPE / E_GEMM_M8N_BACKEND_REQUIRED；禁静默回退 conv。
- IR 用原始 ONNX 逻辑形状 A[8,8]/B[8,512]/C[8,512]；lowering pack A[8,8]→[8,512] 行距 512（列 8..511 填零）；新 op 须注册 IR_OPS（ir:652/1148）否则 verify 失败。
- 配方纯函数直接 import：`build_probe_ab2b_elf`(probe:480)/`gen_probe_ab2b_plan`(probe:596) 无文件写/env；interpret 复用 `simulate_probe_ab2b`(probe:570) 两步 rn f32、无 FMA/f64，bit-exact vs expected `6a421aa8`。
- CLI `--gemm-backend {conv,ab2b-m8n}`+API `compile_model(gemm_backend=…)`（compile:405/main:1002 现无此参=缺口①Q124§1）；端到端测试断言 plan sha `4293a675`/ELF `fa430f55`/expected `6a421aa8`。

## 3 文件/测试/命令（复核者）
- 预期改动：tools/xmnpu_ir.py(IR_OPS)、xmnpu_graph_compiler.py(OPS:233/interpret:1242)、xmnpu_compile.py(:405/:1002)、xmnpu_lowering.py(:7366 旁路)、新 M8N production 测试、notes(Q123/Q124/Q125+实现)、sdk/xmnpu 镜像、ledger。
- 必跑：`test_xmnpu_p2_tma_probe_m8n.py` 16 项；新 M8N production 测试；QA `run_local_tests.py` 30/30；guard strict(waived=18)/`--no-waiver`(FAIL 18)；`git diff --check`；P0-B2 44/44 可选。
- protected 未动：frozen `artifacts/…/ab2b_m8n/*`、guard waiver 规则/阈值、AGENTS.md、既有已证测试；`git diff --name-only main` 仅含预期文件。
- SDK 镜像字节一致：cmp `sdk/xmnpu/{tools,notes}/…` 与主仓（注：sdk guard.py 镜像止于 R132 `480846c`，较 main 缺 P0A/P0B2=预存滞后，R145 裁决是否重镜像）。
- lead 抽查：默认回归(conv E_DTYPE)、ONNX 入口可达性、plan SHA/guard PASS、设备证据迁移。

## 4 文档/台账同步 + 矛盾/风险
- R145 应含：Q123/Q124/Q125 三笔记+实现笔记；ledger `xmnpu-ab2b-probe-ledger.md`（§1.5 已录 M8N 单窗 PASS，补生产条目）；toolchain-status/roadmap/sdk CHANGELOG。
- guard 文案待修（非阻塞Q124§5）：`tools/xmnpu_guard.py:4995-4996` 与 `:8284` 注释仍 "device NOT RUN"，与 `:861`/`:868` "device PASS 20261229_004200" 矛盾；证据 guard_summary.txt(frozen `dc49b303…`) 留旧文案不改，以 result.json 为准(m8n.md:143)。
- 集成风险：本分支与 main 分叉（merge-base `af550b1`/Q116）；main 已含 Q118/Q120/Q122(`46ab2e2`/`7af2afa`/`5c78a1e`)+R140/R143/R144；R145 基 main `f61f763` 仅 cherry-pick Q123/Q124/Q125(`2ce3d45`/`16f59cd`/`38e7223`)，勿重复 pick 本分支 Q118/Q120/Q122 副本(`33e8322`/`18293d6`/`6e74933`)。
- 用户待决：①固定几何 opt-in 生产路径？②字节一致冻结配方(SHA 不变免设备)vs 新 SHA？③waived=18 入生产+显式 waiver 文档？④可选端到端设备冒烟(SHA 一致可免)？⑤QA runner gitignored 可复现性？⑥CLI/importer 缺口闭合方式？⑦分层直接 import vs 抽离配方？⑧token 钉扎写入实现约束。

结论：无硬阻塞；R145 按 §1-§3 验收，§4 文案/台账同步与用户待决项并行。