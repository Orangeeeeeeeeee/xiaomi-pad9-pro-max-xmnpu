# P2-AB2b-M8N 生产化最小设计（Q123，主机只读/离线）

> 2026-12-29；本地 Qwen 子代理；不触设备/adb/NPU、不改代码/工具/guard/plan/阈值/现有文档/SDK、不 push；仅新增本笔记。工作树 `.worktrees/qwen_m8n_prod_plan` 分支 `qwen/p2-ab2b-m8n-prod-plan` 基线 `6e74933`（Q122）。行号以本工作树为准；已核实 `tools/{xmnpu_graph_compiler,xmnpu_compile,xmnpu_lowering,xmnpu_guard,xmnpu_p2_tma_probe_m8n}.py` 在 6e74933 与 main `31b4e35`（R143）无差异，行号对 main 同效。事实=代码/设备直证；推断=外推；待证=需新证据。

## 1. 形式：新 IR op（推荐），非 MatMul/Gemm lowering 特例
- 【事实】graph_compiler OPS（tools/xmnpu_graph_compiler.py:233）无 gemm/matmul/m8n/ab2b（grep 零命中）；MatMul/Gemm 仅在 ONNX importer（tools/xmnpu_onnx_importer.py:3293 `_op_MatMul`、:3337 `_op_Gemm`）+ P1 lowering（tools/xmnpu_lowering.py:7366 `_lower_gemm`，f16-only、f32 fail-closed E_DTYPE :7368-777）。
- 【推断/推荐】新增 opt-in IR op `gemm_f32_m8k8_ab2b`（attrs：M=8,K=8,N=512、dtype f32、row-major、共享 B、无 bias/激活；输入 A[8,8]/B[8,512]→输出 C[8,512]）。理由：①不触碰默认 GEMM/Route A（conv 路径不动）；②满足 AGENTS「算子先入 IR 带 interpret/校验」；③几何严格约束→清晰诊断而非静默降级；④对应 Q105 §3①（notes/xmnpu-p2-ab2b-m8n-production-gap.md:26）。
- 【推断】不选 lowering 特例：`_lower_gemm` f32 现 fail-closed（E_DTYPE），塞入 f32 M8N 分支会纠缠默认路径、有 Route A 回归风险、混淆精度契约。未来可在 importer 加「精确几何 f32 MatMul→本 op」规则（非最小步骤）。

## 2. 语义/参考
- 【事实】C[m,n]=Σ_{k=0..7} A[m,k]·B[k,n] f32；两步舍入 prod=rn_f32(A·B)、acc=rn_f32(acc+prod)、acc0=+0.0f、k 升序、无 FMA/无重排/无 f64 累加（tools/xmnpu_p2_tma_probe_m8n.py:570-585 `simulate_probe_ab2b`、:769-772 oracle）。bit-exact 期望：设备 out 16384B 须逐位等于 expected sha `6a421aa8…`（全值 notes/xmnpu-p2-ab2b-m8n.md:71,129-130）；host interpret/NumPy 参考复用 :570 两步 rn。
- 【事实】pack/layout 与探针一致：A 8 行（行距 512 f32/2048B，A[d,k] 在行内字节 4k，k<8；逻辑 A[8,8]，lowering 填充行距、列 8..511 为 don't-care 填零）、B 8 行共享（8×512 f32=16384B @ab+16384）、C 8 行×512（16384B）（m8n.py:148-156,528-552）。Route A=f16 conv GEMM（atol/rtol，设备 max_abs 0.00088）；M8N=f32 bit-exact；精度契约须分别声明、不混用（notes/xmnpu-p2-m8n-production-plan.md §2.6）。

## 3. Lowering/plan：复用冻结探针配方，SHA 不变
- 【推断/推荐】lowering 把 M8N op 路由到冻结配方：复用 tools/xmnpu_p2_tma_probe_m8n.py `build_probe_ab2b_elf()`（:480，ELF sha `fa430f55…` :76-77）+ `gen_probe_ab2b_plan()`（:596-605，plan sha `4293a675…` :78-79），发出字节一致 plan/ELF。
- 【事实】plan 结构：8 节点 n0..n7，每节点 6 args（3 TMA slot0/2/4 + 3 u32:0 slot6/7/8），launch `block=512 dispatch=1 traversal=0 shared=0x20000`；A/C box1、B box8；窗 A[0,0x800)/B[0x8000,0xC000)/C[0x4000,0x4800)；buf ab 32768/c 16384，subbuf a<d>=ab+d*2048、b=ab+16384、c<d>=c+d*2048（m8n.py:96-156）。需在 plan 展开 8 节点（已证几何，非 dispatch>1）。内核复用 192 词 K=8 ELF（与 B8 逐词相同），无新内核；runner 无需改（tools/npu/src/xmnpu_kgraph_run.cpp:851 `build_tma_desc` 通用、:1544-1555 subbuf 原生）。
- 【推断】SHA 兼容要求：生产 plan 须与探针 plan 字节一致（sha 4293a675…），既有 guard 合同 `tma_probe_ab2b_m8k8_f32_plan`（tools/xmnpu_guard.py:8293；节点检查 :14372 `_tma_ab2b_m8n_plan_node_check` 硬校验 n0..n7/6 args/TMA fmt=3/gid/P3）原样验证、设备证据逐位迁移；验证=guard `plan --summary --elf-root` strict PASS errors=0 waived=18 + 探针 `--check`。替代（生产注释→新 plan SHA）需 guard 扩展+设备复确认，工作量更大无收益，不取。

## 4. 接口：opt-in 开关，默认不变
- 【推断/推荐】CLI `xmnpu_compile --gemm-backend {conv,ab2b-m8n}` 默认 `conv`（Route A）（Q105 §3④）；Python API `compile_model(..., gemm_backend="conv")`（tools/xmnpu_compile.py:405）；或 op 自动匹配（图含本 op 且几何精确→路由 M8N）。诊断：几何不符→`E_GEMM_M8N_GEOMETRY`、不支持属性→`E_UNSUPPORTED_ATTR`，fail-closed（沿用 XmnpuError 模式 tools/xmnpu_compile.py:469、`_err` tools/xmnpu_lowering.py:229）；禁止静默回退。默认行为（Route A f16 conv、f32 MatMul fail-closed E_DTYPE）不变。

## 5. 测试/验收
- 【事实】现有 tools/test_xmnpu_p2_tma_probe_m8n.py 16 项（几何/plan 精确+负例/输入确定性/全行 CPU 参考/ELF 词/词变异/注册态/strict waived18/plan 变异 fail-closed/ELF 替换/确定性 emit/工件篡改/CLI/result 元数据/runner check+dry-run）；QA 30/30（主仓 artifacts/xmnpu/qa/run_local_tests.py，gitignored，含 p2_tma_probe_m8n/w2/w3/w4a；notes/xmnpu-m8n-guard-qa-hardening.md M1 QA 26→30）。
- 【推断】新增（主机）：IR/lowering/interpret bit-exact 测试（vs :570 oracle）+ 负例（几何 mismatch、node swap/dup/missing、tma rows、u32 count、buffer size、SHA tamper、dispatch=8 拒绝、--no-waiver FAIL 18）；QA 30/30 不退化（新增项另计；QA runner gitignored 可复现性需 lead 裁决，Q105 §3⑤）。
- 【推断】设备：M8N 固定几何已设备验证（单窗 PASS 16384/16384 bit-exact，ts 20261229_004200，notes/xmnpu-p2-ab2b-m8n.md:4,127-130；guard tools/xmnpu_guard.py:861-868）。若生产 plan/ELF 与已证工件字节一致（SHA 钉扎 fa430f55…/4293a675…），设备证据逐位迁移，固定几何无需新设备窗；P0-B2' 无关（M8N 绕过 C box2，Q122 notes/xmnpu-p2-ab2b-alt-paths.md:4,32）。可选：一次生产 CLI 端到端单窗冒烟（compile→plan→run，lead 批+ds，持锁/timeout30/boot_id/cleanup/FROZEN；tools/xmnpu_p2_tma_probe_m8n_run.py `--run --confirm-window` 模式）确认生产管线，非必需。
- 【事实/推断】风险：ELF 钉扎无新描述符（build_tma/VA 稳定）；固定 buffer（ab 32768/c 16384）无需动态 memplan/liveness；guard/contract 仍需要（exact SHA、non-waivable PLAN_AB2B_M8N_* tools/xmnpu_guard.py:1817-1826）；waived=18（2×d4c/06+16×d60）入生产 guard 需 lead 接受；不改 Gate M2/v1.0 验收口径（Route A 仍默认）。

## 6. 最小实施拆分（文件/函数级，不写代码）
- 步1（主机/离线）：IR op 注册+interpret+几何校验/诊断。文件 tools/xmnpu_graph_compiler.py（OPS :233、interpret :1242）。无设备。
- 步2（主机/离线）：lowering M8N 分支→冻结配方发 plan/ELF。文件 tools/xmnpu_lowering.py（:7366 旁路/新分支）、tools/xmnpu_compile.py（compile_model :405 路由）；复用 tools/xmnpu_p2_tma_probe_m8n.py 配方。
- 步3（主机/离线）：CLI `--gemm-backend`+诊断+测试（bit-exact+负例）+QA 入册。文件 tools/xmnpu_compile.py（:1002 main、:42-44 VALID_*）、tools/test_*.py、artifacts/xmnpu/qa/run_local_tests.py（gitignored，lead 裁决）。
- 步4（可选/设备/lead 批）：生产 CLI 端到端单窗冒烟。owner ds+lead 批；SHA 一致则可免。
- 步5（文档/SDK）：同步 notes/toolchain-status/roadmap/sdk/xmnpu；计数 tools/xmnpu_doc_counts.py。owner qwen/lead。
- 依赖/阻塞：无硬阻塞——M1（guard 合同+QA 30）已闭合（notes/xmnpu-toolchain-status.md:3498），M2（IR/lowering/CLI）未开始。步1/2/3/5 主机可做；步4 需 lead/用户批准+设备。

## 7. 不能证/边界
- 【事实】M8N 仅固定 shape（M=8,K=8,N=512 f32、8 节点共享 B、A/C box1、dispatch=1），不推广到任意 GEMM；K>8/split-K、N≠512、批/多 tile、dispatch>1 无证据。
- 【事实】不声称 AB2b 完整：C box2 仍未证（Q122）、f00/f10 未解码、B 窗 0x8000 立即数语义为假设、dispatch 泛化未证；生成式后端仍硬限 box_rows=1（tools/xmnpu_tilegen.py:72）、B 窗 0x2000 硬编码（tools/xmnpu_tileir.py:28）、row_tiles>1 拒绝（tools/xmnpu_tileir.py:581-582）。
- 【事实】v1.0 仍需 D1–D9 决策（notes/xmnpu-toolchain-status.md:3446）；Gate M2 未达成、验收 3/4 PARTIAL；M8N opt-in 不替代 Route A、不宣称验收变化。

## 需 lead/用户决定项
1. 接受 M8N 固定几何作 opt-in 生产路径（而非仅探针）？
2. 生产 plan 用字节一致冻结配方（SHA 不变、免设备复确认）还是生产注释新 SHA（需 guard 扩展+设备窗）？【推荐前者】
3. waived=18 入生产 guard 是否接受？
4. 是否排一次生产 CLI 端到端设备冒烟（可选，SHA 一致可免）？
5. QA runner gitignored 可复现性如何处理（lead 裁决，Q105 §3⑤）？