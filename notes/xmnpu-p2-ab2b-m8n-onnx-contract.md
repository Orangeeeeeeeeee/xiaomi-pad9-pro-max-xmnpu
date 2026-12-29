# Q125 — AB2b M8N opt-in ONNX→`gemm_f32_m8k8_ab2b` 转换合同（主机只读审计）

工作树 qwen_m8n_onnx_contract @16f59cd。事实=已核行号；推断=设计建议；待证=需 lead 裁决。当前树无任何 gemm_backend/ab2b-m8n 代码（beam WIP 在 beam_m8n_prod，未读）。

## 1. importer/lowering 现状（事实）
- `_op_MatMul`(importer:3293-3335)：A/B 须 FLOAT 同 dtype(:3302)，rank≥1(:3304)，内维相等(:3308)，batch=_broadcast_shapes(:3313)，out=batch+[a2[-2],b2[-1]](:3317)，fold=np.matmul(:3328)，attrs={}(:3335)。**不插 Transpose/Reshape/Cast**。
- `_op_Gemm`(importer:3337-3394)：A/B/C FLOAT 同 dtype(:3345-3349)，**A/B 须 rank-2**(:3351)，alpha 默 1/beta 默 1(:3354-3355)，transA/transB 默 0(:3356)，C 广播须==out(:3365-3374)，attrs={alpha,beta,transA,transB}(:3375)，fold=α(A·B)+βC(:3378)。**不插 Transpose/Reshape/Cast**（转置在 fold 内 .T）。
- `_process_nodes`(importer:5000-5206)：名=raw or f"{op}_{idx}" 重名加 _k(:5005-5013)；handler 缺→E_UNSUPPORTED_OP(:5066)；**常量折叠** all_const∧fold_constants∧elems≤fold_max→折成 const 节点不发出(:5130-5188,:5190)；未折→add_value(meta={onnx_op,onnx_node})(:5199)+add_node(emit_op)(:5204)。
- 初始化器→Value.const bytes(:4656-4668)；形状/type 推断全在 importer（无 onnx.shape_inference）；动态维 import 期拦截 E_DYNAMIC_SHAPE(`_bind_inputs`:4857-4997,:4970)；opset 13-17(ir:32-33)越界 E_UNSUPPORTED_OPSET(:4635)。A/B 在 importer 层均可常量/运行时；MatMul 可 batch/广播，Gemm 仅 rank-2。
- lowering 分发(:8340-8342)→`_lower_gemm`(:7366)：**precision=f32 首先 E_DTYPE fail-closed**(:7369-7378，在 shape 前)；B 须常量 initializer(:7391-7393)；MatMul 强制 α=β=1/trans=0(:7397)；Gemm trans 严 0/1(:7404)；未知 op→E_LOWERING(:8417-8424)。IR：add_node 不校验 op 名(ir:956)，verify 查 IR_OPS(:652-657,:1148)→**新 op 须注册 IR_OPS**；graph_compiler.interpret(:1242) 未知 op→SystemExit(:1644)，MatMul/Gemm 不在其窄子集。compile_model(compile:405-432)**无 gemm_backend 参**；main(:1002)**无 --gemm-backend**；ir_path 仅输出(:557)→**新 op 不可达**（Q124 缺口①）。

## 2. opt-in 转换合同（推断/建议）
触发（全满足才转，且仅 gemm_backend='ab2b-m8n'）：op=ONNX MatMul 或 Gemm（单节点）；dtype A、B 均 f32（f16/f64 拒）；形状 A[8,8]×B[8,512]→C[8,512]，rank-2，**无 batch/广播**；Gemm 属性 transA=transB=0、alpha=1、**C 缺省或 beta=0**（无 bias/激活）；B 须常量 initializer（权重），A 为运行时输入或常量；**单节点图**且该节点输出=图输出（冻结配方直产 C）。
不满足→专用诊断（禁静默回退/静默转 conv）：几何/属性不符→E_GEMM_M8N_GEOMETRY；dtype 不符→E_DTYPE(注明需 f32)；backend=ab2b-m8n 但无匹配 op→E_GEMM_M8N_BACKEND_REQUIRED。**默认 conv 完全不变**：f32 MatMul/Gemm 仍走既有 E_DTYPE(:7369)。
插入点（建议）：compile_model 预处理——import_onnx 后、（可选 optimize 后）、lower_graph 前，新增 `_apply_ab2b_m8n_conversion(graph,backend)` 把匹配节点改写为 gemm_f32_m8k8_ab2b（保留 B 的 Value.const 与 A[8,8]/B[8,512]/C[8,512] shape）；选项经 compile_model 新参 gemm_backend(默 conv)+CLI --gemm-backend 传入。**不取** importer 规则（importer 不知 backend）或用户 --opt pass（须后端确定性触发）；新 op 注册 IR_OPS 以过 verify。防误转/重名：仅唯一匹配节点才转，改写保留原节点 name，转换置于 optimize 后、lowering 前确保新 op 为终态。

## 3. op 合同与图衔接（推断/建议）
- IR 输入用**原始 ONNX 逻辑形状** A[8,8]/B[8,512]→C[8,512]（M8K8N512），不暴露 packed 布局（保 graph 正确性/interpret）。
- 配方布局（事实，probe:528-585）：输入 32768B = A[8,512 f32 行距 512]@0 ‖ B[8,512]@16384；A 仅列 0..7 有效余 +0.0f；C[8,512]。simulate(:570) 两步 rn f32（prod=rn(A·B)、acc=rn(acc+prod)、acc0=+0.0f、k 升序、无 FMA/重排/f64）。
- lowering M8N 分支：取 A（运行时）+B（const），**pack A[8,8]→[8,512]**（行距 512，列 0..7=A 余 0），B 直置 offset 16384，组 32768B buffer；调 build_probe_ab2b_elf()(:480，确定性同 sha fa430f55)+gen_probe_ab2b_plan(elf_name_for_sha)(:592/:596，plan 字节依赖 elf_name :604)复现冻结 plan sha 4293a675；读 C[8,512]。pack/转置由 lowering 完成，TMA/窗由配方内部处理。
- interpret：复用 simulate_probe_ab2b（pack 后），置新 op interpret 分支。输出/token：plan 字节经 gen_probe_ab2b_plan(冻结 elf_name)钉扎→sha 4293a675；CompileResult.plan_path/ELF 名须确定性（钉扎 token probe_ProbeAb2bM8K8N512F32_fa430f5545.elf），guard AB2B_M8N 合同(:8287-8295)+节点检查(:14372)应 PASS。

## 4. 测试清单（建议，不改阈值/QA runner）
- 正向：MatMul A[8,8]×B[8,512] f32（A 运行时、B initializer）→ab2b-m8n 转新 op，断言 plan sha=4293a675/ELF=fa430f55/expected=6a421aa8；Gemm 同（transA=transB=0,α=1,无 C）。
- 默认不变：backend=conv 时 f32 MatMul/Gemm 仍 E_DTYPE；QA 30/30(run_local_tests.py:22-52)不退化；M8N 16 项(test_xmnpu_p2_tma_probe_m8n.py)全过。
- 负例（ab2b-m8n 下专用诊断，禁静默）：M/K/N 不符（如 A[4,4]）、f16/f64、batch(rank-3)、transA/transB=1、bias(C 且 beta≠0)、alpha≠1、动态 dim（import 期 E_DYNAMIC_SHAPE）、缺 B（非常量）、多节点/混合图、A/B 双常量（被 fold 无节点可转）。
- 端到端：CLI --gemm-backend ab2b-m8n 与 API compile_model(gemm_backend=…) 断言 plan/ELF/expected sha、诊断码/消息、CompileResult 字段；冻结 plan/ELF/expected/token/guard 校验。

## 5. 风险/未决（需 lead 裁决）
- **双常量陷阱**：A、B 均 initializer 时 importer 先 fold(:5130)→无 MatMul 节点可转；测试/生产须 A 为运行时输入。
- MatMul→Gemm 归一化/常量折叠/图优化可能改写或折叠；转换须在 optimize 后、lowering 前，且 pass 不触新 op。importer 形状未知/动态 shapes 已被 import 期 E_DYNAMIC_SHAPE 拦截，新 op 仅静态 [8,8]/[8,512]。opset 13-17 MatMul/Gemm 无门控差异，合同不受 opset 影响。
- 命名/token 稳定性：plan 字节依赖 elf_name(:604)，输出文件名须确定性钉扎，否则 plan sha 变→guard 失败。
- beam 应避坑：①勿在默认 conv 路径塞 f32 分支（纠缠 _lower_gemm E_DTYPE）；②新 op 必注册 IR_OPS 否则 verify E_UNSUPPORTED_OP；③B 必常量；④plan 用 gen_probe_ab2b_plan(冻结 elf_name) 复现 sha，勿自拼 plan；⑤interpret 用 simulate_probe_ab2b 两步 rn f32，勿引 FMA/f64；⑥诊断禁静默回退 conv。
- 待裁决：专用诊断码命名（E_GEMM_M8N_GEOMETRY/E_UNSUPPORTED_ATTR vs 单一码）；A packed 布局归 IR 还是 lowering（建议 lowering）；多节点图是否支持（建议仅单节点）；分层直接 import 探针 vs 抽离共享配方（Q124 裁决项）。无硬阻塞。