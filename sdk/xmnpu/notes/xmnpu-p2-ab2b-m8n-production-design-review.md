# P2-AB2b-M8N 生产化设计复核（Q124，主机只读/离线）

> 2026-12-29；本地 Qwen 子代理；不触设备/adb/NPU、不改代码/工具/guard/plan/阈值/现有文档/SDK、不 push；仅新增本笔记。工作树 `.worktrees/qwen_m8n_prod_review` 分支 `qwen/p2-ab2b-m8n-prod-review` 基线 `2ce3d45`（Q123）。复核对象 `notes/xmnpu-p2-ab2b-m8n-production-design.md`（Q123，45 行）。行号以本工作树为准；主仓 artifacts 只读核对。事实=代码/工件直证；推断=外推；待证=需新证据。

## 结论
**可实施，需修正 3 点**：①CLI/importer 缺口——新 op 无法从 ONNX 到达，`--gemm-backend` 现为死代码；②Q123"op 自动匹配"与 opt-in/默认不变冲突；③生产 plan/ELF 输出须钉扎冻结 token 命名，否则 SHA 不一致、guard 合同失败。lowering 复用/精度/证据迁移/边界成立。

## 1 接口可用性/歧义（重点）
- 【事实】CLI 仅收 ONNX：`xmnpu_compile.py:1002` main 位置参 `model`(.onnx)、`compile_model:405` 仅 `model_path`；`ir_path` 只输出（:312/:557），无 graph-JSON/IR 输入。importer 发 ONNX op 名（MatMul/Gemm，`xmnpu_lowering.py:210-211` 分发键），无规则发 `gemm_f32_m8k8_ab2b`（Q123 延后）；`add_node`（`xmnpu_ir.py:956`）不校验 op 名；lowering 按字面 op 名分发、未知→E_LOWERING fail-closed（:8341 旁）。
- 【缺口】生产 CLI（ONNX 入口）到不了新 op→`--gemm-backend` 无 importer/IR 输入时死代码，"生产路径不可从 ONNX 到达"成立。【冲突】Q123 §4"op 自动匹配"与 opt-in flag 冗余/矛盾；从 MatMul 自动路由会静默改默认 Route A，违反"默认不变"。
- 【最小建议】显式 op+flag 门控：图含 op 且 backend!=ab2b-m8n→`E_GEMM_M8N_BACKEND_REQUIRED`；backend=ab2b-m8n 无 op→诊断、禁静默回退。闭合缺口二选一（本步或延后须明示）：(a) 最小 importer 规则（精确几何 f32 MatMul/Gemm→本 op，仅 ab2b-m8n 生效）；(b) IR/graph-JSON 输入路径。不取自动路由。importer 若延后，flag 须标"保留/暂无 ONNX 入口"，端到端 CLI 测试不可做。

## 2 lowering 复用可行性
- 【事实】`build_probe_ab2b_elf()->tuple[bytes,list[int]]`（`xmnpu_p2_tma_probe_m8n.py:480`）纯内存（A.Asm/E.MidaElf/AB2 常量，自校验 text/元数据，不符抛 ProbeAB2bError），无文件写/env/subprocess（写盘仅 :975/main）；依赖 xmnpu_asm/xmnpu_elf/xmnpu_p2_gemm_ab2/numpy。`gen_probe_ab2b_plan(elf_name)->str`（:596）纯字符串（常量 :123/:145/:148/:158）。可直接在 lowering 调用，无探针路径/临时文件/环境依赖。
- 【关键】plan 字节依赖 elf_name（:604）；冻结 plan sha 4293a675 用 `elf_name_for_sha(fa430f55…)`="probe_ProbeAb2bM8K8N512F32_fa430f5545.elf"（:592）。生产须以该 token 发 plan 且 ELF 同名（guard token :8291、节点检查 :14372），否则 plan sha 变→合同失败。主仓工件只读核对：ELF fa430f55/plan 4293a675/input b762a11c/expected 6a421aa8/meta 3a8f870f/SUMS 8ac1242b 全与钉扎一致。8 节点（:117）、6 args/节点（:140-146）、plan sha 钉扎（:78-79）、`check_probe_ab2b_plan:608` 重生成比对。
- 【事实】guard 合同按精确 ELF SHA（REVIEWED_P1 :742，M8N ~:866）+plan SHA（:8295）+非豁免 PLAN_AB2B_M8N_*（:1819-1826）；生产 plan 须字节一致才过；marker/注释保留（:157）；`validate_plan(path,strict,waiver,elf_root)`（:13）→生产 CLI 须传 --elf-root。【推断/分层】lowering 直接 import 探针工具（含 numpy/subprocess/argparse，main 守卫 :1160）可工作但耦合；建议抽离共享配方模块或显式接受耦合。compile_model 返回 CompileResult（:569）：M8N 分支须直接写冻结 plan/ELF 字节并按 token 命名，Q123 未明确此适配——实现须钉扎。

## 3 interpret/精度
- 【事实】`simulate_probe_ab2b:570` 两步 rn f32（prod=rn_f32(A·B)、acc=rn_f32(acc+prod)、acc0=+0.0f、k 升序、无 FMA/重排/f64），与 Q123 一致。interpret（:1242）按 op 名分发，未知→`SystemExit("unsupported op")`（:1644）fail-closed 但非 XmnpuError/Diagnostic（一致性小缺口）。新 op interpret 分支复用 :570；几何校验（M=8,K=8,N=512,f32,row-major）置 interpret+lowering，不符→E_GEMM_M8N_GEOMETRY。
- 【推断】bit-exact 依赖 NumPy f32 显式逐 op 舍入（np.multiply/np.add dtype=f32，无 FMA），IEEE rn 合规平台确定性、主机 FPU 风险低；测试应比对冻结 expected sha 6a421aa8（非仅自由重算 oracle）以钉扎；设备已证 out sha=expected（m8n.md:129）。精度契约区分清晰：Route A=f16 conv（atol/rtol，max_abs 0.00088）；M8N=f32 bit-exact 两步 rn 固定几何；分别声明不混用（Q123 §2、m8n-production-plan §2.6）。

## 4 设备证据迁移条件
- 【事实】M8N PASS ts 20261229_004200（m8n.md:4,127-130）：ELF fa430f55(3160B)/plan 4293a675(3607B)/input b762a11c/expected 6a421aa8；runner sha 6cccfb7a… lead 锁内核对（:135-136）；boot_id 26dedf3e 未变；out 16384/16384 bit-exact。runner cpp 最后改 feec20c 2026-12-24<PASS 日→源码未变；build_tma_desc :851 通用、subbuf :1544-1555 原生，runner 无需改（m8n.md:52,59）。
- 【结论】字节一致 plan+ELF（SHA 钉扎）+同 input/expected+同 runner sha→执行证据逐位迁移，固定几何免新窗。未覆盖：生产编译管线端到端在设备产出该字节（探针走自有 runner 脚本非生产 CLI）；编译侧确定性须主机证明（lowering 发字节一致 plan/ELF、sha 匹配），属主机测试非设备窗。【最小安全门（可选冒烟）】单窗、.devlock flock、timeout30、health/root/boot_id 前后核对、runner SHA 钉扎 6cccfb7a、失败 FROZEN、cleanup rm -rf 远端、不重试/不切变体；owner ds+lead 批（AGENTS §2、`--run --confirm-window`）；SHA 一致可免。

## 5 风险/测试/范围
- 【事实】边界清晰：仅固定 shape、不声称 AB2b 完整、C box2 未证、v1.0 仍需 D1–D9、Gate M2 未达成；opt-in 不替代 Route A（Q123 §7）。生成式后端仍硬限（tilegen box_rows=1 :72、tileir B 窗 0x2000 :28、row_tiles 拒绝 :581-582），M8N 经冻结配方绕过——一致。waived=18（2×d4c/06+16×d60）由 reviewed exact-SHA 覆盖，入生产须 lead 接受+显式 waiver 文档（注明生产继承同 18、--no-waiver 仍 FAIL 18）。guard.py:8284 注释"Device NOT RUN"与 REVIEWED_P1"device PASS"矛盾（m8n.md:143 flag）——步5 文案修正，非阻塞。QA runner gitignored（`.gitignore:5 artifacts/`）→QA 30/30 不可从干净克隆复现，须 lead 裁决（Q105 §3⑤）。AGENTS/roadmap 阈值不应改（Q123 正确）。
- 【测试补充】Q123 §5 基本充分；建议补：(a) plan/ELF 字节一致 emit vs 冻结 sha（迁移关键）；(b) CLI flag 门控负例 E_GEMM_M8N_BACKEND_REQUIRED；(c) elf_name token 不符→guard fail；(d) interpret 未知 op 诊断一致性。

## 需 lead/用户裁决（含 Q123 遗漏）
1 接受 M8N 固定几何作 opt-in 生产路径？2 字节一致冻结配方（SHA 不变免设备复确认）vs 新 SHA？【推荐前者，本复核支持】3 waived=18 入生产+显式 waiver 文档？4 可选端到端冒烟（SHA 一致可免）？5 QA runner gitignored 处理？【Q123 遗漏】6 CLI/importer 缺口闭合方式（本步 importer 规则 vs IR 输入路径 vs flag 标保留并延后；影响端到端 CLI 测试）；7 分层：直接 import 探针工具 vs 抽离共享配方；8 生产输出 ELF/plan 命名钉扎冻结 token 须写入实现约束。无硬阻塞。