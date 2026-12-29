# xmnpu P2-AB2b-M8N 生产实现独立复核（Q128）

对象：branch `qwen/p2-ab2b-m8n-prod-code-review` @7e25457（基线 main f61f763）；diff 仅 `tools/xmnpu_compile.py`、`tools/xmnpu_graph_compiler.py`、`tools/test_xmnpu_m8n_production.py`、`notes/xmnpu-p2-ab2b-m8n-production-impl.md`。合同 Q123–Q126。只读静态复核 + 本地纯测试，未触设备/未改代码。

## 总体结论
**可合入 R145，不阻止。** 核心功能正确：三套测试全过（28/28、16/16、QA 30/30，本次只读执行验证）、guard strict waived=18 / --no-waiver FAIL 18、interpret bit-exact、默认 conv 不变、诊断 fail-closed 无静默回退。但 Q124§2（ELF 物化）与 Q125（IR_OPS 注册）两项**明确合同要求未满足**，R145 集成前应补或文档化偏差；另有死代码/文档/测试缺口。无硬阻塞。

## 中（R145 需先修/补）
- **ELF 未物化**：`compile_model` 仅写 plan.xkg（`xmnpu_compile.py:936-939`），不写冻结 probe ELF；Q124§2 要求 M8N 分支写冻结 plan/ELF 字节 + token 命名。impl 笔记:6 称用 `build_probe_ab2b_elf()`+`gen_probe_ab2b_plan()`，实际生产路径仅调 `gen_probe_ab2b_plan()`（`xmnpu_graph_compiler.py:1241`），`build_probe_ab2b_elf()` 仅测试用 → 文档不符 + 干净 worktree/无冻结工件时 runner/preflight 无法解析 ELF token。建议：物化 ELF（token 命名）或文档化"ELF 取自 `artifacts/xmnpu/p2gemm_static/ab2b_m8n/`"。
- **IR_OPS 未注册**：`gemm_f32_m8k8_ab2b` 未注册（`xmnpu_ir.py:652`，实测 `in IR_OPS: False`），Q125 要求注册否则 verify 失败；`emit_ir` 写出含未注册 op 的 ir_v2.json（`xmnpu_compile.py:669-671`，实测 emitted ops=`['gemm_f32_m8k8_ab2b']`）→ 重载+verify 会 E_UNSUPPORTED_OP，且该 IR 为转换后原图（a/b/y）而非实际编译的合成 IR（ab/c）。建议：注册 IR_OPS 或文档化 M8N IR 不可往返。
- **合成 IR 丢弃真实 A/B + zero-init**：M8N 分支（`xmnpu_compile.py:735-738`）输入 "ab" init="zero"，编译产物为字节一致冻结 plan、与 A/B 实际值无关；运行时须自行供给打包 32768B "ab" buffer（=冻结 input b762a11c）；`run_reference=True` 时 host interpret 用 zero 输入 → 全零 ≠ expected 6a421aa8。建议：文档化运行时输入打包要求 + run_reference 行为。

## 低
- 死代码：`xmnpu_compile.py:630-633` `try/except XmnpuError: raise` 无作用；`xmnpu_graph_compiler.py:1258-1263` deliberation 注释块、`:1269-1270` `if...pass`、`:1265` `_m8n_nodes` 存而未读；report p0 分支 legacy_ops 硬编码不含该 op（`xmnpu_compile.py:903-911`，实测 m8n in legacy_ops: False）。
- `_has_m8n_op` 强制（`xmnpu_compile.py:822-828`）经 compile_model **真不可达**（转换仅 backend=ab2b-m8n 发生；ONNX importer/P0/P1 lowering 均不发该 op）——防御性死代码，保留需注释或删。
- C 语义：Gemm has_c+beta=0 允许但节点保留 3 输入[A,B,C]（`xmnpu_compile.py:126,136`）；合成 IR 丢弃 C 编译无碍、interpret 只读 ins[0] 忽略 C；C 缺省+beta≠0 被接受（较松，importer 对缺省 C 按零处理→语义等价）。建议文档化或显式拒绝 beta≠0 无 C。
- guard 矛盾（预存、非本分支）：`xmnpu_guard.py:8280-8286` "Device NOT RUN" vs `:866-868` "device PASS 20261229_004200"；Q126 已标待修，非阻塞。

## 仅测试缺口
- `test_backend_required_failclosed`（test:202-214）**假阳性**：名不符实，仅调 compile_graph 断言 plan sha，未测 `_has_m8n_op` 强制（注释自认 compile_model path 不可达）。
- 缺 Gemm 无 C 正例（Q125 要求应转换；实测可转但无测试）；transB=1 未测（仅 transA）；动态维 E_DYNAMIC_SHAPE、opset 变化、token 名不符→guard fail、ELF 文件输出断言、SDK 镜像、run_reference M8N 参考输出均未测；`test_default_conv_no_m8n` 弱断言（assertNotIn 空转）。

## 已验证正确
转换条件逐条合 Q125（单节点 MatMul/Gemm、A/B f32、[8,8]/[8,512] rank2、Gemm transA/transB/alpha/beta/C、A 运行时/B 常量/输出=图输出）；诊断码准确（E_GEMM_M8N_BACKEND_REQUIRED/E_GEMM_M8N_GEOMETRY/E_DTYPE）无静默回退；位置 optimize 后/lowering 前；--no-fold/双常量→A 非运行时→失败；默认 conv 不转换（f32 MatMul 仍 lowering_unsupported / strict 报 E_LOWERING）；冻结 plan 字节一致 4293a675 + token 钉扎；interpret 两步 rn f32 bit-exact（expected 6a421aa8）；冻结配方 A pack 行距 512/B 16384/C 16384（探针模块未改）；guard waived=18/no-waiver FAIL 18；CLI/API 默认 conv + help 更新。

## R145 必做/建议
必做：物化 ELF 或文档化工件依赖；注册 IR_OPS 或文档化偏差；文档化运行时输入打包；修正 impl 笔记:6；修 guard 矛盾。建议：补测试缺口、清死代码、同步 SDK 镜像（guard.py 止于 R132 预存滞后）。

## 阻塞
无硬阻塞。ELF/IR_OPS 为合同要求未满足，R145 集成前补即可。