# xmnpu P2-AB2b-M8N 主机侧 opt-in 生产化实现笔记

## 范围与决策
- 新增 opt-in legacy IR op `gemm_f32_m8k8_ab2b`（固定 M=8,K=8,N=512, f32, row-major, 共享 B, 无 bias/activation）。
- interpret 参考：C=Σ A·B，prod=rn_f32(A·B)，acc=rn_f32(acc+prod)，acc0=+0.0f，k 升序，无 FMA/重排/f64；与 `simulate_probe_ab2b` 逐位一致。
- lowering 复用冻结 M8N 配方：`gen_probe_ab2b_plan()` 产出冻结 plan；`compile_model` 在 `out_dir` 下物化冻结 probe ELF `probe_ProbeAb2bM8K8N512F32_fa430f5545.elf`（`build_probe_ab2b_elf()`，Q124/Q128）。plan/ELF 字节与冻结 SHA 一致。
- API/CLI：`compile_model(..., gemm_backend='conv'|'ab2b-m8n')` 默认 conv；CLI `--gemm-backend {conv,ab2b-m8n}` 默认 conv。
- opt-in 语义：仅 `gemm_backend='ab2b-m8n'` 时，单个精确 f32 MatMul/Gemm（A[8,8]×B[8,512]，无转置/无 batch/无 bias）转换为 `gemm_f32_m8k8_ab2b`；默认 conv 不转换、不改变既有行为。未转换的 f32 MatMul/Gemm 仍 fail-closed。
- 不添加 ONNX importer 自动把任意 MatMul/Gemm 转 M8N；仅精确几何 opt-in。不推广任意 GEMM。
- IR 注册（Q128）：`gemm_f32_m8k8_ab2b` 已注册为内部 IR op（不经 ONNX importer；generic lowerer 不 lower），避免 emit_ir/verify 往返未注册。
- 运行时输入/参考（Q128 中3 主机侧已闭合，`a96daae`）：`pack_m8n_ab`/`unpack`/`validate` 将 A[8,8]+B[8,512] 打成 32768B `ab`（A 每行前 8 列 + 零填充到 16384B，再接 B）；`compile_model` 支持 `m8n_input`/`m8n_inputs`/`m8n_a`/`m8n_b`/`sample_inputs`/`m8n_allow_synthetic`，并返回 `CompileResult.m8n_ab`/`m8n_input`；真实输入下 `run_reference` 用 `hex:` IR init 真算，与 probe `simulate_probe_ab2b` 逐位一致（冻结 input `b762a11c…` 可复现）；无真实输入且 `run_reference` 默认 fail-closed `E_M8N_INPUT_REQUIRED`，仅显式 `allow_synthetic` 才合成并标注。**仍未闭环**：CLI 未传真实 A/B（API-only）、`compile_model` 不写 `input.bin`（设备仍须另供 32768B `ab`）、`m8n_inputs`/`m8n_allow_synthetic` 测试覆盖不足、非有限值未检查；不宣称 M8N 生产运行闭环（Q132）。
- 未新增 guard waivers；strict waived=18 与 `--no-waiver` FAIL 18 保持。

## 冻结 SHA
- ELF: fa430f55455a38d7edcec9c1e3f64982593b36ff13f710eeb6b13f945ea5ceda
- plan: 4293a6750d4421b7ee368d6cf87bf7e2bea829434bb46cbac8461d93f8c41ff5
- expected: 6a421aa867a253e59a2b82d7ad8e97a5f8501a5304f6d1ab547049703e382b19
- ELF 文件名 token: probe_ProbeAb2bM8K8N512F32_fa430f5545.elf
- 8 节点×6 args、block=512/dispatch=1/shared=0x20000、A/C box1/B box8、buf ab 32768/c 16384。

## 耦合说明
- 直接 import 纯函数 `build_probe_ab2b_elf()` / `gen_probe_ab2b_plan()`（内存纯函数，无 subprocess/env/文件写），与探针模块耦合；未重构探针，未改 guard 合同。

## 测试证据
- `tools/test_xmnpu_m8n_production.py`：49 项 PASS（28 旧 + 21 新；含真实输入 `run_reference`、无输入 fail-closed、`allow_synthetic`、冻结 SHA、API/CLI 默认不变；Q132 复核见 `notes/xmnpu-p2-ab2b-m8n-input-review.md`）。
- `tools/test_xmnpu_p2_tma_probe_m8n.py`：16 项不退化；QA：`artifacts/xmnpu/qa/run_local_tests.py` 30/30 PASS。

## 限制
- 仅固定几何 M=8,K=8,N=512 f32，不推广任意 GEMM；不声称 AB2b 全链完成；C box2 未证；f10 未解码；v1.0 仍暂停。
- 已 waived=18 为 opt-in 生产继承（严格合同+显式 waiver 文档；最终用户确认）。
- 后续：CLI 真实 A/B 参数、设备侧 `input.bin`/32768B `ab` 交付、非有限值策略、`m8n_inputs`/`m8n_allow_synthetic` 测试、Q132 建议（`notes/xmnpu-p2-ab2b-m8n-input-review.md`）；本实现不触设备。

## ONNX opt-in 入口与诊断（Q125/Q126 收尾）
- 入口：`compile_model(..., gemm_backend='ab2b-m8n')` 在 `import_onnx` 与可选 `optimize` 之后、lowering 之前执行 `_apply_ab2b_m8n_conversion(graph, backend)`。CLI `--gemm-backend {conv,ab2b-m8n}` 默认 conv。
- 转换条件：单节点 f32 MatMul/Gemm，A[8,8]×B[8,512]→C[8,512]，rank2，无 batch/广播；Gemm transA=transB=0、alpha=1、C 缺省或 beta=0；A 为运行时 graph input、B 为常量 initializer；节点输出为 graph output。转换为 `gemm_f32_m8k8_ab2b`。
- 诊断：backend 不匹配/无精确匹配 `E_GEMM_M8N_BACKEND_REQUIRED`；几何/属性不符 `E_GEMM_M8N_GEOMETRY`；dtype 不符 `E_DTYPE`。默认 conv 不转换、不改变既有 f32 MatMul/Gemm fail-closed 行为；无静默回退。
- 转换位置说明：放在 optimize 之后，因为单节点精确图下 optimizer 仅做常量折叠/清理；A 为运行时输入阻止 MatMul 被折叠，转换前置条件稳定。`--no-fold` 或双常量情形下 A 非运行时输入，转换失败，不产生 M8N plan。
- 产物：`compile_model` 写 `plan.xkg` + 冻结 probe ELF token（同目录）；真实输入打包在 API 返回/`CompileResult.m8n_ab`，不写 `input.bin`；设备仍须另供 32768B `ab`；合成仅显式 `allow_synthetic`（Q132）。
- CLI help 已更新为 ONNX opt-in 语义。
- 测试：`tools/test_xmnpu_m8n_production.py` 49 项 PASS；`tools/test_xmnpu_p2_tma_probe_m8n.py` 16 项；QA 30/30；Q132 复核 `b4484c4`（主机侧可合入，无硬阻塞；限制如上）。
