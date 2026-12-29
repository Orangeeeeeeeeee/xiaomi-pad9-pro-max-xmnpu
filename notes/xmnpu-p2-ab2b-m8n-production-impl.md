# xmnpu P2-AB2b-M8N 主机侧 opt-in 生产化实现笔记

## 范围与决策
- 新增 opt-in legacy IR op `gemm_f32_m8k8_ab2b`（固定 M=8,K=8,N=512, f32, row-major, 共享 B, 无 bias/activation）。
- interpret 参考：C=Σ A·B，prod=rn_f32(A·B)，acc=rn_f32(acc+prod)，acc0=+0.0f，k 升序，无 FMA/重排/f64；与 `simulate_probe_ab2b` 逐位一致。
- lowering 复用冻结 M8N 配方：`gen_probe_ab2b_plan()` 产出冻结 plan；`compile_model` 在 `out_dir` 下物化冻结 probe ELF `probe_ProbeAb2bM8K8N512F32_fa430f5545.elf`（`build_probe_ab2b_elf()`，Q124/Q128）。plan/ELF 字节与冻结 SHA 一致。
- API/CLI：`compile_model(..., gemm_backend='conv'|'ab2b-m8n')` 默认 conv；CLI `--gemm-backend {conv,ab2b-m8n}` 默认 conv。
- opt-in 语义：仅 `gemm_backend='ab2b-m8n'` 时，单个精确 f32 MatMul/Gemm（A[8,8]×B[8,512]，无转置/无 batch/无 bias）转换为 `gemm_f32_m8k8_ab2b`；默认 conv 不转换、不改变既有行为。未转换的 f32 MatMul/Gemm 仍 fail-closed。
- 不添加 ONNX importer 自动把任意 MatMul/Gemm 转 M8N；仅精确几何 opt-in。不推广任意 GEMM。
- IR 注册（Q128）：`gemm_f32_m8k8_ab2b` 已注册为内部 IR op（不经 ONNX importer；generic lowerer 不 lower），避免 emit_ir/verify 往返未注册。
- 运行时输入/参考（Q128 中3 主机侧已闭合，`a96daae`）：`pack_m8n_ab`/`unpack`/`validate` 将 A[8,8]+B[8,512] 打成 32768B `ab`（A 每行前 8 列 + 零填充到 16384B，再接 B）；`compile_model` 支持 `m8n_input`/`m8n_inputs`/`m8n_a`/`m8n_b`/`sample_inputs`/`m8n_allow_synthetic`，并返回 `CompileResult.m8n_ab`/`m8n_input`；真实输入下 `run_reference` 用 `hex:` IR init 真算，与 probe `simulate_probe_ab2b` 逐位一致（冻结 input `b762a11c…` 可复现）；无真实输入且 `run_reference` 默认 fail-closed `E_M8N_INPUT_REQUIRED`，仅显式 `allow_synthetic` 才合成并标注。
- 生产闭环（Q134 设计 `fa5f081`；Q135 `c783456` 复核；主机侧）：CLI 新增 `--m8n-ab`（32768B）/`--m8n-a`（256B）/`--m8n-b`（16384B，raw LE f32）/`--m8n-allow-synthetic`（输出目录仍是 `--out`）；真实 A/B 下 `--reference` 真算；`compile_model` 在真实非合成输入且 emit_plan 时原子写 `out_dir/input.bin`（32768B，允许覆盖旧文件；合成不写）；`m8n_input` 增加 path/source/b_source，report artifacts 记录；probe/compile 双层拒绝 NaN/Inf（`E_M8N_INPUT_NONFINITE`，allow_synthetic 仍拒绝）；`--m8n-b` 必须与 ONNX initializer B 逐位一致，否则 `E_M8N_B_MISMATCH`；`--m8n-*` 配 `--gemm-backend conv` 报 `E_GEMM_M8N_BACKEND_REQUIRED`。Q135 must-fix 已按裁决落实：CLI 错误统一退 2（非 Q134 稿“退1”）；probe `ValueError` 在 compile 层映射为 `E_M8N_INPUT_NONFINITE`；互斥/conv 守卫和 `m8n_inputs` mapping B 一致性在 API/compile 层同拒。**尚未做**：设备侧 production runner 实跑（仍不触设备；固定 SHA 证据迁移需确认）；不宣称 C box2/f10/窗口上限或通用 GEMM。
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
- `tools/test_xmnpu_m8n_production.py`：57 项 PASS（49 旧 + 8 个闭包测试方法；含 CLI 真实 A/B、input.bin、B mismatch、非有限 A/B/ab/list、allow_synthetic、conv 守卫、冻结 SHA、默认 conv 不变；`-W error::ResourceWarning` 干净；Q132 复核见 `notes/xmnpu-p2-ab2b-m8n-input-review.md`）。
- `tools/test_xmnpu_p2_tma_probe_m8n.py`：16 项不退化；QA：`artifacts/xmnpu/qa/run_local_tests.py` 30/30 PASS。

## 限制
- 仅固定几何 M=8,K=8,N=512 f32，不推广任意 GEMM；不声称 AB2b 全链完成；C box2 未证；f10 未解码；v1.0 仍暂停。
- 已 waived=18 为 opt-in 生产继承（严格合同+显式 waiver 文档；最终用户确认）。
- 后续：Q135 复核与合并（R149）；设备侧 production 运行按冻结 plan/ELF/input SHA 证据迁移（不新开设备窗）；不触设备。

## ONNX opt-in 入口与诊断（Q125/Q126 收尾）
- 入口：`compile_model(..., gemm_backend='ab2b-m8n')` 在 `import_onnx` 与可选 `optimize` 之后、lowering 之前执行 `_apply_ab2b_m8n_conversion(graph, backend)`。CLI `--gemm-backend {conv,ab2b-m8n}` 默认 conv。
- 转换条件：单节点 f32 MatMul/Gemm，A[8,8]×B[8,512]→C[8,512]，rank2，无 batch/广播；Gemm transA=transB=0、alpha=1、C 缺省或 beta=0；A 为运行时 graph input、B 为常量 initializer；节点输出为 graph output。转换为 `gemm_f32_m8k8_ab2b`。
- 诊断：backend 不匹配/无精确匹配 `E_GEMM_M8N_BACKEND_REQUIRED`；几何/属性不符 `E_GEMM_M8N_GEOMETRY`；dtype 不符 `E_DTYPE`。默认 conv 不转换、不改变既有 f32 MatMul/Gemm fail-closed 行为；无静默回退。
- 转换位置说明：放在 optimize 之后，因为单节点精确图下 optimizer 仅做常量折叠/清理；A 为运行时输入阻止 MatMul 被折叠，转换前置条件稳定。`--no-fold` 或双常量情形下 A 非运行时输入，转换失败，不产生 M8N plan。
- 产物：`compile_model` 写 `plan.xkg` + 冻结 probe ELF token（同目录）；真实非合成输入写 `out_dir/input.bin`（32768B，原子写，允许覆盖）并记录 path/source/b_source 与 report artifacts；`CompileResult.m8n_ab` 同步返回；合成仅显式 `allow_synthetic`，不写 `input.bin`。
- CLI help 已更新为 ONNX opt-in 语义。
- 测试：`tools/test_xmnpu_m8n_production.py` 57 项 PASS（新负例统一断言 CLI 退 2）；`tools/test_xmnpu_p2_tma_probe_m8n.py` 16 项；QA 30/30；Q132 复核 `b4484c4`（主机侧可合入，无硬阻塞；限制如上）；Q134 设计 `fa5f081`；Q135 `c783456` 复核：支持、无硬阻塞，must-fix（退码 2、非有限映射、API 守卫、mapping B 一致）已按上述裁决实现，Q135 笔记待 R149 入 main。
