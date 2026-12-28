# Q58 QLinearMatMul / int8 MatMul 路由与覆盖审计

> 主机离线只读审计；不触设备、不改代码、不 push。基线 main `f0ad84a`，分支 `qwen/p2-qlinearmatmul-audit`。日期 2026-12-29。

## 1. 范围与方法

审计 QLinearMatMul 在 main 的 importer/IR/lowering/compile/interpret/guard 全路径与支持矩阵。
方法：读代码 + 运行现有主机测试 + 临时脚本构造最小图探测 importer/语义/编译边界。
主机统一 `tools/mlvenv/bin/python`（worktree 缺 mlvenv，用主仓；onnx 1.24.0 / ort 1.32.0）。TMPDIR=`.tmp_q58`（测后删）。

## 2. 支持矩阵

| 维度 | 状态 | 证据 |
|---|---|---|
| opset | since_version=21；importer 支持 13-17，无 per-op since 门控 | onnx.defs.get_schema；importer 无版本检查 |
| A/B dtype | u8/i8 可混合；编译路由 A 须 u8 | importer :3047-3163；_build_qmm :273-276 |
| scale/zp 标量 | ✅ 支持 | prepared 两模型均标量 a_scale/a_zp |
| 权重 scale per-channel | ✅ 支持（b_scale[N]） | _build_qmm :316-326 |
| 激活 scale per-row | ⚠️ importer 接受、语义正确、编译静默近似 | 见 §5 P1 |
| 输出 dtype | = y_zp dtype | importer :3047-3163 |
| rank-2 A | ✅ 编译路由要求 [M,K] | _build_qmm :277-281 |
| rank-3 A | ❌ 编译路由拒绝 | _build_qmm :277-281 |
| 外部输入 dtype | 须 f32（裸 u8/i8 拒） | xmnpu_onnx_int8.py:889-891, :1255 |
| transA/transB 属性 | ❌ 拒绝（check_attrs(())） | probe1 with_attr |
| QDQ 分解 | int8 路由展开 QLinearMatMul→qconv_i8 fake 1x1 | xmnpu_int8_ops.py:261-359 |

## 3. 实测命令与结果

主机测试（全过）：`test_xmnpu_ir.py` 36/36；`test_xmnpu_onnx_int8.py` 3/3（mobile/shuffle bitwise 0 mismatch）；`test_xmnpu_int8_qmm.py` 5/5；`test_xmnpu_int8_graph_compile.py` 16/16（真实模型 compile→plan→GC.interpret 逐位 0 mismatch）；`test_xmnpu_int8_qdq.py` 6/6；`test_xmnpu_int8_quant_dd.py` PASS；`test_xmnpu_int8_qadd.py` 6/6；`test_xmnpu_int8_qgap.py` 5/5；`test_xmnpu_onnx_qconv.py --local-only` 19/19；`test_xmnpu_int8_ops_proto.py` PASS；`test_xmnpu_int8_survey.py` 8/8。设备测试跳过（含 adb）。

最小图探测（`.tmp_q58/probe2_qmm_qdq.py`，f32→Q→QMM→DQ→f32，M=2,K=3,N=4，u8×i8→u8）：
- scalar（aS/aZ 标量）：semantic vs ORT 逐位 OK；compile vs ORT mismatch = 输入注入伪影（int8 路由输入 init="in"→pattern，input_hex 不适用；graph_compile 16/16 已证编译路由对真实模型正确）。
- per-row（a_scale[[0.05],[0.20]] + a_zp[2,1]）：ORT REJECTED（per-row zp 不允许）；semantic OK；compile 静默成功（未 fail-closed），compile vs semantic MISMATCH n=8。

prepared 模型 QMM：mobilenetv2_int8 a_scale/a_zp 标量、b_scale per-channel[1000]；shufflenetv2_int8 全标量。两模型编译路由均正确。

## 4. 失败/诊断表

| 场景 | 诊断 | 行为 |
|---|---|---|
| 裸 u8 外部输入 | E_INT8_DTYPE: external input 'A' must be f32 | fail-closed ✅ |
| transA 属性 | E_ATTR_VALUE: attribute(s) not supported | fail-closed ✅ |
| per-row a_scale + 标量 a_zp | E_SHAPE_INFER: a_scale shape must equal a_zero_point shape | fail-closed ✅ |
| per-row a_scale + per-row a_zp | 无诊断，compile 静默用 a_scale[0] | **静默近似 ❌** |
| rank-3 A | E_INT8_OP_UNSUPPORTED（编译路由） | fail-closed ✅ |

## 5. 差距与建议（P0/P1/P2）

**P1（重要，非阻塞）**：per-row a_scale 编译静默近似。
importer 接受 per-row a_scale/a_zp（同形，:3102-3124），语义路由 numpy 广播正确处理（xmnpu_onnx_int8.py:697-716），但编译 `build_plan` 只取 `a_scale.reshape(-1)[0]`（xmnpu_int8_device.py:891），`r32[:OC]=xs*ws/ys` 仅 per-OC（:922），无 per-row 机制 → 编译结果与语义参考不一致。`_build_qmm` 未校验 a_scale 形状（xmnpu_int8_ops.py:327-334）。当前 prepared 两模型均用标量 a_scale，不触发；但违反"禁止静默降级"。建议（不实施）：在 `_build_qmm` 加 a_scale 形状校验，per-row 时 raise E_INT8_OP_UNSUPPORTED（fail-closed），或实现 per-row scale 编译；加 per-row 用例到 test_xmnpu_int8_qmm.py。

**P2（测试基础设施）**：编译路由最小图逐位对比不支持输入注入。int8 路由输入 buffer init="in"→pattern()，input_hex 不适用；最小图 compile vs ORT 对比需手动注入 IR 输入 buffer（graph_compile 用 `_run_interpret_f32` 后处理）。建议文档说明或提供注入支持。

**P2（ORT 分歧）**：importer 允许 per-row a_scale/a_zp，ORT 1.32 拒绝 per-row zp（quantize_linear_matmul.cc:78）。per-row 模型无法 ORT 验证。建议文档说明分歧。

## 6. 与验收1 的关系

验收1（notes/xmnpu-general-compiler-roadmap.md:17）：2 个 int8 模型 + 逐位一致。当前 prepared 两模型均用标量 a_scale，编译路由正确，graph_compile 16/16 逐位 0 mismatch → 验收1 不受影响。per-row 缺口为潜在（latent），不影响当前验收。

## 7. 证据引用

importer `tools/xmnpu_onnx_importer.py:3047-3163`（aux 形状 :3102-3124）；语义 `tools/xmnpu_onnx_int8.py:697-716`；编译展开 `tools/xmnpu_int8_ops.py:261-359`（a_scale 形状未校验 :327-334）；编译 plan `tools/xmnpu_int8_device.py:891`（xs=a_scale[0]）、:922（r32 per-OC）；compile 路由 `tools/xmnpu_compile.py:394-402`（_QUANT_ROUTE_OPS）、:521-535（quant_route）、:654-687（lower_graph）；f32 gate `tools/xmnpu_onnx_int8.py:889-891, :1255`；规范 `notes/xmnpu-ir-v2.md` §4.1.1（:308-330）；验收 `notes/xmnpu-general-compiler-roadmap.md:17`。

---
_审计完成 2026-12-29。主机离线只读；不触设备、不改代码、不 push。_