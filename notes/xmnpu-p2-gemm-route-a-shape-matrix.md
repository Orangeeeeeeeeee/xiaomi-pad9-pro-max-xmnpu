# Q60 — Route A（f16 conv GEMM）主机形状覆盖矩阵与边界审计

> 只读/主机离线；不触设备、不改代码、不 push。基线 main `d09e8f1`，分支 `qwen/p2-gemm-route-a-shape-matrix`。
> Q57 审计（`notes/xmnpu-p2-gemm-route-a-host-audit.md`）确认 Route A 主机端到端可用；本笔记补形状矩阵与 bundle guard 边界。

## 1. 范围与边界

- Route A：ONNX MatMul/Gemm rank-2（及 rank-3 batch）→ `tools/xmnpu_lowering.py:7318 _lower_gemm` → 1×1 stock conv f16；smem 溢出转 convgen（`tools/xmnpu_convgen.py:1365 lower_gemm`，W=16 宽度填充）。
- 精度：Route A 仅 f16。CLI `--precision auto`/`f32` 不路由 MatMul（exit 3 + 诊断）；Python API `lower_graph(precision="f32")` 静默按 f16 降级（P2-1，无诊断）。
- 安全域（`notes/xmnpu-p2-gemm-shapes.md:15`）：任意 M≥1、N≥1、1≤K≤8176；K≥8177 拒绝（split-K 未做，P2-2）。
- 数值契约：Path C atol/rtol=2e-2（`tools/test_xmnpu_onnx_matmul_rank2_m.py:45-46`）；参考为独立 numpy fp64 累加循环。

## 2. 命令（统一 `tools/mlvenv/bin/python`，TMPDIR=`.q60-tmp`）

- 矩阵探针 `.q60-tmp/matrix_probe.py`：24 点 import→lower→interpret→fp64 参考；14 点另经 `compile_model(precision="f16", bundle_dir=…)` 导出 bundle。
- guard 边界 `.q60-tmp/guard_boundary_probe.py`：8 例验证 stock-W=1 vs convgen-W=16 分界。
- dev_verify 主机：`tools/xmnpu_dev_verify_gemm_conv.py --out-dir .q60-tmp/dev_verify`（无 `--run-device`，不触设备）。
- CLI：`tools/xmnpu_compile.py <onnx> --precision f16|auto|f32 [--bundle-dir DIR]`。基线：`tools/test_xmnpu_onnx_matmul_rank2_m.py`。

## 3. 结果表（24/24 expect-met；数值全 PASS，max_abs≤0.002135≪2e-2）

| 点 | M,K,N | 数值 | max_abs | plan/elf B | bundle guard |
|---|---|---|---|---|---|
| m1x1x1 | 1,1,1 | ok | 8e-06 | 1073/5168 | PASS |
| m4x64x32 | 4,64,32 | ok | 0.001076 | 1076/5168 | PASS（dev_verify 窗） |
| m8x128x64 | 8,128,64 | ok | 0.001854 | 1079/5168 | PASS（OC=64） |
| m5x3x9 | 5,3,9 | ok | 0.00085 | 1075/5168 | PASS（OC=16） |
| m16x256x128 | 16,256,128 | ok | 0.001428 | 1083/5168 | **FAIL E_CONV_GEOMETRY** |
| m64x1024x512 | 64,1024,512 | ok | 0.001975 | 281917/7768 | PASS（convgen） |
| m128x128x128 | 128,128,128 | ok | 0.001847 | 14863/7768 | PASS（convgen） |
| m128x64x1024 | 128,64,1024 | ok | 0.002135 | 208559/7768 | PASS（convgen） |
| m1x1024x1024 | 1,1024,1024 | ok | 0.001298 | 9188/7768 | PASS（convgen） |
| m2x4096x64 | 2,4096,64 | ok | 0.000889 | 133410/7768 | PASS（convgen） |
| m1x8176x1 | 1,8176,1 | ok | 0.000404 | 1082/5168 | PASS（K 上界） |
| m4x8176x16 | 4,8176,16 | ok | 0.001058 | 521526/7768 | PASS（K 上界） |
| m16x8176x1024 | 16,8176,1024 | ok | 0.001577 | —（1.39s） | OC chunking，未导出 |
| b2m4k1024n256 | B=2,4,1024,256 | ok | 0.001584 | 11184/7768 | PASS（batch） |
| g4x64x32_tb1 | 4,64,32 transB=1 | ok | 0.001062 | 1076/5168 | PASS |
| g4x64x32_ab | 4,64,32 α=0.5 β=2 | ok | 0.000939 | — | 数值 |
| m1x8x8 / m2x16x16 / m32x512x256 / m3x5x7 / m7x17x3 | 各 | ok | ≤0.001868 | — | 数值 |
| m1x8177x1 / m4x8177x16 / m1x8192x8 | K≥8177 | **reject** | — | — | E_LOWERING |

## 4. 关键边界与诊断

- **K 边界**：K=8176 接受（任意 N，含 N=1024 经 OC chunking）；K=8177/8192 拒绝，诊断 `[E_LOWERING] … xmnpu_convgen.lower_gemm failed: conv weight/OC chunking cannot satisfy p5+p6+p7<0x80000`（split-K 未做，P2-2）。
- **新发现 — bundle guard 缺口**：lowering 走 stock 路径（`p5+p6+p7<0x80000`，发 W=1，`tools/xmnpu_lowering.py:7615`）且 OC=align16(N)>64 时，`check_convsplit_geometry`（`tools/xmnpu_conv_geometry.py:203`，task-65/67/69 fail-closed）报 `E_CONV_GEOMETRY` → `export_runtime_bundle` 抛 E_BUNDLE（CLI exit 2）。实测 FAIL：(4,256,128)/(8,64,128)/(32,128,80)/(16,256,128)；convgen（W=16 填充）与 OC≤64 全 PASS。**数值（interpret）仍 PASS**，仅设备 bundle 被拒。
- 根因：GEMM stock 路径不做宽度填充 workaround；该 workaround 仅普通 Conv 路径用（`tools/xmnpu_lowering.py:7104 _conv_width_pad_delta`）。convgen gemm_f16 有 W=16 填充。
- **CLI 退出码**：auto/f32 → 3（"no legacy P0 lowering … MatMul"）；f16 → 0；guard 失败 bundle → 2。
- **P2-1**：`lower_graph(precision="f32")` 静默成功（实际 f16），无诊断。
- dev_verify 主机单窗（M=4,K=64,N=32）：PASS，waived=31，plan=1076 B，elf=5168 B（与 Q57 一致）。

## 5. 限制与建议（不实施）

- guard 为 fail-closed 设计；W=1 OW=1 OC>64 是否真机损坏未验证（task-67 仅探 W13-16@H11）。建议：OC>64 GEMM 改走 convgen（W=16 填充），或对 stock 路径应用宽度填充；若保留 W=1 需先真机验证。
- P1-1：CLI auto 不路由 f32 MatMul——建议补 f32→f16 诊断或文档明示。
- P2-2：K≥8177 需 split-K（未做）；拒绝阈值 8176 已确认。
- P2-3：rank-1 诊断欠专属（建议专属诊断）。
- 测试覆盖缺口：无测试覆盖 N>64 bundle guard 行为；建议补 guard 边界测试（stock-W=1 + OC>64 → E_CONV_GEOMETRY）。

## 6. 证据分级

- 已实测：24 点矩阵、8 guard 边界例、dev_verify 主机、CLI 退出码、rank2_m 24 PASS、P2-1 静默 f16。
- 沿用 Q57：chunking 测试 67 PASS、onnx_matmul_rank2_n、ort_ref 基线、Q57 安全域推导。
- 尚未测：真机 guard 行为（W=1 OW=1 OC>64）、split-K、f32 真精度路径。

_本笔记为 Q60 只读审计产物；未改代码/测试/CLI，未触设备。_