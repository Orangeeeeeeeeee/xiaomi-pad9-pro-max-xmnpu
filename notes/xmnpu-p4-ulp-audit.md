# P4 严格正确性（f16 ≤1–2 ULP）主机审计报告

## 0. 结论先行
- **严格口径（≤2 ULP on |ref|≥1e-3）当前 Fail**：全量模型未达；`strict_ulp_required=false`，门禁仍为 `atol/rtol`。
- **atol 门禁当前 Pass**：15 个 v1 f16 模型 + 5 个 extended 非 CNN 模型 device PASS（fail_count=0），但 max_ulp/max_ulp_nonzero 对多数模型远超 2（例 mobilenetv2 15115、tinyyolov2 12367、super_resolution 942）。
- **根因不是单点 kernel bug**：主要为 f16 存储舍入逐层累积、conv bias 的 device second-rounding、累加顺序差异（host f32 accum vs ORT/device 可差 1 ULP），以及 near-zero 放大。严格 ULP 需要算法/实现改动或重新定义验收口径。

## 1. 口径与证据盘点
来源：`notes/xmnpu-general-compiler-roadmap.md` §0（f16 ≤1–2 ULP 级）、`notes/xmnpu-p4-final.md` §1/§3、`notes/xmnpu-toolchain-status.md` §16、`notes/xmnpu-v1-acceptance.md`、`tools/xmnpu_e2e_model.py`（`ULP_TARGET=2`、`ULP_NONZERO_ABS_MIN=1e-3`）。

- 默认门禁：`|a-b| <= atol + rtol*|ref|`，f16 默认 `atol=rtol=0.02`。
- `max_ulp` 全元素诊断；`max_ulp_nonzero` 仅 `|ref|>=1e-3`；strict 仅在 `--strict-ulp` 下要求 `max_ulp_nonzero <=2`。
- 15 v1 模型：atol 默认 0.02，除 mobilenetv2 声明 0.05、candy/mosaic 声明 0.6。
- Candy/mosaic：默认 0.02 下 fail 407/368，但 declared atol=0.6；<|constrain|>ref|≥100 相对误差 ≤1.14%，corr>0.999998；strict ULP 仍 20681/22266（仅诊断）。
- Extended 5 模型：atol=0.02，strict_ulp=false；seq_tagging_mlp max_ulp 119，embedding_lookup 16（host 诊断）。

atol 依赖清单（声明非默认）：
- mobilenetv2：atol=0.05, rtol=0.02（f16 深层舍入 + device conv f16 写回 + tile_add bias second rounding）。
- candy, mosaic：atol=0.6, rtol=0.02（大值累积误差）。
- 其余 13 v1 + 5 extended：atol=rtol=0.02。

## 2. 主机 ULP 归因（compile→interpret）
证据：
- `tools/test_xmnpu_onnx_conv.py --local-only`：9/9 Conv case 主机 interpret vs NCHW 参考 **字节精确**（conv/bias/relu/chain/add_const）。说明 lowering/interpret 自身与 conv_ref 一致。
- 独立 ORT 对比探针（`/tmp/free_eval/ulp_audit/probe_ref2.py`）：单层 f16 Conv（16×16, 8×8, 3×3, 随机高斯输入）主机 f32-accum 参考 vs ORT CPU f16 输出 max_ulp_all=1（3 个种子）。→ **累加顺序差异可造成 1 ULP**，与数学误差无关。
- `tools/xmnpu_graph_compiler.py:_conv_ref`：f16 路径用 float32 累加再 cast；device conv kernel 可能 f16 写回 + bias second rounding（mobilev2 说明）。
- `notes/xmnpu-conv-general.md`/`xmnpu-lowering.md`：stock conv 相位累加顺序/舍入导致 1–2 ULP；`np.matmul` BLAS 累加顺序与标量参考可差 1 ULP，故 expected 不用 np.matmul。
- Candy/mosaic：误差连续、量级相关、corr>0.999998，无坏块；严格 ULP 在小值区被 f16 网格放大，非缺陷。

结论：误差来源优先级：
1. f16 存储舍入逐层累积（深度网络）。
2. conv kernel device second-rounding（f16 写回 + bias add）。
3. 累加顺序（host vs ORT/device）导致的 1–2 ULP。
4. near-zero 域 ULP 放大（非门禁）。

## 3. 可操作建议（不放宽容差/不改阈值）
- 若坚持 strict ≤2 ULP：需要 conv kernel 改为 f32 累加/单次舍入（bias 融合到 accum），并对齐 ORT 累加顺序；对 candy/mosaic 等大值输出需评估 f32 中间/输出或接受 declared atol。
- 验收建议：保留 atol 门禁 + strict_ulp 诊断；将 strict 门禁仅用于新算子/小图；对 15 v1 模型记录 max_ulp_nonzero 作为趋势，不作为 fail。
- 文档：明确 f16 reference note（ORT CPU f16、累加顺序声明）；避免把 atol 通过表述为 “≤2 ULP 达标”。
- 测试：新增 small-graph strict ULP 回归（单 conv/pointwise）与 accumulation-order 测试；candy/mosaic 保持 declared atol。

## 4. 复现命令
- `tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv.py --local-only`（9/9 exact）
- `tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py --model mobilenetv2 --local-only`（需 golden inputs；生成 max_ulp 报告）
- `tools/mlvenv/bin/python /tmp/free_eval/ulp_audit/probe_ref2.py`（单层 conv ULP vs ORT）

## 5. 本分支改动
- 无代码改动；仅审计与报告。必要时可在分支提交文档/测试小修，但本报告不修改验收阈值。
