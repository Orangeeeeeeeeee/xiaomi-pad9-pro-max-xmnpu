# xmnpu P4：ONNX Runtime CPU 性能基线（23 模型，离线）

- 日期：2026-12-24（Asia/Shanghai）
- 负责任务：Team task-15 / `ort-baseline-impl`（P4 ORT CPU 基线工具与报告）
- 写范围：仅新增 `tools/xmnpu_ort_baseline.py`、`tools/test_xmnpu_ort_baseline.py`、`notes/xmnpu-ort-baseline.md`、`models/reports/ort_cpu_baseline.json`；未改既有文件、未执行 adb/设备操作、未提交。
- 环境：Linux x86_64（6.18.18.c1186-trim-x86_64-with-glibc2.36）、12 vCPU、Intel Core i5-10400F CPU @ 2.90GHz、67.4GB RAM；`tools/mlvenv/bin/python` = Python 3.11.2；`onnxruntime` 1.32.0（build `git-commit-id=fab30a4`，Release）；`numpy` 2.4.6；`onnx` 1.24.0。
- 运行配置：CPU only（`CPUExecutionProvider`），`intra_op_num_threads=1`、`inter_op_num_threads=1`、`ORT_ENABLE_ALL`，`warmup=2`、`iterations=5`；无网络、无设备访问。

## 1. 结论

- 23/23 模型均实际创建 ORT CPU 会话并完成推理，`status=ok`、`exit_code=0`；没有静默跳过模型。
- `summary.failure_classes = {}`：无 `model_missing` / `golden_missing` / `load_error` / `input_mismatch` / `run_error` / `golden_mismatch` 等失败类别需要列出。
- golden 数值诊断：21 个模型 `match`；2 个量化模型 `reference_golden_diff`（记录在报告中，不是推理失败）：
  - `mobilenetv2_int8`：max_abs `2.2420241832733154`（`golden_source=onnx.reference.ReferenceEvaluator/int32`，文件 `models/golden/mobilenetv2_int8.ref.npz`）
  - `shufflenetv2_int8`：max_abs `1.2068002223968506`（`golden_source=onnx.reference.ReferenceEvaluator/int32`，文件 `models/golden/shufflenetv2_int8.ref.npz`）
- `tinyyolov3`（既有非目标模型）也在 registry 中并被实际运行：`status=ok`，golden 对照 `match`，max_abs `0.0`；其输出包含空形状 int32 张量，报告按空数组正常判定，不算失败。
- 最终报告：`models/reports/ort_cpu_baseline.json`（schema `xmnpu.ort_cpu_baseline.v1`，23 条记录，7922 行，213,212 字节，`generated_at=2026-12-24T02:59:49Z`）。

**重要：本报告是主机 CPU f32 推理基线，不能与设备 `p4_bench` 的 f16 NPU 计时直接相除得到加速比。** 两者的精度路径（f32 vs f16）、执行单元/数据布局、编译与搬运边界、测量方式、线程/频率条件均不同；任何“x 倍加速”比较都必须另有同精度、同测量边界的对照实验，本任务不产出也不暗示此类数字。

## 2. 交付文件与 SHA-256

| 文件 | 说明 | SHA-256 |
|---|---|---|
| `tools/xmnpu_ort_baseline.py` | 基线工具（CLI + 可导入函数） | `02a48aa15dd3a9f2f4ffc755cf4c068766c46364ac6d2878ea904abf5380377a` |
| `tools/test_xmnpu_ort_baseline.py` | 26 个 unittest，含真实 ORT 23 模型集成测试 | `87c68ebdee7fc82f3f6ba8b1575ec171402b68c2a88dbd2d5f47178d3906fa7` |
| `models/reports/ort_cpu_baseline.json` | 最终测量报告 | `6b21ade45302b3756f18ed63ddcbc0b8723ed85d06ffeba3c5dbae46735b790e` |
| `notes/xmnpu-ort-baseline.md` | 本说明 | 本文生成后不再修改；报告与工具哈希见上 |

报告哈希对应本次测量结果；重新运行会使 `generated_at`、计时与报告哈希变化，属于预期。

## 3. 工具行为与报告结构

### 3.1 选模型与输入

- 默认从 `tools/xmnpu_e2e_model.py` 的 `ALL_MODELS` / registry 读取 23 个模型（`M1` 5 个 + `extended` 18 个，包含 5 个非 CNN 模型），顺序与 registry 一致。
- `--models all` 或 `--models id1,id2` 选择子集；`--list-models` 输出模型列表与 `suite`/`category`；未知模型立即报 `ValueError`（非零退出）。
- 固定输入直接来自 registry 对应 golden（`models/golden/<id>.npz` 或 `*.ref.npz`），使用 `tools/xmnpu_e2e_model.py:load_golden_checked` 校验 prepared SHA、输入名/shape/dtype/seed 元数据；不使用随机输入。
- 输入映射：按 ORT 会话要求的输入顺序，校验 golden 输入名全集、缺失/多余输入、静态 shape 与 dtype；不满足时不执行推理并记录 `input_mismatch`。

### 3.2 测量方法

- 每个模型独立创建 ORT 会话；计时只包含 `InferenceSession(...)` 创建（`session_create_ms`）与 `session.run(None, feeds)` 的单次调用；不包含模型/golden 文件读取与 SHA 校验。
- 2 次 warmup 后计 5 次，先 `gc.collect()` 再计时（`time.perf_counter()`）；记录每次时间、`mean`/`median`/`p90`/`min`/`max` 与首次 warmup 时间。单线程执行。
- 输出对照为诊断性：对每个输出比较 shape/dtype、有限值、`max_abs`/`mean_abs`/`max_rel` 与固定带宽 `atol=rtol=0.02`（`close`）；仅作基线诊断，不替代设备精度门禁。
- 推理错误、输出名不匹配、输出 dtype/shape 不匹配等均记录为逐模型 `status != ok`；若发生会在 `summary.failed` 与 `summary.failure_classes` 中体现，不终止其他模型的记录、不静默跳过。本次最终结果无此类失败。
- 报告中同时记录模型/golden 的逐输入、逐输出 `shape/dtype` 对照（`input_mapping.comparisons`、`output_mapping.comparisons`）以及 golden 的 `input_spec`/`output_spec`，便于审阅一致性和复现。

### 3.3 报告字段（概要）

顶层：`schema`、`tool`、`generated_at`、`run_mode`、`device_access`、`network_access`、`host`、`ort`、`config`、`selected_models`、`limits`、`summary`、`models`。

每条模型记录包含：
- `id` / `suite` / `category` / `status` / `failure_class` / `error`
- `registry`（registry 派生元数据）、`files`（model/golden 的路径、字节数、SHA-256）
- `golden`（golden 文件 SHA、`golden_source`、meta、`input_spec`/`output_spec`、输入输出名、prepared SHA 对照）
- `session`（`create_ms`、providers、cpu_only、输入/输出描述）、`input_mapping`、`output_mapping`
- `diagnostic_comparison`（每输出 shape/dtype/finite/max_abs/mean_abs/max_rel/close）
- `accuracy`（逐输出诊断结果及 `status`）
- `timing`（`warmup_runs`、`iterations`、逐次毫秒、`session_create_ms`、`stats`）

辅助模式：
- `--check` / `--dry-run`：只创建会话并做输入/输出映射与元数据校验，不执行推理；报告 schema 为 `xmnpu.ort_cpu_baseline.check.v1`，每条记录 `check.ready`、`check.inference_run=false`。
- `--list-models`：不创建会话，列出 23 模型。

## 4. 最终测量结果（23/23 `ok`）

单位：毫秒；`session` 为会话创建耗时；所有模型 1 线程、warmup 2、iterations 5。小模型计时受单次 run 开销噪声影响明显，`median` 为主，同时保留 `mean`/`p90` 供审阅。

| 模型 | suite | golden 对照 | median | mean | p90 | session |
|---|---|---:|---:|---:|---:|---:|
| `mnist` | M1 | match | 0.0419 | 0.0519 | 0.0741 | 3.353 |
| `super_resolution` | M1 | match | 54.1850 | 54.7038 | 55.7431 | 1.281 |
| `candy` | extended | match | 180.0761 | 180.5726 | 182.3874 | 12.317 |
| `mosaic` | extended | match | 179.2625 | 180.1732 | 181.8705 | 9.661 |
| `ultraface_rfb320` | extended | match | 2.6848 | 2.7518 | 2.9168 | 13.769 |
| `mobilenetv2` | M1 | match | 7.4057 | 7.5019 | 7.7371 | 15.166 |
| `mobilenetv2_int8` | extended | reference_golden_diff | 6.1414 | 6.1499 | 6.2650 | 10.685 |
| `squeezenet11` | M1 | match | 6.5475 | 6.6235 | 6.7858 | 7.427 |
| `shufflenetv2` | extended | match | 4.3933 | 4.4096 | 4.5411 | 20.002 |
| `shufflenetv2_int8` | extended | reference_golden_diff | 4.1961 | 4.2543 | 4.3929 | 18.340 |
| `googlenet` | extended | match | 53.2641 | 53.2415 | 53.3942 | 26.034 |
| `inceptionv1` | extended | match | 50.1827 | 50.0248 | 50.2721 | 26.919 |
| `densenet121` | extended | match | 63.0862 | 63.7863 | 65.2628 | 95.309 |
| `emotion_ferplus` | extended | match | 15.8736 | 15.8678 | 15.9893 | 34.116 |
| `tinyyolov2` | extended | match | 62.8836 | 63.2025 | 64.1952 | 92.393 |
| `tinyyolov3` | extended | match | 51.5853 | 51.6506 | 52.1963 | 54.172 |
| `efficientnet_lite4` | extended | match | 30.6799 | 30.5945 | 30.8819 | 43.337 |
| `resnet18_v2` | M1 | match | 32.1458 | 32.1961 | 32.3832 | 45.005 |
| `mlp_tabular` | extended | match | 0.0143 | 0.0256 | 0.0496 | 0.777 |
| `attn_pool` | extended | match | 0.0136 | 0.0232 | 0.0435 | 0.610 |
| `wide_deep_rec` | extended | match | 0.0117 | 0.0207 | 0.0391 | 0.689 |
| `seq_tagging_mlp` | extended | match | 0.0162 | 0.0251 | 0.0468 | 0.687 |
| `embedding_lookup` | extended | match | 0.0092 | 0.0172 | 0.0342 | 0.435 |

说明：

- `M1` suite 5 个（`mnist`、`super_resolution`、`mobilenetv2`、`squeezenet11`、`resnet18_v2`），`extended` 18 个（含 5 个非 CNN 模型）。
- 超小模型的 `0.009–0.016ms` 量级主要反映 ORT 单次调用开销与计时噪声，不代表跨设备性能结论。
- 所有失败类别为空；若后续出现失败，仍会逐模型保留记录并填入 `failure_classes`，不参与静默过滤。

## 5. 测试与验证证据（2026-12-24）

```bash
tools/mlvenv/bin/python tools/test_xmnpu_ort_baseline.py
# Ran 26 tests in 10.670s — OK
```

测试覆盖：

- golden `in::` 前缀解析、NPZ/映射输入、缺失/多余输入、shape/dtype 不匹配、非静态 dim 的兼容判断；
- `compare_outputs` 的 `match` / `reference_golden_diff` / `mismatch`；
- fake session：成功（含 golden 诊断与新增 input/output `comparisons`、`input_spec`/`output_spec`）、check 模式、run_error、input_mismatch、output_mismatch、非 CPU 拒绝、load_error、非量化 mismatch；
- 失败分类与 `_fail` 返回路径；时间统计 `mean/median/p90`；
- 模型选择、缺失模型/缺失 golden 显式记录、CLI `--list-models` / 参数错误 / `--check --dry-run`；
- 真实 ORT 单模型与全 23 模型集成（使用真实 registry、golden 与 ORT 1.32.0）。

集成/实际运行：

```bash
tools/mlvenv/bin/python tools/xmnpu_ort_baseline.py --models all --check > /tmp/kc_p4_ort_check_all.json
# rc=0; 23/23 check.ready=true; check.inference_run=false
tools/mlvenv/bin/python tools/xmnpu_ort_baseline.py --models all \
  --iterations 5 --warmup 2 --threads 1 \
  --json-out models/reports/ort_cpu_baseline.json
# ORT_CPU_BASELINE total=23 ok=23 failed=0 exit=0
```

## 6. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"

# 1) 单测（默认 <60s）
tools/mlvenv/bin/python tools/test_xmnpu_ort_baseline.py

# 2) 模型列表（23 个，来自 registry）
tools/mlvenv/bin/python tools/xmnpu_ort_baseline.py --list-models

# 3) 只做会话/映射预检，不推理
tools/mlvenv/bin/python tools/xmnpu_ort_baseline.py --models all --check

# 4) 重跑最终基线（默认 config = 1/1 线程、warmup 2、iterations 5）
tools/mlvenv/bin/python tools/xmnpu_ort_baseline.py --models all \
  --iterations 5 --warmup 2 --threads 1 \
  --json-out models/reports/ort_cpu_baseline.json

# 5) 校验报告摘要与哈希
tools/mlvenv/bin/python - <<'PY'
import json, hashlib
p = 'models/reports/ort_cpu_baseline.json'
raw = open(p, 'rb').read()
r = json.loads(raw)
print('sha256:', hashlib.sha256(raw).hexdigest())
print('generated_at:', r['generated_at'])
print('summary:', r['summary'])
PY
```

最终报告 SHA-256：`6b21ade45302b3756f18ed63ddcbc0b8723ed85d06ffeba3c5dbae46735b790e`（重跑会变）。

## 7. 失败/异常清单

- 最终运行：**无失败模型**（23/23 `ok`，`failure_classes={}`）。
- 诊断性差异：`mobilenetv2_int8`、`shufflenetv2_int8` 与 ONNX ReferenceEvaluator int32 golden 的 `reference_golden_diff` 已按模型记录（max_abs 见 §1）；这是量化 golden 约定下的参考差异，不是 ORT 推理异常。
- ORT 日志中的 `CleanUnusedInitializersAndNodeArgs` 等提示为 warning（如部分模型的未使用 initializer），不影响结果与退出码，未记作失败类别。
- 工具原本会在模型/golden 文件缺失、golden 读取异常、输入/输出不匹配或推理异常时，把 `status != ok` 与 `failure_class` 写入各自记录，并继续处理其余模型；这些路径均有单测。

## 8. 限制与未决项

1. **不可直接与设备计时比较**：CPU f32 与 `p4_bench` f16 NPU 的精度路径、算子/布局、边界和测量条件不同；不得用本报告的毫秒值计算或宣称设备加速比。
2. **单机单线程、单次会话**：当前固定 1/1 线程与 `ORT_ENABLE_ALL`；未做线程数、图优化级别、内存占用、per-op profiling 或跨机扫描，不具备官方 benchmark 的稳定性保证。
3. **小模型噪声**：毫秒以下的模型耗时主要受调度/计时粒度影响；`median` 已记录，勿将差异解释为有意义的性能差距。
4. **check 模式不推理**：`--check` 只验证会话创建、输入/输出映射与元数据；数值正确性依赖完整运行模式及 `tools/test_xmnpu_ort_baseline.py` 中的真实 ORT 集成测试。
5. **量化诊断口径**：两个 int8 模型的 golden 是 `.ref.npz`（ONNX ReferenceEvaluator/int32），诊断带宽 `atol=rtol=0.02` 仅作 CPU-vs-reference 记录；本次没有把量化差异改成失败，也没有伪造设备精度结论。
6. **环境依赖**：需要 `tools/mlvenv` 中的 ONNX Runtime 1.32.0 与仓库模型/golden 文件（已存在）；不触设备、不联网。报告中的主机/版本字段绑定本次环境，其他机器重跑需重新标注。
7. **范围约束**：未修改既有 CI、模型库、README 或 SDK；仅新增约定四个文件。若后续希望接入 CI，可在 lead 批准后单独新增 job（建议仅跑单测或 `--check`；完整基线时长/环境需固定）。
8. **复现边界**：报告哈希对应本次运行；重跑时间与 SHA 变化属正常。测量只包含会话创建与单次推理；不包含文件 IO、哈希校验与预热准备开销，勿与端到端应用延迟混用。
