# xmnpu P4 证据矩阵 / 门禁摘要（只读复核）

> 本笔记由只读工具 `tools/xmnpu_p4_evidence.py` 对仓库现有证据做复核生成，用于 v1.0 验收核对，
> 避免手工文档计数/口径漂移。**只读分析，不修改任何门禁/阈值/验收口径/证据；不宣告任何新 PASS。**
> 复核口径以 `notes/xmnpu-general-compiler-roadmap.md` §0 与 `models/models.json` 为准。

- **as-of commit**: `1dbf705`（main / Round92 基线）
- **复核工具**: `tools/xmnpu_p4_evidence.py`（schema `xmnpu.p4_evidence_matrix.v1`，纯 stdlib，只读）
- **测试**: `tools/test_xmnpu_p4_evidence.py`（8/8 通过，含真实仓库 smoke 只读校验）
- **models.json generated_at**: `2026-12-23T04:14:33Z`；`e2e_updated_at`: `2026-12-25T06:47:57+08:00`；`device_pass_counts.as_of`: `2026-12-26`

## 0. 口径（计数定义）

- **真实模型真机通过 = 17**：15 个 f16 目标（门禁 atol/rtol）+ 2 个 int8 整图（门禁 bitwise_exact，逐位一致 diff=0）。
- **合成非 CNN = 5**：独立门禁（atol/rtol=0.02），单列，不计入 17 个真实模型。
- **非目标 = 1**：tinyyolov3，v1 诊断项，local fail（非真机目标）。
- **device_pass 合计 = 22** = 17（真实）+ 5（合成非 CNN）。
- 注册表模型总数 = 23。

## 1. 计数（declared vs recomputed，一致性判定）

| 字段 | declared（models.json） | recomputed（工具复核） |
|---|---|---|
| registry_model_count | 23 | 23 |
| real_f16_v1_targets | 15 | 15 |
| real_int8_whole_graph | 2 | 2 |
| real_model_device_pass | 17 | 17 |
| synthetic_noncnn_separate_gate | 5 | 5 |
| non_goal_local_fail | 1 | 1 |
| total_device_pass | 22 | 22 |

**一致性判定：declared 与 recomputed 一致（mismatches=0）。**
e2e_summary.status_counts: `{"device_pass": 22, "local_fail": 1, "blocked": 0, "pending": 0}`；
v1_f16_targets: `{"target_count": 15, "device_pass_count": 15, "all_pass": true}`。

## 2. 逐模型矩阵（23 模型注册表，实测）

| model | class | dtype | status | mode | device_pass | max_abs | diff/fail | 容差 | max_ulp | 证据 |
|---|---|---|---|---|---|---|---|---|---|---|
| attn_pool | synthetic_noncnn | f16 | pass | device | PASS | 0.000340998 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（1） | p4_noncnn_matrix.json + p4_noncnn_attn_pool_evidence.json, p4_noncnn_attn_pool_device_result.json |
| candy | real_f16 | f16 | pass | device | PASS | 0.565681 | 0 | atol_rtol atol=0.6 rtol=0.02 | 有（20744） | m1_candy.json |
| densenet121 | real_f16 | f16 | pass | device | PASS | 0.0235453 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（10554） | m1_densenet121.json |
| efficientnet_lite4 | real_f16 | f16 | pass | device | PASS | 0.000443317 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（20） | m1_efficientnet_lite4.json |
| embedding_lookup | synthetic_noncnn | f16 | pass | device | PASS | 5.43892e-05 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（0） | p4_noncnn_matrix.json + p4_noncnn_embedding_lookup_evidence.json, p4_noncnn_embedding_lookup_device_result.json |
| emotion_ferplus | real_f16 | f16 | pass | device | PASS | 0.00165303 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（46） | m1_emotion_ferplus.json |
| googlenet | real_f16 | f16 | pass | device | PASS | 0.000498623 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（6） | m1_googlenet.json |
| inceptionv1 | real_f16 | f16 | pass | device | PASS | 0.000219569 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（5） | m1_inceptionv1.json |
| mlp_tabular | synthetic_noncnn | f16 | pass | device | PASS | 3.48017e-05 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（1） | p4_noncnn_matrix.json + p4_noncnn_mlp_tabular_evidence.json, p4_noncnn_mlp_tabular_device_result.json |
| mnist | real_f16 | f16 | pass | device | PASS | 0.00485265 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（10） | m1_mnist.json |
| mobilenetv2 | real_f16 | f16 | pass | device | PASS | 0.04037 | 0 | atol_rtol atol=0.05 rtol=0.02 | 有（15115） | m1_mobilenetv2.json |
| mobilenetv2_int8 | real_int8 | exact | pass | device | PASS | 0 | 0 | bitwise_exact（逐位一致） | 无 | e2e_evidence_20261223/int8_mobilenetv2_result.json |
| mosaic | real_f16 | f16 | pass | device | PASS | 1.044 | 0 | atol_rtol atol=0.6 rtol=0.02 | 有（21517） | m1_mosaic.json |
| resnet18_v2 | real_f16 | f16 | pass | device | PASS | 0.0148277 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（458） | m1_resnet18_v2.json |
| seq_tagging_mlp | synthetic_noncnn | f16 | pass | device | PASS | 0.000249397 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（16） | p4_noncnn_matrix.json + p4_noncnn_seq_tagging_mlp_evidence.json, p4_noncnn_seq_tagging_mlp_device_result.json |
| shufflenetv2 | real_f16 | f16 | pass | device | PASS | 0.035399 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（921） | m1_shufflenetv2.json |
| shufflenetv2_int8 | real_int8 | exact | pass | device | PASS | 0 | 0 | bitwise_exact（逐位一致） | 无 | e2e_evidence_20261223/int8_shufflenetv2_result.json |
| squeezenet11 | real_f16 | f16 | pass | device | PASS | 0.0191495 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（121） | m1_squeezenet11.json |
| super_resolution | real_f16 | f16 | pass | device | PASS | 0.00193548 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（6455） | m1_super_resolution.json |
| tinyyolov2 | real_f16 | f16 | pass | device | PASS | 0.0151501 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（12367） | m1_tinyyolov2.json |
| tinyyolov3 | local_fail_non_goal | f16 | fail | local | no | — | — | atol_rtol atol=0.02 rtol=0.02 | 无 | m1_tinyyolov3.json |
| ultraface_rfb320 | real_f16 | f16 | pass | device | PASS | 0.000889659 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（507） | m1_ultraface_rfb320.json |
| wide_deep_rec | synthetic_noncnn | f16 | pass | device | PASS | 0.000749648 | 0 | atol_rtol atol=0.02 rtol=0.02 | 有（119） | p4_noncnn_matrix.json + p4_noncnn_wide_deep_rec_evidence.json, p4_noncnn_wide_deep_rec_device_result.json |

> 注：max_ulp 为诊断指标（f16 报告中的 max_ulp 字段），**非严格 ULP 达标判定**；int8 为 bitwise_exact，无 ULP 概念。
> mosaic/candy 的 atol=0.6 为 models.json 中声明的逐模型容差（非统一 0.02），工具按声明值复核。

## 3. 历史不一致标记（int8 历史快照 vs 当前证据）

两个 int8 模型均标记 `historical_fail_superseded_by_bitwise_exact`：存在历史 fail/dry_run 快照，
但当前权威证据为逐位一致真机通过（compare.max_abs=0.0, diff_count=0）。历史快照按原样保留，
不得当作当前状态，也不与当前门禁冲突。

- **mobilenetv2_int8**
  - 历史快照 `models/reports/m1_mobilenetv2_int8_history_local_fail_ort_golden_0708.json`（source=report_file, mode=local, status=fail, generated_at=2026-12-21T09:25:48Z）
  - 历史快照 `models/reports/m1_mobilenetv2_int8.json`（source=e2e_report_file, mode=dry_run, status=fail, generated_at=2026-12-22T03:27:09Z）
  - 历史快照 `models/models.json#e2e_history_20261222`（source=models_json_history, mode=local, status=fail, generated_at=2026-12-22T02:27:17Z）
  - 当前证据 `models/reports/e2e_evidence_20261223/int8_mobilenetv2_result.json`（ok=True, timestamp=20261223_222342, compare={max_abs:0.0, diff_count:0, match:true}）
- **shufflenetv2_int8**
  - 历史快照 `models/reports/m1_shufflenetv2_int8_history_local_fail_ort_golden_0708.json`（source=report_file, mode=local, status=fail, generated_at=2026-12-21T09:25:50Z）
  - 历史快照 `models/reports/m1_shufflenetv2_int8.json`（source=e2e_report_file, mode=dry_run, status=fail, generated_at=2026-12-22T03:27:10Z）
  - 历史快照 `models/models.json#e2e_history_20261222`（source=models_json_history, mode=local, status=fail, generated_at=2026-12-22T02:27:17Z）
  - 当前证据 `models/reports/e2e_evidence_20261223/int8_shufflenetv2_result.json`（ok=True, timestamp=20261223_222102, compare={max_abs:0.0, diff_count:0, match:true}）

## 4. 性能快照 provenance 与可比性

两个 bench 快照均为 `kind=offline_aggregate_of_existing_device_reports`、`device_access=False`（离线聚合既有设备报告，非新测量）：

- `models/reports/p4_bench.json`：generated_at=2026-12-21T23:46:59Z，reports_dir=主仓 `models/reports`，15 模型。
  总量：plan_bytes(sum=8.80924e+07)；plan_node_count(sum=147889)；buffer_count(sum=49894)；buffer_bytes_sum(sum=6.09325e+09)；
  compile_ms(sum=15804.9)；instantiate_ms_sum(sum=28370.4)；graph_launch_avg_ms(sum=3253.34)；graph_core_ms(sum=31623.8)；
  run_step_elapsed_s(sum=118.212)；all_steps_elapsed_s(sum=350.116)。
- `models/reports/p4_device_bench_20261222_100852.json`：generated_at=2026-12-22T02:18:29Z，reports_dir=`/tmp/xmnpu_p4_queue_1012/reports`，同 15 模型集合。
  总量：plan_bytes(sum=8.80924e+07)；plan_node_count(sum=147889)；buffer_count(sum=49894)；buffer_bytes_sum(sum=6.09325e+09)；
  compile_ms(sum=17549.1)；instantiate_ms_sum(sum=25253)；graph_launch_avg_ms(sum=3467.16)；graph_core_ms(sum=28720.2)；
  run_step_elapsed_s(sum=106.187)；all_steps_elapsed_s(sum=367.387)。

真机队列运行记录（run 级，非 bench 聚合）：
- `models/reports/p4_device_20261222_095622.json`：run_ts=20261222_095622, status=fail, planned=15, attempted=1, passed=0, failed_ids=[mnist]（E_DEVICE_STEP_FAILED 中止）。
- `models/reports/p4_device_20261222_100852.json`：run_ts=20261222_100852, status=pass, planned=15, attempted=15, passed=15, failed_ids=[]。

**可比性判定**：`p4_bench.json` vs `p4_device_bench_20261222_100852.json` **不可直接比较**
（generated_at 不同：2026-12-21T23:46:59Z vs 2026-12-22T02:18:29Z；source reports_dir 不同：主仓 vs /tmp/xmnpu_p4_queue_1012/reports）。
> 不同 generated_at / 不同模型集合 / 不同来源报告目录的快照属于不同测量 run，不可直接比较或混用数字。

## 5. 缺口（缺失数据，明确标记，不编造/不推断）

- **strict_ulp_coverage**（gap）：所有模型 `strict_ulp_required=false`；f16 门禁为 atol/rtol，int8 门禁为 bitwise_exact。
  严格 ULP（≤2 ULP on |ref|≥1e-3）仅为诊断指标，未宣称达标（见 `notes/xmnpu-p4-ulp-audit.md`）。**atol 通过不得写成严格 ULP 达标。**
- **same_precision_device_ab**（gap）：现有性能快照均为 base 测量基线，无同精度整模型设备 A/B（优化 vs 基线）对比；
  不得把 bench 数字当作优化收益结论（见 `notes/xmnpu-p4-bench.md` 局限）。
- **ort_gpu_baseline**（gap）：ORT 基线仅 CPUExecutionProvider（`models/reports/ort_cpu_baseline.json` ort.providers_used=['CPUExecutionProvider']）；
  无 ORT GPU 基线，不可与 NPU 数字直接相除算加速比。
- **xnnl_baseline**（gap）：`models/reports` 下无 xnnl 基线报告；xnnl 路径性能未入矩阵。

## 6. 缺失/不可读文件

无：所有被引用证据文件均存在且可解析（missing_files=0）。

## 7. 限制

- 本复核为**只读**：不修改 models.json/门禁/阈值/验收口径/任何证据文件；不运行设备或重型实验。
- 计数与逐模型表完全来自仓库现有报告字段，工具不编造/不推断缺失值（缺失字段以 `—`/null 呈现并计入缺口）。
- 历史 int8 fail/dry_run 快照为历史记录，保留原样；当前 int8 通过以 bitwise_exact 权威证据为准。
- 性能数字仅反映各自 run 的 base 基线，跨 run 不可比；不构成性能回归/收益结论。
- 本笔记不宣告任何新 PASS；v1.0 验收仍以路线图 §0 口径与既有真机证据为准。

## 8. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_p4_evidence.py --json /tmp/p4_evidence.json --md /tmp/p4_evidence.md
tools/mlvenv/bin/python tools/test_xmnpu_p4_evidence.py
```

_最后更新：2026-12-26（as-of commit 1dbf705；只读复核工具与测试落地，计数 17=15 f16+2 int8、合成 5、非目标 1，device_pass 合计 22，declared 与 recomputed 一致）。_