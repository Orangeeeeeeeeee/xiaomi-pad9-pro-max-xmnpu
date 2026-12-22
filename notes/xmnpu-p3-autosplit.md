# P3 大图自动分段（`--split-nodes` 自动推导）与 runner 限制

> task-86 第 2 项（owner kc-p3）· P3 阶段 · 本地/离线完成，**未触设备**
> 关联：`notes/xmnpu-p3-fusion.md`、`notes/xmnpu-p3-memory.md`、`notes/xmnpu-runner.md`、`notes/xmnpu-p3-passes.md`
> 实现：`tools/xmnpu_compile.py`（`compute_plan_segmentation`、`compile_model(split_nodes=…, segment_report=…)`、
> CLI `--split-nodes` / `--segment-report`，最小 hunk；计划文本不改写，**不改变小模型 plan sha**）

## 1. 目标与背景

现有 runner 单次 instantiate 的实测限制（见 `notes/xmnpu-runner.md` / `tools/npu/src/xmnpu_kgraph_run.cpp` 参数解析）：
- 单次 plan 实例化节点上限 **7081**（超过会失败）；
- 单次 xparam/argv 预计字节上限 **1,622,452 B**（`parse_param` payload + 16 B 描述符）；
- 现有手工规避是 runner 的 `--split-nodes N` 按节点窗口顺序执行同一份 plan；大图（如 efficientnet_lite4 38,606 nodes、
  13.26 MB 预计 arg-bytes）手工换算段大小容易出错且 `--no-inspect` 容易被忘记。

目标：在 `xmnpu_compile` / 图编译结果层**自动按节点数与 arg-byte 预算推导安全段大小**，给出可直接复制到设备命令的
`--split-nodes N --no-inspect`；小图保持 `triggered=false`（空 `runner_args`），**不改写 plan 文本**、不改变默认行为/plan sha；
显式 `--split-nodes N` 仍可强制分段（`0` 关闭自动分段）。

## 2. 设计与 API

`tools/xmnpu_compile.py`：

```python
compute_plan_segmentation(plan, *, split_nodes=None, node_threshold=4096,
                          segment_nodes=3000, arg_bytes_limit=1622452,
                          safe_arg_bytes=1400000, force=False) -> dict
```

常量（`tools/xmnpu_compile.py:51-57`）：
- `PLAN_SPLIT_NODE_THRESHOLD = 4096`：plan 节点数 **超过** 该值自动触发；
- `PLAN_SPLIT_SEGMENT_NODES = 3000`：自动触发时的默认段大小；
- `PLAN_SINGLE_INSTANTIATE_MAX_NODES = 7081`、`PLAN_SINGLE_INSTANTIATE_MAX_ARGBYTES = 1622452`：runner 实测单次上限；
- `PLAN_SEGMENT_SAFE_ARGBYTES = 1400000`：自动分段预算（较实测上限留余量）；显式 `--split-nodes N` 使用实测上限预算。

算法：
1. `summarize_plan_for_segmentation(plan_text)` 统计 `plan_nodes / plan_edges / plan_bufs / plan_subbufs / plan_buf_bytes /
   plan_arg_bytes_est / max_node_arg_bytes_est / node_arg_bytes[]`（`_plan_node_arg_bytes` 按 runner `parse_param` 语义估算：
   `u32=4`；`u64/ptr/va=8`；`raw/va5=len(hex)/2`；`tma=64`；均加 16 B 描述符；仅估算、不拒绝 plan）。
2. 触发条件：`split_nodes is None` 时，`plan_nodes > node_threshold` **或** `plan_arg_bytes_est > arg_bytes_limit`；
   自动段大小初始 3000；`split_nodes=0` 禁用（若超限则记入 `issues`）；显式 `N>0` 强制触发。
3. 预算收敛：对均匀窗口（`start=0,k,2k,…`）计算最大窗口 arg-bytes；若超过预算（自动 1,400,000 / 显式 1,622,452），
   迭代缩减有效段大小直到每段窗口都在预算内；请求的 `N` 超过节点上限 7081 时先 clamps 到 7081；并记录 `notes`。
4. 输出 `schema="xmnpu.segmentation.v1"` 报告：
   `plan_nodes/plan_edges/plan_bufs/plan_subbufs/plan_buf_bytes/plan_arg_bytes_est/max_node_arg_bytes_est/
   node_threshold/arg_bytes_limit/observed_single_instantiate_limits / triggered / reason / disabled /
   requested_split_nodes / split_nodes / clamped / segment_count / segments[{index,start,end,nodes,arg_bytes_est}] /
   max_segment_nodes / max_segment_arg_bytes_est / runner_args / runner_command / issues / notes / ok`。
5. 不改写 plan：runner 用同一份 plan 按 `--split-nodes N` 分段执行；`runner_command` 给出
   `xmnpu_kgraph_run --plan plan.xkg --elf-dir elfs --split-nodes N --no-inspect [--in-file ... --out-file ...]`。

集成：
- `compile_model(..., split_nodes=None, segment_report=None)`：`CompileResult.segmentation` 总是填充；
  `report["segmentation"]` 仅在 `triggered` 或指定 `segment_report` 时写入（**不改变小模型默认 report**）；
  `triggered && out_dir && emit_plan` 时另写 `<out>/segmentation.json` 并在 report 中记录 `file`；
  `--segment-report FILE` 可强制把报告写到文件（即使未触发，便于 P4 设备队列脚本消费）。
- CLI（`tools/xmnpu_compile.py --help`）：
  `--split-nodes N`（>4096 自动 3000 节点/段并输出 runner 参数；显式 N 强制该段大小；0 关闭自动分段）、
  `--segment-report FILE`。默认（不传）不改变任何现有输出与 plan sha。

## 3. 15 个 M1 模型自动分段实测

数据：`/tmp/kc_p3_run/survey_autosplit.json`（`compile_model(default_batch=1, precision="f16", tile_backend=模型冻结值)`
+ `emit_ir=False, emit_plan=False`，纯 host；densenet121/googlenet 用 frozen `tileir`，其余 `off`）。

| 模型 | tile_backend | plan bytes | plan nodes | arg-bytes est | 触发 | split_nodes | 段数 | 最大段 arg-bytes | ok |
|---|---|---|---|---|---|---|---|---|---|
| candy | off | 10912269 | 23262 | 6881728 | yes | 3000 | 8 | 902816 | True |
| densenet121 | tileir | 4357751 | 8042 | 2509376 | yes | 3000 | 3 | 934896 | True |
| efficientnet_lite4 | off | 30676268 | 38606 | 13261688 | yes | 3000 | 13 | 1247312 | True |
| emotion_ferplus | off | 615429 | 937 | 328100 | no | 0 | 1 | 328100 | True |
| googlenet | tileir | 3071933 | 5283 | 1643644 | yes | 3000 | 2 | 923144 | True |
| inceptionv1 | off | 2899232 | 5002 | 1556216 | yes（nodes>4096） | 3000 | 2 | 923144 | True |
| mnist | off | 26354 | 49 | 15564 | no | 0 | 1 | 15564 | True |
| mobilenetv2 | off | 6862858 | 11380 | 4033156 | yes | 3000 | 4 | 1184592 | True |
| mosaic | off | 10912269 | 23262 | 6881728 | yes | 3000 | 8 | 902816 | True |
| resnet18_v2 | off | 2197441 | 3242 | 1071816 | no | 0 | 1 | 1071816 | True |
| shufflenetv2 | off | 2896267 | 5997 | 1845220 | yes | 3000 | 2 | 923592 | True |
| squeezenet11 | off | 1357014 | 2176 | 676860 | no | 0 | 1 | 676860 | True |
| super_resolution | off | 3240726 | 6519 | 1997812 | yes | 3000 | 3 | 924696 | True |
| tinyyolov2 | off | 7086632 | 12250 | 4049384 | yes | 3000 | 5 | 1275352 | True |
| ultraface_rfb320 | off | 979993 | 1882 | 607076 | no | 0 | 1 | 607076 | True |

- **15/15** 编译 `status=ok`，`segmentation.ok=True`，无 `issues`；**10 个模型**自动触发分段（candy、densenet121、
  efficientnet_lite4、googlenet、inceptionv1、mobilenetv2、mosaic、shufflenetv2、super_resolution、tinyyolov2），
  5 个小模型不触发（emotion_ferplus、mnist、resnet18_v2、squeezenet11、ultraface_rfb320）。
- 自动段大小均为 3000（无模型需要进一步缩减）；所有段的最大 arg-bytes 均 ≤ 1,247,312 B（< SAFE 1,400,000 B），
  最大段节点 ≤ 3000（< 7081）；`runner_args = ["--split-nodes","3000","--no-inspect"]`。
- 显式/边界测试（`seg_mnist*.json`）：mnist 49 nodes/15564 B 自动不触发；显式 `--split-nodes 4` → 13 段、
  `max_segment_nodes=4`、`max_segment_arg_bytes_est=1592`；`--split-nodes 0` 关闭（超限则 issues 提示）；
  `--split-nodes 7000` 对 super_resolution 等按节点上限/预算收敛（见 `test_xmnpu_compile.py` 中
  `test_plan_segmentation_*` 若干用例，28/28 PASS）。

## 4. 与设备/其他工具的关系

- runner 侧语义未改：`--split-nodes N --no-inspect` 是 `xmnpu_kgraph_run` 现有参数；本 pass 只自动推导 N 并生成报告。
- 与 kc-model task-84 的设备队列脚本对接：编译报告里的 `report["segmentation"]["runner_args"]` / `runner_command`
  可直接复制；`--segment-report FILE` 便于离线归档。
- **未触设备**：本次没有 adb/su/真机执行；设备端验证需在 lead 放行窗口内、持 `.devlock` + `timeout` 下按
  `notes/xmnpu-runner.md` 的 runner 命令执行（先 `--bundle-dir` 导出并跑本地 preflight/guard）。
- 与 kc-ir task-83（int8/f32 precision 通路）已协调：segmentation hunk 已按其确认落盘；kc-ir 复核 int8 路径后
  再回归 `--precision f16/f32/int8` × `--split-nodes` 组合（当前仓库 `tools/xmnpu_onnx_int8.py` 尚未落盘）。

## 5. 局限与后续

- 预算估算基于 runner `parse_param` 的静态字节模型（`tma=64` 等常量）与实测单次上限；若 runner 改动参数编码，
  需同步 `_plan_node_arg_bytes` 与上限常量。
- 段切分只按**均匀节点窗口**（与 runner `--split-nodes` 语义一致），不做按 buffer 生命周期/内存峰值的分区优化；
  节点窗口之间依赖的 buffer 仍由 plan 顶层常驻（memplan 可配合降低常驻内存）。
- 未在真机上验证多段执行结果；本批仅本地静态/编译验证 + 既有 local golden 回归（分段不改变 plan/输出）。
- 自动触发阈值（4096 nodes / 1,622,452 B）为保守值，后续可按设备实测调整（常量集中在 `xmnpu_compile.py:51-57`）。

## 6. 测试与回归

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_p3_autosplit.py` | **16/16 PASS**（5.8s；`unittest`：小图不触发、4096/4097 边界、arg-bytes 触发与段收缩、显式 split 强制/clamp、`split_nodes=0` 禁用、单节点超限 issues、`summarize_plan`/arg-bytes 估算、compiled dict 输入、CLI/`--segment-report`、bundle+preflight） |
| `tools/test_xmnpu_compile.py` | 28/28 PASS（默认行为/CLI/precision/tileir 回归） |
| `tools/test_xmnpu_memplan.py` | 20/20 PASS |
| `tools/test_xmnpu_passes.py` | 24/24 PASS |
| `tools/test_xmnpu_p3_compare.py` | 10/10 PASS |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS |
| `tools/test_xmnpu_guard.py` | 119/119 PASS |
| `tools/test_xmnpu_preflight.py` | 35/35 PASS |
| `tools/test_xmnpu_lowering.py` | 99/99 PASS |
| `tools/test_xmnpu_ir.py` | 34/34 PASS |

注：`segmentation` 不影响默认 plan sha——`test_xmnpu_compile.py` 中对 mnist 等默认编译的 sha 断言、以及
`test_xmnpu_p3_compare.py` 的冻结 base sha（6 模型）全部通过。

## 7. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python

# 15 模型自动分段扫描（host-only；临时脚本 /tmp/kc_p3_run/survey_autosplit.py 调 compile_model 收集 r.segmentation，
#  数据 /tmp/kc_p3_run/survey_autosplit.json）
# 直接编译单模型并写分段报告：
$PY tools/xmnpu_compile.py models/prepared/efficientnet_lite4.onnx --precision f16 \
  --out /tmp/xmnpu_seg_eff --segment-report /tmp/xmnpu_seg_eff_seg.json --json
# 显式强制/关闭：
$PY tools/xmnpu_compile.py models/prepared/mnist.onnx --precision f16 --split-nodes 4 --json
$PY tools/xmnpu_compile.py models/prepared/efficientnet_lite4.onnx --precision f16 --split-nodes 0 --json

# 单测
$PY tools/test_xmnpu_p3_autosplit.py
$PY tools/test_xmnpu_compile.py
```

*最终更新：2026-12-22（kc-p3）*
