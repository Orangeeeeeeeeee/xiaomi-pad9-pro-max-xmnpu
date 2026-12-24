# P4 离线性能基准（15 个真机 PASS 模型）

> 2026-12-24 补充：主机 ORT CPU 23 模型 f32 基线另见 `notes/xmnpu-ort-baseline.md`
> （`models/reports/ort_cpu_baseline.json`，23/23 可运行，2 个量化模型仅 reference
> golden 诊断差异）。本笔记的 f16 NPU 设备时延与 ORT CPU f32 的精度路径/执行单元/
> 搬运边界/测量方式不同，**不可直接相除计算加速比**；本文件历史数据口径不变。

> 更新时间：2026-12-22（kc-model，task-82）。数据：`models/reports/p4_bench.json`
> （schema `xmnpu.p4_bench.v1`，由 `tools/xmnpu_bench.py` 对现有 15 个 M1/extended
> device PASS 主报告 + `plan.xkg` + `device.log` 离线聚合；**不触设备、不重跑 NPU**）。

## 1. 口径

- 模型：15 个 v1 f16 真机 PASS（M1 5 + extended 10）；不含 3 个 local fail
  （`tinyyolov3` 的 Loop/NMS、两个 P8 二期 int8 模型）。
- `tile_backend`：从主报告读取，`densenet121`/`googlenet` 为 `tileir`，其余 `off`。
- `plan_bytes` / `plan_node_count` / `split_nodes`：主报告 staging/plan 记录；
  `buffer_count` / `buffer_bytes_sum`：`xmnpu_kgraph_bundle.parse_plan` 解析
  `plan.xkg` 的 `buf` 行，按 P1 逐 buffer `midaMemoryAlloc` 上界统计（**非 arena 峰值**；
  `arena_packed_bytes=null`、`allocator="per-buffer midaMemoryAlloc (no pack_arena in P1 e2e)"`）。
- host：`compile_ms` 取报告 `checks.compile.elapsed_ms`；`local_interpret_ms` 取
  `checks.local.interpret_ms`（有则记）；`guard` 取 `checks.guard.elapsed_s`（缺失记 null，
  见 JSON `host`）。
- device：从各模型 `device.log` 正则解析，时间单位 ms（非端到端墙钟）：
  `midaGraphInstantiate -> 0 exec=... (X ms)` 求和 = `instantiate_ms`；
  `LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (X ms)` 求和 = `launch_ms`（= core 的
  sync 部分）；`graph-launch nodes=N ... avg=X ms` = `device_total_ms`（单次图执行总时延）；
  多段模型 `device_core_ms = instantiate_ms + launch_ms`。
- wall：`wall_run_s` 取报告中 `steps` 的 `run` 步 `elapsed_s`（run 墙钟步，含启动/等待）；
  `wall_all_steps_s` 为该设备 session 全部 `steps`（push/run/health 等）`elapsed_s` 和。
  各段均保存 `kind="device_log_timing"` / `kind="device_step_wall"`，**不得把 core 当端到端**。
- `device_max_abs` / `device_max_ulp`：主报告 `checks.device.compare`；门禁 see `accuracy`。

## 2. 15 模型基准表（`models/reports/p4_bench.json`）

| id | tile | plan B | nodes | bufs | buf MB | compile ms | inst ms | sync ms | gl ms | wall run s | wall all s | dev max_abs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist | off | 26354 | 49 | 63 | 0.62 | 4.21 | 6.97 | 1.49 | 1.49 | 0.16 | 0.83 | 0.004853 |
| super_resolution | off | 3240726 | 6519 | 406 | 138.45 | 112.32 | 853.64 | 112.99 | 112.99 | 3.25 | 6.93 | 0.001935 |
| mobilenetv2 | off | 6862858 | 11380 | 2726 | 245.10 | 963.37 | 1747.46 | 180.48 | 180.48 | 6.92 | 18.25 | 0.040370 |
| squeezenet11 | off | 1357014 | 2176 | 938 | 92.22 | 166.34 | 273.96 | 49.27 | 49.27 | 1.48 | 4.50 | 0.019150 |
| resnet18_v2 | off | 2197441 | 3242 | 864 | 151.46 | 1325.32 | 450.78 | 56.42 | 56.42 | 2.30 | 6.79 | 0.014828 |
| densenet121 | tileir | 4357751 | 8042 | 2435 | 646.10 | 2010.11 | 1270.24 | 151.73 | 151.73 | 6.88 | 25.24 | 0.023545 |
| emotion_ferplus | off | 615429 | 937 | 376 | 39.91 | 1106.32 | 98.46 | 14.67 | 14.67 | 0.70 | 3.28 | 0.001653 |
| tinyyolov2 | off | 7086632 | 12250 | 10753 | 245.81 | 1931.96 | 2807.14 | 188.37 | 188.37 | 11.64 | 100.19 | 0.015150 |
| googlenet | tileir | 3071933 | 5283 | 2202 | 725.87 | 936.76 | 793.64 | 177.90 | 177.90 | 4.98 | 12.37 | 0.000499 |
| inceptionv1 | off | 2899232 | 5002 | 2201 | 696.90 | 961.23 | 734.69 | 175.94 | 175.94 | 4.78 | 13.08 | 0.000220 |
| ultraface_rfb320 | off | 979993 | 1882 | 628 | 84.49 | 139.98 | 230.45 | 58.47 | 58.47 | 1.35 | 5.24 | 0.000890 |
| candy | off | 10912269 | 23262 | 7255 | 1089.11 | 609.70 | 4558.65 | 670.76 | 670.76 | 19.07 | 36.00 | 0.565681 |
| mosaic | off | 10912269 | 23262 | 7255 | 1089.11 | 598.22 | 4626.04 | 670.41 | 670.41 | 18.91 | 35.60 | 1.043999 |
| shufflenetv2 | off | 2896267 | 5997 | 645 | 69.56 | 394.79 | 839.77 | 177.38 | 177.38 | 3.09 | 7.15 | 0.035399 |
| efficientnet_lite4 | off | 30676268 | 38606 | 11147 | 496.26 | 4544.23 | 9078.53 | 567.06 | 567.06 | 32.70 | 74.69 | 0.000443 |

**总计**：15/15 加载成功（`models_ok=15`）；plan 总 88,092,436 B（~84.0 MiB）；
nodes 总 147,889；bufs 总 49,894；逐 buffer sum 总 6,093,246,944 B（~5.68 GiB，
上界，非峰值）；compile 总 15,804.86 ms；inst 总 28,370.42 ms；sync 总 3,253.35 ms；
wall run 总 118.212 s；all steps 总 350.116 s。全部无缺报告、无非零 rc、无 timeout。

## 3. 解读（瓶颈与优先级）

1. **设备时延主要受图大小/内存与转换算子支配，而非模型参数量**：efficientnet_lite4 最长
   （38606 nodes、11147 bufs、inst 9.08 s、sync 567 ms、gl/device total 567 ms；run 32.7 s，
   all 74.7 s 含 staging）；candy/mosaic 同为 23262 nodes、7255 bufs、逐 buffer 上界
   1.142 GB、inst 4.56–4.63 s、sync 671 ms；tinyyolov2 有 10753 bufs、10574 输入/权重文件，
   all_steps 100.2 s 中 push 88.55 s（staging 10ms/file 级别的单一瓶颈，不是 NPU 计算）。
2. **tileir 两个模型**：googlenet 5283 nodes/inst 0.79 s/sync 178 ms/run 4.98 s；densenet121
   8042 nodes/inst 1.27 s/sync 152 ms/run 6.88 s——P2 tileir 已在线上路径（PT 0 未变），但
   本基准只记录现状，无性能回归定论。
3. **与 FSR4 参考链对比需声明不同图/IO**：`notes/xmnpu-fsr402-full-chain.md` 记录 FSR4
   64x40：plan 1.09 MB/buffer sum 48.78→arena 8.28 MB/设备 1.9–4.0 s；960x544：
   27369 nodes/plan 18.79–22.01 MB/buffer sum→arena 512 MB/设备 88.3 s；1080p 仅
   compile-only 128,698 nodes/plan 116.5 MB/逐 buffer 84.1 MB+kept 1.96 GB/62 段/24.7 s。
   该链有多段/arena，本表 15 模型是 P1 逐 buffer 分配且非 FSR4 对比基线；**不能直接做
   v1 性能倍数结论**。FSR4 续接时应复用同一 `parse_device_log` + `plan_memory` 口径。
4. 风险/优化候选（非本轮实施）：逐 buffer 分配上界在 candy/mosaic/googlenet/inception 上
   ~0.7–1.14 GB，P3 arena 复用最可能降内存；tinyyolov2/densenet 的 in-list push/session
   是端到端瓶颈；efficientnet/candy/mosaic 的 instantiate+block 时间是算子/分块优化对象。

## 4. 设备执行计划（不执行）

`tools/xmnpu_bench.py --device-plan` 只输出 argv/JSON（`executed=false, device_access=false`），
不调用 `subprocess`/adb。例：`tools/mlvenv/bin/python tools/xmnpu_bench.py --device-plan
--models mnist,densenet121 --work-root /tmp/xmnpu_p4_bench` 输出 E2E 命令：
`--models <id> --device --allow-extended-device --tile-backend <report.tile_backend or off>
--work-root ... --report-dir ... --timeout 150`。**实际真机必须另由 lead 放行冻结队列/
`.devlock`/健康检查；本任务零设备访问**。

task-84 新增的 `tools/xmnpu_p4_queue.py` 在 `build_device_plan` 之上包一层只读 dry-run 与
（放行后）串行真机队列：固定 15 个冻结 plan sha/bytes/tile_backend 校验、fresh local-only
preflight、guard/staging、`.devlock`/timeout/health/快照、失败即停、结果写
`p4_device_<ts>.json` + `p4_device_bench_<ts>.json`（不覆盖 `m1_*.json`）。`--include-int8`
仅在两个 int8 报告 local PASS + guard/preflight + `ReferenceEvaluator` golden 就绪后才允许；
默认 `--opt` 的新优化/`conv_affine` plan 不混入本基准（另令对比，不覆盖主报告）。
详见 `notes/xmnpu-p4-device-queue.md`。

## 5. 复现与测试

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_bench.py --reports-dir models/reports \
  --out models/reports/p4_bench.json --print-table
tools/mlvenv/bin/python tools/test_xmnpu_bench.py        # 6/6 PASS
tools/mlvenv/bin/python tools/test_xmnpu_p4_queue.py     # 13/13 PASS（fake health/runner）
tools/mlvenv/bin/python tools/test_xmnpu_robustness.py   # 23/23 PASS（08:37 修正 p1_requires_f16 夹具：用 valid_add 验证 non-quant P1 f32 仍 E_DTYPE；dyn 是 arity-invalid Add，现先报 E_GRAPH）
```

`test_xmnpu_bench.py` 覆盖：多段 device.log 解析、失败段 rc/missing、合成报告聚合、
缺报告退出 1 且无 traceback、`--device-plan` 不创建 work-root/不执行、CLI 写 manifest。

## 6. 局限

- 离线读取历史主报告，**未重编/未重跑真机**；各模型 plan 生成时间/工具版本不同
  （主报告 `generated_at` 见原 JSON），跨模型比较须注意。
- `compile_ms` 依赖报告的 compile 统计；`guard_ms` 有些历史报告未记录为 null。
- plan buffer sum 是 PM 逐 buffer 分配上界，不含 arena 打包/复用；`arena_packed_bytes=null`。
- 无真机 A/B、无 P2 性能回归、无 FSR4 1080p 全链；设备当前无操作（本任务未触设备）。

## 7. P4 base-15 真机队列实际耗时与 B 版基准（2026-12-22 10:08:52–10:18:29）

> 本节更新 §6 的“未真机”状态：lead 10:05 GO 后，冻结队列 `p4_device` 15/15 PASS
> （report `models/reports/p4_device_20261222_100852.json`；bench `models/reports/p4_device_bench_20261222_100852.json`，
> schema `xmnpu.p4_device_bench.v1`）。主报告 `m1_*` 未被覆盖；离线 `p4_bench.json` 保留作为
> 历史/模型产物大小参考，**当前真机性能实测以本 §7 的 `p4_device_bench` 为准**。

- 运行条件：冻结快照 `/tmp/xmnpu_p4_freeze_1012/snapshot.json`（475 文件，sha `e27e5145cd6ecac0`），
  per-model fresh local preflight + `--allow-waiver` + staging/plan sha 断言，设备端 `.devlock`+`timeout 150`+单次；
  health 全 OK（boot_id 连续）、无 fault、Launch/Stream/DeviceSync=0、32 路快照检查不变；总 wall（queue steps）367.387s。
- 汇总（bench JSON `summary`）：models_ok 15/15，plan_bytes **88,092,436**，nodes **147,889**，
  buffers 49,894 / buffer_bytes_sum 6,093,246,944，compile_ms **17,549.08**，
  local_interpret_ms 27,340.379，push_steps_elapsed_s 261.200，device_core_ms **28,720.175**，
  run_step_elapsed_s **106.187**，all_steps_elapsed_s **367.387**；device max_abs 最大 1.0439987（mosaic，声明容差内）。
- per-model 真机耗时（all_steps_elapsed_s，总步骤含 push/preflight/device；core/instantiate/sync 明细见 JSON
  `models[]`）：efficientnet_lite4 83.054（graph_core 8,867.779ms）、tinyyolov2 110.893（2,824.49ms）、
  mosaic 35.272（4,863.628ms）、candy 34.634（4,754.554ms）、densenet121 26.271（tileir）、
  mobilenetv2 18.02（1,846.392ms）、googlenet 11.811（tileir）、inceptionv1 12.26、super_resolution 7.42、
  shufflenetv2 7.17、resnet18_v2 6.73、ultraface_rfb320 5.33、squeezenet11 4.24、
  emotion_ferplus 3.55、mnist 0.71；`graph_launch_avg_ms` 最高 candy 722.814 / mosaic 721.008 /
  efficientnet 615.779（对应 8/13 段 graph 平均）；`sync_ms_sum` 总 3,467.153、`instantiate_ms_sum` 总 25,253.022。
- **P3 对照基线**：后续 `task-88` 的 base/opt/memplan/conv_affine/autosplit 对照应引用本队列的
  base 报告与 plan/ELF，不得覆盖 `models/reports/m1_*` 与 `p4_device_*`；新对照报告写独立目录/前缀。
- 复现：
  ```bash
  # 只读复核离线字段（不触设备）
  tools/mlvenv/bin/python -c "import json;d=json.load(open('models/reports/p4_device_bench_20261222_100852.json'));print(d['summary'])"
  ```
- **局限**：仍无 P2 优化 A/B（本队列是 base 真机耗时基线，非优化收益结论）；真机时间含 adb push/初始化开销；
  sync/instantiate 从 device.log 分段解析；跨模型差异含图规模与 tileir/off 差异，不能直接等同 kernel 性能回归。
