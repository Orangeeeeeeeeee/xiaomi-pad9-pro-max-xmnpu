# P4 设备门禁 15 f16 模型复跑（2026-12-28，main `260e716`）

## 概览

- **运行时间**：2026-12-28 16:20:04–16:30:22（Asia/Shanghai）。
- **基线代码**：main `260e716`（作业启动时 `head=260e716`；本轮未改图编译器/guard/preflight/设备端文件）。
- **设备/锁**：`192.168.233.158:5555`（yingtian / M367FC），`/data/local/tmp/fsr4_npu/.devlock`；队列脚本按既有流程**单窗口自动持锁**。
- **入口**：后台作业 `bash-61f6eefcc20d4ff0`（`tools/xmnpu_p4_queue.py --device --timeout 150`）。
- **结果**：`status=pass`、`ok=True`、`executed=True`、`QUEUE_EXIT=0`；**15/15 模型 device pass，全部 `fail=0`**；M1 五模型（mnist / super_resolution / mobilenetv2 / squeezenet11 / resnet18_v2）全部 PASS。

## 证据文件

- 运行报告：`artifacts/xmnpu/qa/device_rerun_20261228/p4_device_20261228_162004.json`
  - SHA-256：`7050da8f744774ae4ebeaa3180e34284b0bf89ae76f4b8f0587e9a996f863d6c`
- 基准报告：`artifacts/xmnpu/qa/device_rerun_20261228/p4_device_bench_20261228_162004.json`
  - SHA-256：`17cab5418ec22ebc7c21aea360d9b2c4d6857a4684640aa2d00bf1abd12b4ea6`
- 原始 scratch（同一轮产物）：`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_device_queue_20261228/{run,reports}`。
- `artifacts/` 被仓库 `.gitignore` 忽略（未提交）；本笔记提交；后续集成轮可将摘要同步到验收/SDK 文档。

## 逐模型结果

| 模型 | plan sha（前缀） | max_abs | fail |
|---|---|---|---|
| mnist | `5c650c473905` | 0.004852652549743652 | 0 |
| super_resolution | `baa804278ab7` | 0.0019354820251464844 | 0 |
| mobilenetv2 | `04a6102f86d8` | 0.04036998748779297 | 0 |
| squeezenet11 | `8629fa11a099` | 0.0191495418548584 | 0 |
| resnet18_v2 | `1c7db427d821` | 0.014827728271484375 | 0 |
| densenet121 | `74a6edaf405d` | 0.023545265197753906 | 0 |
| emotion_ferplus | `feb347374a09` | 0.001653030514717102 | 0 |
| tinyyolov2 | `ba3db60e8170` | 0.015150070190429688 | 0 |
| googlenet | `b89729e87660` | 0.0004986226558685303 | 0 |
| inceptionv1 | `9238118531d4` | 0.00021956861019134521 | 0 |
| ultraface_rfb320 | `cfb7fb4fdb1c` | 0.0008896589279174805 | 0 |
| candy | `b17438ef52bb` | 0.5656814575195312 | 0 |
| mosaic | `d47526afd83c` | 1.0439987182617188 | 0 |
| shufflenetv2 | `dca6d03becca` | 0.03539896011352539 | 0 |
| efficientnet_lite4 | `38d3cee17c5f` | 0.0004433169960975647 | 0 |

`candy` / `mosaic` 误差超过 0.5/1.0，但属于当前 Path C 验收口径中已声明 atol 特例；其余模型均 ≤0.0404。**这台 15 f16 模型复跑不等于严格 ≤2 ULP 通过**（严格 ULP 诊断仍为 Fail，见 `notes/xmnpu-p4-ulp-fix.md` 与验收口径）。

## 基准/资源摘要（bench JSON）

- `models_loaded=15`、`models_ok=15`、`status_counts.device_pass=15`、`tile_backend_reported=15`。
- plan 大小：sum `88,092,436 B`（median 3,071,933 / max 30,676,268 B）；plan 节点数 sum `147,889`（median 5,997 / max 38,606）。
- 编译耗时 sum `18,927.31 ms`（median 1,059.76 / max 5,231.62 ms）；实例化 sum `25,911.273 ms`；详见 bench JSON。
- 运行前 15 个 plan 均在本次作业中重新编译/执行，未复用旧设备缓存；使用当前 main 的既有 guard/preflight 与 runner 路径。

## 范围与限制

1. **仅 15 个 f16 注册模型**；不含 int8（2 模型）、5 个合成/非常规 smoke 模型，以及非目标 tinyyolov3。
2. **运行的是 main `260e716`**，不包含当时尚未合入的 host-only 分支（Q16 maxmin、Q17 softmax-axis2、P2 rowfallback/audit 等）；这些分支的设备语义/影响需在集成后另行盘点和验证。
3. **未改 guard/preflight/waiver/阈值/默认行为/设备端文件/内核/ELF**；队列脚本按既定 `.devlock` 单窗口执行，未绕过持锁/超时/健康检查。
4. 本笔记为证据归档；验收/SDK 同步与计数校准留在后续集成轮（`sdk/xmnpu/notes` 镜像尚未同步本文件）。
