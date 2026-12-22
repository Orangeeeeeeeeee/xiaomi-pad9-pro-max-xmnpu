# xmnpu M1 端到端验证框架（P1 smoke / task-42；完成：15/18 真机 PASS，M1 gate 5/5；P4 base-15 队列 15/15 PASS）

> 更新时间：2026-12-22 10:36（kc-model）。**最新结论（P4 base-15 队列 10:08:52–10:18:29 15/15 PASS；`googlenet` tileir `b89729e8…`、`densenet121` tileir `74a6edaf…`；M1 gate 5/5；15 v1 f16 全部真机 PASS；两 int8 = P1-d semantic local PASS; compile/device pending (E_INT8_COMPILE_NOTIMPL)；tinyyolov3 非目标 local fail；无未解决 device fail）**——详见 §16。
> - P4 报告：`models/reports/p4_device_20261222_100852.json`、`p4_device_bench_20261222_100852.json`；快照 475 文件 sha `e27e5145cd6ecac0`，32 次快照检查不变、health OK、0 fail/timeout/fault；未覆盖 `m1_*` 主报告；`models/models.json` 10:30 同步 15 e2e（含 tileir tile_elf）+ int8 p1d 字段与计数（device_pass 15 / p1d_pending_compile 2 / local_fail 1）。P4 队列未见异常；两次启动前错误（废弃 `--device` argv、过宽快照含 `xmnpu_p2_probes.py`）已修且现场保留（见 `xmnpu-p4-device-queue.md` §7）。
>
> **历史快照（2026-12-22 04:16，保留；googlenet/densenet 旧 plan 已被 tileir 取代）**：
>
> **历史结论（队列 0301 全部完成 + densenet121 Phase1 04:11 新 plan `0ab231787ced` 真机 PASS；15/18 注册模型真机 PASS；15 个 v1 f16 目标全过，M1 gate 5/5；无未解决 device fail）**：
> - **M1 gate 5/5**：`mnist` `5c650c47`、`super_resolution` `baa80427`（新 split 3 段）、`mobilenetv2` `04a6102f`（auto-split 4 段）、`squeezenet11` `8629fa11`、`resnet18_v2` `1c7db427`；历史 fail/旧 PASS 证据全部保留。
> - **队列 0301 最终 10 模型全部 device PASS**（均 lead 放行、冻结快照、fresh local+preflight `--allow-waiver`、`.devlock`+timeout+单次+前后 health/snapshot OK）：`densenet121` `0ab231787ced`（Phase1 tile_pointwise；04:11 复验 PASS，3 段/in-list 671/31.94s；旧 `1972129a` history 保留）、`tinyyolov2` `ba3db60e`（5 段+in-list 3573 行/213KB，109.23s）、`emotion_ferplus` `feb34737`、`googlenet` `0fd768a7`（LRN 向量化后 2 段，0.0004986/6/0，16.05s）、`inceptionv1` `92381185`（5002/2 段，0.0002196/5/0，17.54s）、`ultraface_rfb320` `cfb7fb4f`（双输出 .000890/507/0）、`candy` `b17438ef`（8 段/in-list 652，.565681/20744/0，atol .6）、`mosaic` `d47526af`（8 段/in-list 652，**1.043999**/21517/**0**，按 lead candy/mosaic 容差裁决 atol .6/rtol .02 通过，非缺陷）、`shufflenetv2` `dca6d03b`（5997/2 段，.035399/921/0）、`efficientnet_lite4` `38d3cee1`（38606/13 段/in-list 1682，30.68MB，.0004433/20/0，93.89s）。
> - **18 主报告**：**device/pass 15**（M1 5 + densenet121/tinyyolov2/emotion_ferplus/googlenet/inceptionv1/ultraface_rfb320/candy/mosaic/shufflenetv2/efficientnet_lite4）；**local/fail 3**（`tinyyolov3` v1 非目标、`mobilenetv2_int8`/`shufflenetv2_int8` P1 二期；均无 plan）；blocked 0。
> - **框架改动沉淀**：自动 `--split-nodes 3000 --no-inspect`（>4096 nodes，mobilenetv2 rc139 修复）；`--in-list inlist.txt`（>32768B 或 >512 项，tinyyolov2 E2BIG 修复；runner 端 `--in-list` 支持）；NaN/Inf 聚合与 undefined ULP 字段；wrapper 快照策略 `SNAPSHOT_IGNORE` + 记录 `plan_dependencies`，对未 import 的 `tools/xmnpu_tilegen.py`/`tools/test_xmnpu_tilegen.py` 与 `notes/` 仅 record-only，运行时依赖严格不变即停；设备测试均单次队列、失败停不重试、前后 health/boot_id 检查。测试 `tools/test_xmnpu_e2e_model.py` 27/27 PASS。
> - **状态/后续**：`models/reports/m1_*.json`、`models/models.json`（新增 e2e/e2e_summary，保留 P0 tolerance/oracle/golden）、`notes/xmnpu-m1-report.md`、`notes/xmnpu-model-catalog.md` 已同步；旧 fail/plan/history 全部保留。Phase1（kc-asm task-74）已完成并登记（kc-guard 04:02 `tile_pointwise_f32.elf` sha `192de77f…`），04:11 densenet121 新 plan `0ab231787ced5737` 经 fresh local+preflight `--allow-waiver` + 单次真机复验 PASS（3 段 split=3000、in-list 671、timeout 120、elapsed 31.94s、device max_abs .023545/ULP10554/fail0、rc0/无 fault/sync 全 0、573 文件快照严格不变）；设备自此空闲，P2 探针（kc-elem task-75）/后续集成待 lead 排窗口；本代理不改生产 tools、不触设备、无 git 提交。
>
> **历史快照（2026-12-22 01:30，保留）**：
> - **M1 5/5 真机证据达标（lead 01:18 确认）**：`mnist` `5c650c473905…`（01:16 PASS，49 nodes 单图，max_abs=0.00485265/ULP10/fail0，timeout60）；`super_resolution` `baa804278ab7…`（16:04 旧单图真机 PASS，max_abs=0.001935482/fail0；新 split 路径待 kc-ir 定位 tinyyolov2 后重验）；`resnet18_v2` `1c7db427d821…`（00:38 PASS，max_abs=0.014827728/ULP458/fail0，单图）；`squeezenet11` `8629fa11a099…`（00:38 PASS，max_abs=0.01914954/ULP121/fail0，单图）；`mobilenetv2` `04a6102f86d8…`（00:55 PASS，max_abs=0.040369987/ULP15115/fail0，自动 split 4 段，elapsed 24.337s）。
> - **扩展真机 PASS**：`densenet121` `1972129af7f5…`（01:01 PASS，max_abs=0.023545265/ULP10554/fail0，split 3 段）、`emotion_ferplus` `feb347374a09…`（01:16 PASS，max_abs=0.00165303/ULP46/fail0，937 nodes 单图，timeout90）。
> - **tinyyolov2 阻断**：`25dc00342b1e…`（9916 nodes，split 3000/in-list）01:09 仅第一段执行 → `StreamSync=10/DeviceSync=10`（3807.640ms）→ rc8 FAIL；无 fault、无输出、设备健康无重启；队列已停，kc-ir/kc-conv2 离线分析中，勿重试/上机。
> - **修复与测试**：自动 split（>4096 nodes 加 `--split-nodes 3000 --no-inspect`）解决 mobilenetv2 SIGSEGV；`--in-list inlist.txt`（>32768B 或 >512 项）解决 tinyyolov2 E2BIG；`tools/test_xmnpu_e2e_model.py` **27/27 PASS**；375 文件快照 before/at-device/after 一致；`xmnpu_e2e_model.py` sha `1b7238837978a135…`，`test_xmnpu_e2e_model.py` sha `378124906b891045…`，`lowering.py` sha `62c3409b…`（00:58:50 冻结）。
> - **18 模型主报告（01:30）**：device/pass 6（mnist、mobilenetv2、squeezenet11、resnet18_v2、densenet121、emotion_ferplus）；local/pass 6（super_resolution、googlenet、ultraface_rfb320、shufflenetv2、candy、mosaic）；device/fail 1（tinyyolov2）；local/blocked 2（inceptionv1 LRN、efficientnet_lite4 Transpose）；local/fail 3（tinyyolov3、mobilenetv2_int8、shufflenetv2_int8，非 v1 诊断/P1 二期）。
> - **googlenet 主报告刷新（01:23）**：local PASS `efade60954c94e47…`（3,007,837 B、5283 nodes、split=3000、in_file_count=282、max_abs=0.0004986/ULP6/fail0、guard 0/698）；独立复跑一致；标注 `waiting_device=true/device_status=waiting_device`；旧 blocked 报告存 `m1_googlenet_history_blocked_1725.json`。
> - 设备操作均 lead 放行、单次、持 `.devlock` + 远端 timeout、失败停队列不重试、前后健康检查（boot_id `26dedf3e…` 连续）；本代理未改生产 lowering/convgen/guard/compile/GC，无 git 提交。
>
> **历史快照（2026-12-22 00:47，保留；详见 §10–§11）**：范围：`tools/xmnpu_e2e_model.py`、`tools/test_xmnpu_e2e_model.py`、
> `models/reports/m1_<id>.json`、`models/models.json`、`notes/xmnpu-v1-spec.md`（§2 容差声明）、
> `notes/xmnpu-m1-report.md`（验收证据汇总）、本文件。
> **最新结论（00:47，覆盖下方历史段落，详见 §10–§11）**：
> - 测试 **25/25 PASS**（00:46，kc-ir 容差方案 A 迁移 + NaN 聚合补丁后）；框架 18 模型注册表/本地闭环保持。
> - 队列 0036（全量 width_pad 后 8 模型新 plan 冻结，375 文件快照不变）：
>   ① `squeezenet11` `8629fa11…` **真机 PASS**（max_abs=0.01914954、ULP 121、fail 0，rc0/无 fault/健康 OK）；本地 0.0152433/guard 0/586；
>   ② `resnet18_v2` `1c7db427…` **真机 PASS**（max_abs=0.01482773、ULP 458、fail 0，rc0/无 fault/健康 OK）；本地 guard 0/608；
>   ③ `mobilenetv2` `04a6102f…` 本地 PASS（0.0423231/fail0/guard 0/608/staging ok）但设备 **runner SIGSEGV rc=139（SAFETY_STOP，非数值）**：
>      health before/pre/after OK（boot_id 不变、无重启），stdout 停在 `instantiate: graph nodes=11380 (segment 0..11379)`，stderr
>      `Fatal signal 11 (SEGV_MAPERR), fault addr 0x48`；未 sync、无输出。队列停止：densenet121/tinyyolov2/emotion_ferplus/mnist/super_resolution 未跑。
> - 根因线索：已知 `midaGraphInstantiate` 单图上限（`notes/xmnpu-fsr402-fast.md` §9.1：7081 节点 OK/7082 FAIL，最稳 ≤3000 节点，`--split-nodes` 可分片）；
>   mobile kgraph 11380 节点且 E2E runner 当前未传 `--split-nodes`。待 lead/kc-conv2/kc-ir 决定自动分片/减节点/队列调整；本代理不改 tools、不重试设备。
> - squeezenet11 根因待确认：kc-ir 指出仅剩 4 个未 width_pad 的直接 stock conv（conv15/18/21/24：H=W=13,K3,p1,OW=13,C48/OC192 与 C64/OC256）；
>   离线 0x55 字节启发式显示首个全 NaN buffer 在 conv25/relu25（conv0–24 仍含有限值字节）；等待 kc-conv2/kc-ir 修复（或获准单节点探针），设备冻结。
> - 18 模型状态：M1 local PASS 5/5（resnet/squeeze/mobile plan 更新），device PASS = mnist(旧plan)/super_resolution/resnet18_v2，squeeze FAIL；
>   扩展 pass 报告 +candy/mosaic（共 8？以 `models/reports/m1_*.json` 为准），blocked 3（googlenet/inceptionv1 LRN、efficientnet_lite4 Transpose），
>   非 v1 fail 3（tinyyolov3 Loop、两 int8）；不触设备、staging 不放松、未改生产 lowering/guard/convgen、未 git 提交。
>
> **历史快照（23:28，覆盖下方 21:56/22:41 段落）**：
> - 框架已扩展到 **18 模型注册表**（5 个 M1 + 13 个扩展；本地测试 **23/23 PASS**），支持 f16 默认容差、
>   `mobilenetv2` 声明容差 0.05/0.02、精确逐位输出与 `output_overrides`、扩展模型真机显式门禁
>   `--allow-extended-device`、`--list-models` / `--models all|m1|extended`。
> - **本地 10/18 PASS**（21:32 `PYTHONHASHSEED=0` local-only 批跑 + 3 个早先 PASS）：M1 5 模型
>   `mnist`/`super_resolution`/`mobilenetv2`/`squeezenet11`/`resnet18_v2` + `densenet121`/`emotion_ferplus`/`tinyyolov2`/
>   `ultraface_rfb320`/`shufflenetv2`（§0.1/§0.2、`m1-report.md` §15）。
> - 剩余 **5 blocked**（21:49 重扫）：`candy`/`mosaic` 已仅缺 `InstanceNormalization x1`；`googlenet`/`inceptionv1` 仅缺 `LRN x1`；
>   `efficientnet_lite4` 仍缺 `Conv x1`（grouped/5x5 depthwise）。2 个 int8 与 `tinyyolov3` 标为**非 v1 诊断项**（不进 M1 门禁）。
> - **真机证据保留**：`mnist` 18:30 `e98a2f86…`（max_abs 0.00485265 / fail 0）与 `super_resolution` 16:04 `baa80427…` 真机 PASS；
>   `squeezenet11` 16:56 `34fd892c…`（全 NaN）与 `resnet18_v2` 18:31 `2db3be5a…`（fail 976/1000、max_abs 5.967）、
>   20:50 `ad2ea1cf…`（fail 960/1000、max_abs 3.2763）、**22:50 `11c443dc…`（fail 850/1000、max_abs 1.13903）** 真机 FAIL，
>   均无 fault、设备健康；队列每次立即停止。设备报告另存 `models/reports/m1_*_history_device_{pass,fail}_*.json`。
> - **resnet18_v2 最新（23:24 kc-conv2 确认）**：22:50 `11c443dc` 首坏层 `v_resnetv22_stage4_conv2_fwd`（K1 s2 C256→OC512 H=W14，行分块 11+3）；
>   根因 = stock `convSplitHW` 在 OH=11、OW=14（非 16 对齐）且 OC>256 时把输出第 10 行覆盖进权重 smem C-block0 → OC≥192 权重污染
>   （OC0–191 正常，OC192–511 误差 RMS≈0.008/max 0.0674；chunk1 OH=3 clean；C 无关；H10/H3、W13、W16、OC≤256、width_pad→W16 均通过）。
>   规避候选：K=1 也 width_pad W14→16（行块 10+4）或 OC 分块≤256；kc-conv2 对拍后落新 plan。设备队列冻结，不重试 11c443dc。
>   历史根因链：18:31 `stage1_conv0` stock 几何 bug（width-pad+slice 规避）；20:50 `ad2ea1cf` 因 width_pad 仅 K>1 漏掉 K=1
>   （首坏 `stage2_conv2`/`stage3_conv2`，22:36 已修 → 11c443dc）；`squeezenet11` 16:56 NaN = conv9/conv12 unsafe 几何 → conv13 溢出 qNaN。
>   当前 local 主报告 plan：resnet18_v2 `11c443dc…` device FAIL（local PASS）、squeezenet11 `a4a3fd39…` local PASS 未上机、
>   mobilenetv2 `edd47e1f…`、densenet121 `1a9579ca…`、tinyyolov2 `f693ae4f…`、emotion_ferplus `d574e385…` local PASS 待放行。
> - `squeezenet11` 16:56 全 NaN 根因：conv9/conv12（H27 W27 C32 OC128 K3 p1，OW=27 mod16=11）unsafe → conv13 1×1 溢出 qNaN；
>   新 plan `c037dece…` local+guard PASS 但未上机。所有真机仍暂停，等 lead 按最新 sha 放行；M1 5/5 未完成。
> - 未修改 `xmnpu_onnx_min.py` / `xmnpu_graph_compiler.py` / `xmnpu_ir.py` / `xmnpu_compile.py` /
>   `xmnpu_lowering.py` / `xmnpu_convgen.py` / `xmnpu_guard.py`；未 git 提交。设备操作均经 lead 放行、
>   `.devlock` + 远端 `timeout`、单次执行、失败不重试。

## 0. 状态总表

### 0.1 M1 五个目标模型（01:52：M1 gate PASS）

| 模型 | 当前主报告（最新 local/device） | plan sha12 | 真机证据（单次） | 备注 |
|---|---|---|---|---|
| `mnist` | **device PASS** max_abs=0.00485265 / ULP 10 / fail 0（local precheck 0.0058292/ULP10/guard 0/432） | `5c650c473905…` | **PASS**（01:16，`5c650c47…`，49 nodes 单图；instantiate 6.967ms/sync 1.494ms/elapsed 1.77s；timeout60） | `m1_mnist.json`；`m1_mnist_history_device_pass_0116_5c650c473905.json` |
| `super_resolution` | **device PASS（新 split）** max_abs=0.001935482 / ULP 6455（nz 942）/ fail 0 | `baa804278ab7…` | **PASS**（01:42，split 3000=3 段；sync 均 0；elapsed 9.37s；旧 16:04 单图 PASS 保留） | `m1_super_resolution.json`；`m1_super_resolution_history_device_pass_0142_baa804278ab7.json`；旧 1604 保留 |
| `mobilenetv2` | **device PASS**（声明 tol 0.05/0.02）max_abs=0.040369987 / ULP 15115 / fail 0 | `04a6102f86d8…` | **PASS**（00:55，自动 split 4 段 3000/3000/3000/2380；sync 均 0；elapsed 24.337s） | `m1_mobilenetv2.json`；`..._device_pass_0056_04a6102f86d8.json` |
| `squeezenet11` | **device PASS** max_abs=0.01914954 / ULP 121 / fail 0 | `8629fa11a099…` | **PASS**（00:38，单图；instantiate 273.962ms/sync 49.266ms/elapsed 6.03s） | `m1_squeezenet11.json`；`..._device_pass_0038_8629fa11a099.json` |
| `resnet18_v2` | **device PASS** max_abs=0.014827728 / ULP 458 / fail 0 | `1c7db427d821…` | **PASS**（00:38，单图；instantiate 450.778ms/sync 56.417ms/elapsed 10.72s） | `m1_resnet18_v2.json`；`..._device_pass_0038_1c7db427d821.json` |

> 说明：上表主报告即为最新 device PASS（除 super_resolution 主报告 local、真机证据在 history）；所有历史 FAIL/旧 PASS 另存 `m1_*_history_*.json`。设备均经 lead 放行、单次持锁 + 远端 timeout，失败立即停止、不重试。

### 0.2 扩展 13 模型（当前报告状态，01:52 核对）

| 模型 | 状态（`models/reports/m1_<id>.json`） | 说明 |
|---|---|---|
| `densenet121` | **device PASS**（04:11 Phase1，plan `0ab231787ced5737`，max_abs=0.023545265/ULP10554/fail0；split 3 段/in-list 671；local max_abs .021592/ULP11634） | 03:42 trial 报告已归档并恢复；等 kc-guard 04:02 登记 `tile_pointwise_f32.elf`（192de77f…）后，04:11 新 plan 单次复验 PASS（elapsed 31.94s；旧 `1972129a` 01:01 PASS 保留为 history） |
| `tinyyolov2` | **device PASS**（01:40，plan `ba3db60e8170…`；local max_abs 0.016690254/ULP12256/fail0；device max_abs 0.015150070/ULP12367/fail0） | K_MAX=64 修复 + `--in-list` + auto-split 5 段（3000×4+250）；sync 均 0，elapsed 109.23s；主报告 `m1_tinyyolov2.json`；旧 fail 0102/0110 history 保留 |
| `emotion_ferplus` | **device PASS**（01:16，plan `feb34737…`，max_abs=0.00165303/ULP46/fail0；937 nodes 单图） | timeout90；instantiate 98.459ms/sync 14.673ms/elapsed 6.01s；history `..._device_pass_0116_feb347374a09.json` |
| `ultraface_rfb320`、`shufflenetv2` | **local PASS**（plan `3584ca13…` / `bc021dc7…`；max_abs 0.000782/0.000974、0.035399；fail 0） | 待 lead 设备放行（需 `--allow-extended-device`） |
| `candy`、`mosaic` | **local PASS**（plan `b17438ef…` / `d47526af…`；max_abs 0.68718 / 1.33270，用声明容差 atol=0.6/rtol=0.02） | 仅此二模型按 lead 2026-12-22 容差方案 A（`notes/xmnpu-candy-mosaic-f16-tolerance.md`）；默认 0.02 指标仍保留；待放行 |
| `googlenet` | **device FAIL / StreamSync=10**（01:43，plan `efade609…`；local PASS max_abs 0.0004986/ULP6/fail0） | 5283 nodes，split 3000=2 段；首段 0..2999 `StreamSync=10/DeviceSync=10` 3806.405ms→rc8，无 fault/无输出/健康；主报告 device/fail；离线首段 fmaF32 288（LRN）+ gather K56×9 + K7 conv64；等 kc-ir 定位，不重试/不探针 |
| `inceptionv1` | **local PASS（01:51 自 kc-ir 报告刷新，waiting device）** plan `04536e38…`，max_abs=0.00021957/ULP5/fail0；5002 nodes，split 3000 | 主报告 `m1_inceptionv1.json` 标 `waiting_device=true`；旧 blocked 存 `m1_inceptionv1_history_blocked_1725.json`；待 kc-ir/lead 放行真机 |
| `efficientnet_lite4` | blocked（当前报告 `Transpose x1`，17:26） | grouped/5x5 depthwise Conv 等仍需 kc-ir；待刷新 |
| `mobilenetv2_int8`、`shufflenetv2_int8` | fail（精确路线尚未实现，**非 v1 诊断项**） | 标 P1 第二阶段；缺口见 §7/`m1-report.md` §9/§15 |
| `tinyyolov3` | fail（v1 非目标，**非 v1 诊断项**） | Loop/NonMaxSuppression 控制流；`replacement=tinyyolov2`，有效 17 模型；`models.json` 已记录 |

- 18 个模型在 `models/models.json` 与 `tools/xmnpu_e2e_model.py` 的注册表一致；`models.json` 新增
  `effective_model_count=17`、`excluded_models`、`p1_phase2_models`、`p1_dispositions`，并更新
  `densenet121`/`tinyyolov2` 证据、`tinyyolov3` 处置、两个 int8 的 `phase="P1-2"` 与 `blocking_gaps`（18:10）。
- 本地测试：`PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py` → **27/27 PASS**
  （01:07 复跑确认；含 NaN 聚合、容差方案 A、auto-split、in-list 单测；此后未再改动 e2e/test）。

## 1. 交付文件与复现

| 文件 | 说明 |
|---|---|
| `tools/xmnpu_e2e_model.py` | 18 模型注册表、IO 契约、容差策略、本地 interpret、guard preflight、staging、单次真机、报告/CLI |
| `tools/test_xmnpu_e2e_model.py` | 本地测试 23 项（真实 compile/interpret/guard + 合成模型 + mock adb；不触设备） |
| `models/reports/m1_<id>.json` | 18 份报告（当前 status=pass 6（device 2 + local 4）/ fail 5（device 2 + local 3）/ blocked 7；squeeze 与 resnet 含 device FAIL 现场） |
| `models/models.json` | 18 模型元数据 + tolerance + 处置/缺口/证据（18:10 更新） |
| `notes/xmnpu-v1-spec.md` | §2 f16 容差声明（mobilenetv2 0.05/0.02 与裁定依据） |
| `notes/xmnpu-m1-report.md` | M1 汇总验收报告（含冻结 sha 表、squeeze FAIL 证据、18 模型清单、densenet/tinyyolov2/int8 记录） |
| `notes/xmnpu-m1-smoke.md` | 本文件（框架与状态总表） |

复现命令（工作目录 `/vol1/1000/DeepSeek 工作区/小米Pad项目`，`PY=tools/mlvenv/bin/python`）：

```bash
# 0) 单测（不连设备）
PYTHONHASHSEED=0 $PY tools/test_xmnpu_e2e_model.py

# 1) 查看 18 模型注册表 / 解析选择器
$PY tools/xmnpu_e2e_model.py --list-models
$PY tools/xmnpu_e2e_model.py --models all --local-only --work-root /tmp/xmnpu_ext_work \
  --report-dir /tmp/xmnpu_ext_selftest --dry-run
$PY tools/xmnpu_e2e_model.py --models m1 --local-only --work-root /tmp/xmnpu_m1_local --report-dir models/reports

# 2) 单模型 local-only（不触设备；PYTHONHASHSEED=0 保证 plan 可复现）
PYTHONHASHSEED=0 $PY tools/xmnpu_e2e_model.py --models densenet121 --local-only \
  --work-root /tmp/xmnpu_m1_densenet_1801 --report-dir models/reports

# 3) 真机单次（仅 lead 放行后；extended 必须显式 --allow-extended-device；设备健康/持锁/timeout 按 m1-report.md）
PYTHONHASHSEED=0 timeout 360 $PY tools/xmnpu_e2e_model.py --models mobilenetv2 --timeout 300 \
  --work-root /tmp/xmnpu_m1_e2e_mobilenetv2 --report-dir models/reports
PYTHONHASHSEED=0 timeout 360 $PY tools/xmnpu_e2e_model.py --models densenet121 --allow-extended-device --timeout 300 \
  --work-root /tmp/xmnpu_m1_e2e_densenet121 --report-dir models/reports

# 其他参数：--dry-run、--strict-ulp、--work-dir、--remote-root、--adb、--serial、--runner、--json、--list-models
```

## 2. 框架流程与门禁

```
Case(prepared onnx + golden npz + registry spec)
  └─ load_golden_checked：golden id / model sha256 / prepared_sha256 / IO 名称与 shape 与注册表一致（不符 fail）
  └─ xmnpu_compile.compile_model(..., precision="f16", out_dir=work_dir, default_batch=1)
       → compiled / legacy_ir / io_layout（CompileResult）
  └─ build_io_contract（以 kc-ir io_layout 为权威；注册表 layout 提示用于 NCHW/NHWC/rank2/rank3/零维输出）
  └─ run_local：host f16 物理输入编码 → GC.interpret → 输出解码 → ML.compare_outputs（声明容差/逐位输出）
       + materialize_elfs（按 plan 引用物化到 work_dir/elfs，缺失 fail，不伪造）
       + run_guard_preflight（xmnpu_guard.preflight；要求 errors==0 且 missing_unwaived==0）
       + stage_device_artifacts（plan + 输入 bin + `hex:` 常量零填充 bin + ELF + runner args + manifest）
  └─ 门禁 local_ok && guard_ok && staging_ok
       ├─ local：返回 pass/fail
       └─ device：扩展模型且未显式 --allow-extended-device → blocked(E_EXTENDED_DEVICE_BLOCKED，零设备操作)
            ├─ 门禁不过 → fail(E_DEVICE_GATE，不 probe/不 adb)
            └─ run_device：probe(su -c id, uid=0) → 单次持锁+timeout 运行 → pull 输出 → 与 golden 比较
```

- 18 模型注册表包含：输入/输出 ONNX 名、逻辑 shape/dtype/layout、容差声明（M1 默认、mobilenetv2 0.05/0.02、
  扩展 provisional 0.02、int8 精确逐位、tinyyolov3 输出覆盖）、golden 路径与来源/许可。
- **squeezenet11 device FAIL 现场**（16:56）：`models/reports/m1_squeezenet11.json` 保留 `checks.local` PASS 与
  `failure_evidence`（schema `xmnpu.m1.device_failure_evidence.v1`）；详见 `m1-report.md` §4.2。
- **真机安全**：只写 `/data/local/tmp/fsr4_npu/xmnpu/m1_e2e/<id>/`；root probe（`su -c id`→uid=0）失败则 blocked 零写；
  固定 `flock .devlock` + 远端 `timeout`；单次执行、失败不重试；extended 模型默认阻断。
- **设备执行记录**：14:09 mnist 首次失败（staging 漏 `hex:` 常量，rc=8 StreamSync=14，设备自动恢复未重启/未丢 root）；
  14:35 mnist 旧 plan PASS；14:37 super_resolution 旧 plan FAIL；15:45 三探针（定位 smem 约束）；16:04 super_resolution
  新 plan PASS；16:56 squeezenet11 新冻结 plan FAIL（全 NaN，无 fault）。其余无设备操作，未修改系统分区/属性。

### 2.1 `hex:` 常量 staging（14:09 mnist 失败根因，已修复）

- 旧 staging 只物化显式输入，未把 lowering 嵌入的 `hex:` 常量落成文件/未传 `--in-file`，设备读到未初始化 buffer。
- 修复：`stage_device_artifacts` 预校验每个非输入 `in` buffer 必须来自 compiled `hex:` init（缺失/畸形/raw 超 size →
  `E_UNBOUND_IN_BUFFER`，危险名 → `E_UNSUPPORTED_NAME`），在任何 device 写操作前 fail-closed；按 payload 生成
  零填充文件并追加全部 `--in-file <buf>:consts/<buf>.bin`；`run_device` 校验 input+const 全部绑定后 push。
- 测试 `test_staging_hex_consts_and_unbound_fail_closed` 覆盖；mnist 为 `1 input + 11 consts`、`unbound=[]`、12 个 `--in-file`。

### 2.2 plan 可复现性（重要限制）

- kc-ir/GC 的 plan `edge` 行顺序曾受 `PYTHONHASHSEED` 影响（mnist 曾出现 `8b25…/6273…/aab6…/405b…`；
  归一化去掉 edge 顺序后 sha 一致）。`PYTHONHASHSEED=0` 下可复现（mnist `e98a2f…`；super_resolution
  `baa804…` 预检/真机两次独立编译逐字节一致；squeeze `34fd…` 预检/真机一致）。
- 冻结/真机前必须 `PYTHONHASHSEED=0` 本地重跑并核对 plan sha；建议 kc-ir/GC 固定 edge 排序（写范围外）。

### 2.3 IO 布局与容差规则（2026-12-21 裁定，已写入 spec §2/models.json/报告）

- `io_layout` 权威字段：`inputs/outputs[name] = {buffer, dtype, logical_name, logical_shape, logical_layout(NCHW|NC),
  physical_shape, physical_layout(NHWC|NC), channel_pad(总 Cp), channel_align}`；host 负责 f32 NCHW → f16 NHWC 通道 pad
  与输出 NHWC f16 → NCHW 逻辑（rank2 只切 `[:, :C]`）；图内不做边界 transpose。
- golden：ORT CPU 1.32.0 f32，seed=0 输入 `uniform[-1,1]`；每模型 `golden.npz` 记录 `prepared_sha256`/输入输出名。
- 门禁：逐元素 `|a-b| <= atol + rtol*|ref|`，默认 f16 `atol=rtol=2e-2`；`mobilenetv2` 声明 `atol=0.05, rtol=0.02`
  （100 节点深图 f16 噪声底约 0.04 + kc-ir ORT f16 参考 max_abs=0.0365，非 lowering bug）。ULP 全部保留作报告指标：
  全元素 max ULP、`|ref|>=1e-3` 域 max ULP 与 >2 ULP 计数；`--strict-ulp` 才把非零域 `max_ulp<=2` 作附加硬门禁。
  量化模型（int8/u8/fp8）按约定参考逐位/逐字节一致（`precision=exact, gate=bitwise_exact`），不属于 f16 M1 门禁。

## 3. 本地测试结果（23/23 PASS，2026-12-21 17:45）

命令：`PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py`

- 原 17 项：IO 契约往返/rank2/坏 metadata、真实 Add local PASS、hex 常量 staging fail-closed、ULP 门禁/近零、
  声明容差与报告、mock 设备通过/root 丢失/runner 缺失/不重试/输出不匹配、安全检查、guard 缺 ELF、CLI dry-run、真实 mnist。
- 新增 6 项（17:45）：18 模型注册表与 golden 校验、`--list-models`/`--models all|m1|extended`、
  extended 设备门禁需 `--allow-extended-device`、注册表布局提示（NCHW/NHWC/rank3/零维输入输出）、
  量化 exact 门禁与 int8 输出不参与 f16 ULP 统计、BN 修复后的 densenet/tinyyolov2 local 报告/`declared` 字段。
- 结果：`test_xmnpu_e2e_model: 23/23 passed`；修复前曾出现 `tolerance` 声明器缺 `declared`/`quantized` 的 KeyError，
  已在三个声明器统一补 `"declared": True`（int8 另有 `"quantized": True`）。

## 4. 扩展 13 模型本地首轮与后续更新

- 17:25 首轮 `--models all --local-only`（`/tmp/xmnpu_ext_work`，日志 `/tmp/xmnpu_extended_local.log`）：
  M1 5 模型 local 全部 PASS（但当时 5 个 M1 报告随后在 16:30 冻结轮被重写/保留，见 §0.1）。扩展 13 模型首轮全部未通过：
  - pass：0 个（`tinyyolov2` 当时 local PASS 但 guard 报 8 个 `ABI_QUOTA_EXCEEDED` → 总 fail；随后 kc-ir guard 修复后 17:55 PASS）。
  - fail：`densenet121`（local mismatch max_abs 0.07146、fail 70/1000）、`tinyyolov2`（guard fail）、
    `mobilenetv2_int8`/`shufflenetv2_int8`（量化缺口）、`tinyyolov3`（Loop/NonMaxSuppression 非目标）。
  - blocked：`candy`(Pad×1)、`mosaic`(Pad×1)、`ultraface_rfb320`(Concat×1)、`shufflenetv2`(Split×1)、
    `googlenet`(LRN×1)、`inceptionv1`(LRN×1)、`efficientnet_lite4`(Transpose×1)、`emotion_ferplus`(Reshape×1)。
  后续 17:44/18:00/18:09 分别解锁 `tinyyolov2`、`densenet121`、`emotion_ferplus`，当前 3 pass / 7 blocked / 3 fail。
- 17:44 kc-ir `_pool_fallback` 分块解锁 `tinyyolov2`，18:00 standalone BN f32 修复解锁 `densenet121`，
  18:09 const-alias Reshape/Div/rank-2 Relu 解锁 `emotion_ferplus`。
- `densenet121` 失败与修复：原 standalone BN 在 f16 中 `scale`/`shift` 分两次 RNE 舍入，`conv5_blk` BN scale 平均 19.8、
  最大 43.4 放大后输出误差 70/1000 超过 0.02（max_abs 0.07146）；kc-ir 改为 f32 BN（`dense_f16_f32 → tile_mul_f32 →
  tile_add_f32 → dense_f32_f16`，62 个 BN，+124 dense_cvt，emitted 1351→1475），修复后 max_abs 0.019639、fail 0，
  argmax=539 与 golden 一致、top5 `[539,852,34,911,462]` 同序。默认 0.02/0.02 门禁通过，无容差特批。
- `tinyyolov2`：最终 local PASS plan `cf36031a…`、max_abs 0.0166903、fail 0、guard ok waived 476。
- int8：`mobilenetv2_int8` 阻塞 `com.microsoft::QLinearAdd/QLinearGlobalAveragePool`（12 节点）+ 量化算子 +
  符号 shape（输出 batch_size、内部 `465: unk__0`）；`shufflenetv2_int8` 阻塞 `com.microsoft::QLinearAdd` +
  `MaxPool` u8 输入 + 量化算子；两者标 P1 第二阶段（`models.json` 已记录 blocking_gaps）。

## 5. `squeezenet11` 与 `resnet18_v2` 真机 FAIL 证据摘要（单次，停止中）

- 放行：lead 16:46 按冻结 sha `34fd892c1e9224155318b01e5b54519c5dee13fcf60bdae896b6bf7050655b6c`
  （1,133,170 B；1813 nodes/878 bufs；`PYTHONHASHSEED=0`）批准；16:52 precheck PASS（local max_abs 0.0152433 /
  ULP 328 non-zero 58 / fail 0；guard errors=0 / waived 586；staging 1 input + 98 hex consts + 1 output、8 ELFs、
  unbound=[]、missing_elfs=[]）。
- 16:56 单次真机：rc=0、timeout=false、无 fault（`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`），
  instantiate 214.607 ms、launch+sync 48.604 ms、elapsed 1.246 s；设备前后健康（boot_id `26dedf3e-…` 未变、
  root uid=0、uptime 3 days 12:43→12:48、无重启）。
- 设备输出比较 **FAIL**：logical `[1,1000]` f16 **全 NaN（0x7e00）**；`out_0.bin` 4096 B：
  bytes 0..1999 = 1000 个 NaN，2000..2015 = 8 个 pad NaN，2016..2047 = 16 个 `+Inf(0x7c00)`，
  2048..4095 = 1024 B `0x55` guard；manifest payload 2016 B / buffer 4096 B；报告 `payload_bytes=2000`、
  sha256 `32736028be212da574e220e6659976e7b518fb54f6b113526dcaacc70b4e6178`，整文件 sha256
  `0db077f6120da1c3908b10f6f0c095facfea597f1d94aca3f623f9a2332b63ed`。
- 证据文件：`models/reports/m1_squeezenet11.json`（mode=device/status=fail，保留 `checks.local` PASS 与
  `failure_evidence`），现场 `/tmp/xmnpu_m1_frozen_device/squeezenet11/device_20261221_163847/`，
  sidecar `/tmp/xmnpu_m1_frozen_device/squeezenet11/device_summary_20261221_163847.json`（含 frozen_before 哈希、
  设备健康、manifest 与 triage）。本地同冻结 plan PASS，排除 staging/编码/plan 漂移；待 kc-conv 根因，
  不重试、不试其它配置，resnet18_v2/mobilenetv2 暂停。
- **`resnet18_v2` 真机 FAIL（18:31，单次，队列立即停止）**：冻结 plan `2db3be5a7aca94333f647b23f1125cc61f353c172747a32dec4ba8e128657417`
  （1,920,555 B，2826 nodes/809 bufs；emitted 906/ir 69；`f16` 新 f32 BN 通路，9 ELF）；local PASS max_abs 0.0148277 /
  ULP 1581 / fail 0、guard 0 err waived 608、staging 1 input + 131 consts + 1 output。
  18:31 真机（`/tmp/xmnpu_m1_freeze_1822/run_device_guarded.py resnet18_v2`，冻结哈希 before/at-device/after 一致）：
  rc=0、timeout=false、无 fault（`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`；launch+sync 54.818 ms，
  instantiate 373.955 ms）；设备健康（boot_id `26dedf3e-…` 未变、root uid=0、uptime 3 days 14:40、MemAvailable ~8.05–8.09 GB）。
  输出比较 **FAIL**：fail 976/1000、max_abs=5.9674509、max_ulp=32944、corr=0.6956868；logical 1000 值全 finite，
  min -6.5078125 / max +12.2265625，argmax 仍 904，top5 golden `[904,644,556,811,619]` vs device `[904,794,556,669,599]`；
  `out_0.bin` 4096 B sha256 `986ce4c3…`（logical 前 2000 B sha256 `6c80a38d…`）；u16 物理布局 words 0..999 输出、
  1000..1007 `0x0000`、1008..1023 `0x0000`、1024..2047 `0x5555`；manifest 2016 B payload / 4096 B buffer。
  现场 `/tmp/xmnpu_m1_freeze_1822/device_runs/resnet18_v2/device_20261221_183057/`，sidecar
  `device_summary_20261221_183057.json`，console `/tmp/xmnpu_m1_freeze_1822/device_resnet18_v2_console.log`；
  `models/reports/m1_resnet18_v2.json` 保留 local PASS 与完整 `checks.device`/`failure_evidence`。
  **离线 FNV64 定位（18:56）**：`GC.interpret` 用真机 `in_0.bin` 跑同 plan（与 device/plan.xkg 逐字节一致），
  803 条 device dump vs 787 local env：MATCH 160 / DIFF 621 / MISSING 22（均 `__b` zero helper）。BN0 f32 链
  `s_bnx32…`/`s_bnmul…`/`s_bnadd…`/`v_resnetv22_batchnorm0_fwd`（`cc6c9bfd9a339f6e`）及 xpad/cin_0_16 **全部一致**；
  **首个真实 DIFF = `s_conv_resnetv22_conv0_fwd__c0_out`**（device `8314410ef41647e1` / local `4864dc96b51a5637`，
  `n6 … convSplitHW`，7×7 pad0，p5=122880/p6=286720/p7=100352，OH=10 OW=224 Hp=16 Wp=230）；所有后续 conv 输出/下游 DIFF
  （仅 cin 输入切片 copy 等 43 个 MATCH）。详见 `m1-report.md` §11 与 `/tmp/xmnpu_resnet_fnv_work/compare.json`。
  **19:50 复核更新**：上述 FNV 首错 `n6 conv0 c0_out` 仅 1 ULP（kc-ir 单节点实测 2035/143360 元素差 1 ULP、
  max_abs 9.77e-4；注入本地后 final 仍 max_abs=0.0148277/fail0/argmax904），不是 5.97 根因。离线 checkpoint
  （本地 dump vs kc-ir diag 13 文件，均已用 GC.fnv64 与 `device.log` 核对 MATCH、809 条 alloc 无重叠）定位
  **首个大误差层 `v_resnetv22_stage1_conv0_fwd`**（max_abs 4599、fail 52901/200704，结构化坏块）。
  **19:52 kc-ir 单节点复现根因 = stock `convSplitHW` 几何 bug**（H28/16、W56、C64、OC64、K3、pad1 等；W16 倍数/
  安全形状可过；详见 `notes/xmnpu-conv-geometry.md`（20:11）与 `m1-report.md` §11.1/§12）。该笔记：C64/OC64/K3p1
  PASS ⇔ OW≤16 或 OW mod16∈{0,13,14,15}；输入右零 pad 到 `align16(OW)` 后 slice 回逻辑 OW 已验证全部 PASS；
  squeezenet11 §9：conv13（K1）单节点 PASS；conv9/conv12（H27 W27 C32 OC128 K3 p1）unsafe 首污染 →
  conv13 256 通道求和溢出 → 全 NaN。
  `conv0full` 旧 compare 报告因按 size 误配到 bias 后 `v_conv0_fwd`，已修正为 `s_conv_resnetv22_conv0_fwd` 并生成
  `compare_report_kcir_diag_v2.json`（首超阈值层仍为 `stage1_conv0`）。当前暂停重试；等 kc-conv 规避 + kc-guard。
- **20:43–20:50 更新（几何规避后）**：`resnet18_v2` 新 plan `ad2ea1cf…`（1,989,195 B / 809 bufs / 894 emitted，`conv_width_pad=7`；
  local max_abs 0.0148277 / ULP 444 / fail 0，guard waived 608）与 `squeezenet11` 新 plan `c037dece…`（1,177,202 B / 887 bufs /
  358 emitted，`conv_width_pad=4`；local max_abs 0.015243292 / ULP 328 / nz 60 / fail 0，guard waived 586）均 local PASS；
  20:50 队列首项 `resnet18_v2` 真机**仍 FAIL**（rc=0、无 fault、健康不变；fail 960/1000、max_abs 3.2763、corr 0.8578、
  argmax 885），队列立即停止，`squeezenet11` 新 plan 与后续 4 模型未执行、未重试。
  20:50 失败 sidecar/证据保存在 `models/reports/m1_resnet18_v2_history_device_fail_2050_evidence.json`（完整 stdout_tail 在 sidecar）。
- **21:00 后新诊断**：离线 env/dump 对比（`diag_kconv2` + `/tmp/xmnpu_conv2_work/env_resnet.npz`）显示旧宽 pad 路径无直接问题；
  新 plan 首坏下移至 `stage3_conv1`（max_abs 0.776611，fail 22626/atol-rtol，first_bad 1549；s3_conv1 无 width_pad），
  upstream 为 convgen full-res 路径；逐 buffer 比对脚本 `/tmp/xmnpu_m1_diag_compare/compare_dumps.py` 已就绪并输出
  `diag_kconv2_scores.json`，供 kc-conv2 下一次增导 dump 直接计算逐层 max_abs。队列保持冻结，等 lead 放行与最新 sha。

## 6. 待完成与放行计划

1. **resnet18_v2**：旧 plan root cause 已确认 stock `convSplitHW` 几何 bug（kc-ir 19:52），width-pad 规避已落盘；
   [x] 20:43 新 plan `ad2ea1cf…` local+guard PASS；**20:50 真机仍 FAIL**（fail 960/1000、max_abs 3.2763、无 fault，健康）
   → 队列停止；新 plan 首坏定位 `stage3_conv1`（convgen full-res 路径，非 width_pad），待 kc-conv2/kc-ir 新诊断修复；未重试。
2. `mobilenetv2` 及队列剩余模型（`tinyyolov2`/`densenet121`/`emotion_ferplus`/`ultraface_rfb320`/`shufflenetv2`）保持暂停，等 lead 按新 sha 重新放行。
3. `squeezenet11`：根因已由 kc-ir geometry note §9 离线闭环（conv9/conv12 unsafe 几何 → conv13 溢出 NaN，与 resnet 同源）；
   [x] 20:43 修复后新 plan `c037dece…` local+guard PASS，stage dump 在 `/tmp/xmnpu_m1_squeeze_dump/postfix`；
   因队列在 resnet FAIL 后停止，**新 plan 未上机**，不重试旧 plan。
3a. 当前 10 个 local PASS 模型报告已就绪（§0.1/§0.2，`m1-report.md` §15），待设备窗口按 lead 队列放行。
4. 5 个剩余 blocked：`candy`/`mosaic`（仅缺 InstanceNormalization）、`googlenet`/`inceptionv1`（仅缺 LRN）、
   `efficientnet_lite4`（缺 grouped/5x5 depthwise Conv）；等 kc-asm/kc-ir 解锁后逐个 `--local-only` + 报告刷新并通知 lead。
5. 两 int8 模型 P1 第二阶段（缺口已列 `models.json`/`m1-report.md` §9）；`tinyyolov3` 保持 v1 非目标记录。
6. 完成全部 M1 真机后刷新 `m1-report.md`/本文件最终结论并标记 task-42 完成（当前未完成）。

## 7. 已知限制

- M1 尚未完成 5/5 真机：当前 `mnist`（18:30 新 plan）、`super_resolution`（16:04 新 plan）真机 PASS；
  `resnet18_v2`（18:31 旧 plan FAIL；20:43 新 plan `ad2ea1cf…` local PASS，但 20:50 真机仍 FAIL max_abs 3.2763 / fail 960 / 无 fault，队列停止待归因）、
  `squeezenet11`（16:56 旧 plan `34fd…` 全 NaN；20:43 新 plan `c037dece…` local PASS，因队列停止未上机）；
  `mobilenetv2` 仅 local PASS、真机未执行（暂停）。
- 扩展模型 0 个真机执行（`--allow-extended-device` 门禁默认阻断）；当前 10 个 local PASS 报告就绪（含 21:32 新跑
  `ultraface_rfb320`/`shufflenetv2`），等待 lead 队列放行；`emotion_ferplus` 报告来自 kc-ir 18:09 本地跑。
- `tools/xmnpu_model_lib.py::build_models_json` 重建 manifest 时不会保留手动/本阶段加入的
  `suite/tolerance/golden_input_rule/precision_route/phase/blocking_gaps/disposition` 等注册字段（当前 `models.json`
  已含；重跑 build 前需补保留逻辑或重新注入）。
- `PYTHONHASHSEED` 未固定时 plan full sha 不具跨进程可复现性；真机前必须 seed=0 重编译并核对 sha。
- 真机失败不重试；所有工作目录/日志保留在 `/tmp/xmnpu_*` 未清理；设备操作仅写 `/data/local/tmp/fsr4_npu`。
- 框架只验证与编排，不修改 lowering/compiler/guard 生产文件、不伪造缺失 ELF、不绕过 guard/lead 门禁。

## 8. 22:36 根因同步与修复轮准备

- **resnet18_v2 根因（lead 22:36 同步 kc-conv2 dump C）**：`ad2ea1cf…` 最早坏 = `stage2_conv2`（1×1 stride-2 C64→OC128 W56），
  因 width_pad 只对 `K>1` 生效漏掉 K=1；`stage3_conv2`（K1 s2 W28）同类；`stage3_conv1` 误差为下游传播。kc-conv2 task-64 修复中；
  **设备队列继续冻结**，修好后 lead 放行 `resnet18_v2` 单次先行 → `squeezenet11` → `mobilenetv2` → `densenet121` → `tinyyolov2` → `emotion_ferplus` → …
- **新 plan 报告模板/历史路径**：`/tmp/xmnpu_m1_postfix_prep/`（`README.md` 流程/队列/门禁、`M1_REPORT_TEMPLATE.md` 指标模板、
  `pre_fix_manifest.json` 22:39 快照、`reports_backup_pre_k1fix/` 26 文件备份）；完整 20:50 resnet fail 报告归档为
  `models/reports/m1_resnet18_v2_history_device_fail_2050.json`；`squeezenet11` 新 plan `c037dece…` local PASS 归档为
  `models/reports/m1_squeezenet11_history_local_pass_c037dece.json`；设备侧历史按 `m1_<id>_history_device_{pass,fail}_<HHMM>_<sha12>.json` 留档。
- **squeezenet11 新 plan `c037dece…`**：local+guard PASS（max_abs 0.0152433 / fail 0 / guard 0 err、waived 586），**待真机**；
  若 K=1 修复后 plan 变化，则按新 sha 重新 local+guard 后再放行。
- **blocked 仅剩**：`candy`/`mosaic` = `InstanceNormalization x1`；`googlenet`/`inceptionv1` = `LRN x1`；
  `efficientnet_lite4` = grouped/5×5 depthwise `Conv x1`（kc-asm 正在做 IN/LRN，efficientnet depthwise 待排期）。

## 9. 22:50 `resnet18_v2`（11c443dc）真机 FAIL 与 23:24 根因同步

- **22:50 设备结果**：`11c443dc4faa…`（2,008,115 B，2978 nodes）local PASS（max_abs 0.0148277、ULP 493/nz 478、fail 0、
  guard 0 ERROR/waived 608、staging 303/303、9 ELFs），单次持锁真机 FAIL：`max_abs=1.1390295`、`max_ulp=27270`、
  `fail=850/1000`、`close_frac=0.15`、corr=0.99037、mean_abs=0.22746、argmax=904 与 golden 一致；无 fault、sync 全 0、
  health before/after OK、elapsed≈9.88 s（instantiate 402.998 ms / sync 57.06 ms）。输出 1000 个逻辑 f16 无 NaN/Inf
  （min -4.8359 / max 6.8164）；队列立即停止，后续 5 项未运行、未重试。
- **报告/证据**：主报告 `models/reports/m1_resnet18_v2.json`（mode=device/fail）已更新；历史副本
  `m1_resnet18_v2_history_device_fail_2252_11c443dc4faa.json`、`..._2252_evidence.json`、`m1_resnet18_v2_history_local_pass_11c443dc4faa.json`；
  `notes/xmnpu-m1-report.md` 顶部与 §17 已同步（23:28）。
- **首坏层与形态**：真机 dump `/tmp/xmnpu_conv2_work/diag_kconv2_d/` 对拍本地 env（`/tmp/xmnpu_conv2_work/env_resnet_11c443dc.npz`，
  脚本 `/tmp/xmnpu_m1_diag_11c/compare_new.py`）：stage2/3 K1 width_pad、`s4_conv0` 均已正确；首个大误差层
  `v_resnetv22_stage4_conv2_fwd`（K1 s2 C256→OC512 H=W14，full 14×14×512，行分块 11+3，输出 7×7×512）。
  OC 0–191 与本地一致（err RMS≈2.5e-5 / max≈1.2e-4）；OC 192–511 广泛小误差（RMS≈0.007–0.009、max≈0.056–0.0674、
  corr 0.932–0.962、逐 OC 相对误差 ~30–42%）；row chunk0（输出行 0–5）坏、chunk1（输出行 6）clean；
  >0.01 共 2694/25088 点、max_abs 0.067398。本地按输入通道块拟合 C-block0 系数 median≈0.19。
- **根因（kc-conv2 23:24 单节点 11 例探针确认）**：stock `convSplitHW` 在 OH=11、OW=14（W 非 16 对齐）且 OC>256 时，
  输出第 10 行（OH-1）覆盖权重 smem C-block0；C 无关；H10/H3、W13、W16、OC≤256、width_pad→W16 均通过。
  规避候选 (a) K=1 也 width_pad 到 align16（s4_conv2 W14→W16，行块 10+4）或 (b) OC 分块≤256；kc-conv2 本地对拍后落最小 hunk
  并报新 plan sha/bytes。
- **状态/下一步**：设备冻结（不重试 11c443dc）；新 plan 到达后本代理用 `PYTHONHASHSEED=0` fresh compile + local + guard 验证，
  回报 lead 后按队列 `resnet18_v2 → squeezenet11 → mobilenetv2 → densenet121 → tinyyolov2 → emotion_ferplus` 真机（均需 lead 放行）。
  `squeezenet11` 旧 plan `34fd892c…` 全 NaN 属 conv9/conv12 几何 bug + conv13 溢出；当前 local plan `a4a3fd39…` 未上机。

## 10. 2026-12-22 00:33 最新：resnet18_v2 PASS、squeezenet11 新 plan 全 NaN、NaN 聚合与容差落地

### 10.1 真机结果（queue 2342，wrapper `/tmp/xmnpu_m1_queue_2342/run_queue_guarded.py`）

| 模型 | plan (fresh compile, PYTHONHASHSEED=0) | plan bytes / buf | 本地 | 真机（23:43/23:44） | 证据 |
|---|---:|---:|---|---|---|
| `resnet18_v2` | `47856198b7874ab9460af37f2c20babbcef66e0e1e0fd5cfe93a280a841c4c07` | 2,016,896 / 813 | PASS max_abs=0.01482773, ULP 493, guard 0/608 | **PASS** max_abs=0.01482773, ULP 458, fail 0, rc0, health OK, 9.82s | `models/reports/m1_resnet18_v2.json`; `..._history_device_pass_2344_47856198b787.json`; `/tmp/xmnpu_m1_queue_2342/resnet18_v2/device_20261221_234345/` |
| `squeezenet11` | `ca5e3591def8f0d417223aae92ecf4e629ba00c72e6b2f21ac47e963f19350aa` | 1,338,691 / 930 | PASS max_abs=0.01524329, ULP 328/nz58, guard 0/586 | **FAIL 全 NaN 1000/1000**, fail 1000, rc0, no fault, health OK, 6.11s | `models/reports/m1_squeezenet11.json`; `..._history_device_fail_2344_ca5e3591def8.json` + `..._evidence.json`; `/tmp/xmnpu_m1_queue_2342/squeezenet11/device_20261221_234431/` |

两模型均：health before/pre/after OK、boot_id/uptime/root/su 正常、375 文件快照在 before/at-device/after 一致、plan sha 与本地 fresh compile 一致、
guard 0 ERROR/waived（608/586）、staging 完整、单次执行、rc0、无 timeout/fault、sync 全 0。resnet18_v2 为原 FAIL 后的修复验证；squeezenet11 失败后
队列立即停止（`mobilenetv2`/`densenet121`/`tinyyolov2`/`emotion_ferplus` 未跑，等 lead/kc-conv2）。

### 10.2 squeezenet11 全 NaN 现场与定位进展

- `out_0.bin` 4096B：前 2000B（1000 个 f16）= 全 0x7e00（NaN），2000–2015 为 NaN，2016–2047 为与本地相同的 0x7c00 尾部（本地此处 0x7c00，2048–4095 均 0x55 guard）；
  raw sha256=`0db077f6120da1c3908b10f6f0c095facfea597f1d94aca3f623f9a2332b63ed`，与 16:56 旧失败一致；report
  `outputs[0].sha256=32736028…` 是 decoded 2000B payload sha（解释已入 report §18；不再误报矛盾）。
- 本地 env dump：`/tmp/xmnpu_m1_squeeze_dump/ca5e3591/`（脚本 `/tmp/xmnpu_m1_squeeze_dump/dump_squeeze.py`，compile sha 校验一致，827 dumped buffers、65 stage npy、
  930 个 plan buffers、env 928 个）；本地最终输出与 golden：max_abs=0.015243291854858398、NaN=0、fail(>0.02)=0；`v_conv0` 范围 -4.816..4.492、无 NaN。
- device log 930 buffers（初版 parser 919 漏 11，含 `in_data`，已修）；无 VA 重叠/别名；`in_data`、`s_conv_conv0_fwd__w`、bias、`xpad` FNV 本地/设备一致。
  但 `v_conv0`/`s_conv_conv0` FNV 从 16:56 旧失败起就不同（local `12a1d1759435…` vs device `330040a6f683…`；local `s_conv_conv0` `2ac94de74ff4…`
  vs device `807c8af81e90…`），且不同失败 plan 的 device FNV 相同——full-buffer FNV 不能单独作为 NaN 判据（1 ULP/guard 差异/cascade），需要字节级启发式/单节点。
- 0x55 启发式（device 日志 `size - changed_vs_0x55` 对比本地 raw `0x55` 计数）：`conv25`/`relu25` 是首个全 NaN 填充的 buffer（`s_conv_conv25_fwd__full`: 本地 671 → device 0；
  `s_conv_conv25_fwd`: 651→0；`v_conv25`: 651→0；`relu25`: 499→0），`v_pool3` diff=-6（guard 0x55 2048 + 6 payload bytes）；conv0–24 的 0x55 计数与本地相近不代表其无错。
- kc-ir 00:08 离线定位（m04976）：75 个 convSplitHW 节点全部被现 guard 判 safe；仅 4 个直接 stock conv 未 width_pad：`conv15/conv18`（H=W=13,K3,p1,OW=13,C48,OC192）
  与 `conv21/conv24`（同 shape,C64,OC256），因 `_conv_width_pad_delta` 的 `OW<=16 and KH!=1` 豁免；其余 conv 均已 W16/32/64 对齐或 convgen。
  历史探针 K3 W≤16 只测过 C64/OC64；推测这 4 层在设备上损坏 → conv25 溢出/NaN。kc-ir 问是否允许单节点 conv15 几何探针（需 lead，不自行上机）。
- 代码/修复方向（**尚未落盘，等 kc-conv2/kc-ir/lead**）：去除该豁免让所有 OW%16!=0 也 width_pad（W13→16），可能还需 OC pad/分块；本代理已把 0x55 证据/文件回复 kc-ir/kc-conv2。

### 10.3 报告/测试/notes 改动

- **NaN 聚合修复（`tools/xmnpu_e2e_model.py`）**：新增 `_array_nonfinite_counts`、`_finite_minmax`、`_nonfinite_summary`；`compare_outputs_policy` 输出
  nan/inf/finite 计数、`nan_mismatch`/`inf_mismatch`/`nonfinite_mismatch`、`nonfinite`、`no_finite_pairs`、`ulp_raw_max_ulp`；all-nonfinite 时 `max_abs/mean_abs/max_rel`、
  `max_ulp/max_ulp_all/mean_ulp/max_ulp_nonzero` 为 `None`（不再 0.0），`pass_*` 全 False（`ulp_nonzero.pass=False`），`ulp_near_zero.max_ulp=None`；
  top-level/device/summary/CLI 打印同步；`run_device` 与 `finalize` 在 `device.ran` 时始终写 `device_ran/device_max_* / device_nan_*/device_inf_*/device_finite_count/.../device_nonfinite`。
  新增测试 `test_nan_inf_aggregation_and_undefined_ulp`、`test_device_mock_all_nan_failure_report_aggregation`。
- 已修补报告：`models/reports/m1_squeezenet11.json`、`m1_squeezenet11_history_device_fail_2344_ca5e3591def8.json`、`..._2344_evidence.json`、旧 `..._1656.json`
  （`max_abs=None`、`nan_test=1000`、`nonfinite_mismatch=1000`、`finite_count=0`、`ulp_nonzero.pass=False`；旧 1656 历史仅迁移字段，不改变 fail 状态）；备份 `/tmp/xmnpu_m1_queue_2342/nan_report_backup/`。
- **kc-ir 容差方案 A（00:19 lead 裁决，`m04945` 转达）**：`candy`/`mosaic` 仅此二模型 `atol=0.6,rtol=0.02`（默认 0.02 指标仍保留；依据
  `notes/xmnpu-candy-mosaic-f16-tolerance.md`；candy max_abs=0.68718、default 0.02 fail 407/150528；mosaic max_abs=1.33270、fail 368/150528）。
  kc-ir 正在更新 `models/models.json` + 测试；00:28 生成的 `m1_candy.json`/`m1_mosaic.json` 已为 pass/tolerance 0.6/rtol 0.02。**当前 22/25 失败 3 项**：
  `test_extended_tolerance_declarations_and_policy`（candy 需 declared+provisional）、`test_extended_device_gate_blocks_before_compile_or_probe`（candy 旧 blocked 期望）、
  `test_extended_local_drive_blocked_report_and_no_device`（candy 已 pass，旧 blocked 期望）。本代理暂停编辑 `xmnpu_e2e_model.py`/`test_xmnpu_e2e_model.py`/`models.json` 等 kc-ir 落完。
- `notes/xmnpu-m1-report.md` 已加 §18（00:30）并更新顶部结论；本文件更新至 §10。`notes/xmnpu-m1-report.md` §16.5/§17 作为 22:41/23:28 历史快照保留。

### 10.4 当前 18 模型状态与下一步

- M1：`mnist`（`0804bed6…` local PASS；device 证据 `e98a2f86…` 历史 PASS）、`super_resolution`（`baa80427…` device PASS）、`resnet18_v2`（`47856198…` device PASS）、
  `squeezenet11`（`ca5e3591…` local PASS / device FAIL 待根因）、`mobilenetv2`（`edd47e1f…` local PASS 待队列）。
- 扩展（主报告 `models/reports/m1_<id>.json`）：`candy`/`mosaic` PASS（0.6 容差，待 kc-ir models 同步）、`densenet121`/`emotion_ferplus`/`tinyyolov2`/
  `ultraface_rfb320`/`shufflenetv2` PASS；blocked = googlenet/inceptionv1（LRN×1）、efficientnet_lite4（Transpose×1）；非 v1 诊断 fail = tinyyolov3（Loop）、
  mobilenetv2_int8（QLinearAdd contrib）、shufflenetv2_int8（u8 MaxPool）。
- 下一步：① 等 kc-ir 完成 tolerance hunk + tests → 跑 `tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py` 确认 25/25，必要时更新本文件/§18 计数；② 等 kc-conv2/kc-ir 给 squeezenet 根因/修复，
  新 plan 经 lead 放行后先 local+guard 再按串行队列真机（不重试 ca5e3591，不运行其他 4 模型直到放行）；③ 不修改生产 lowering/convgen/guard/compile/GC，不做 git 提交。

## 11. 队列 0036：2 PASS + mobilenetv2 runner SIGSEGV（2026-12-22 00:47）

- **绿灯**：`tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py` 25/25 PASS（kc-ir 容差方案 A 迁移完成 + NaN 聚合补丁）。
- **新计划**：lead m05230 放行全量 width_pad 后的 8 模型串行队列；冻结 375 文件（`/tmp/xmnpu_m1_queue_0036/tool_snapshot.json`）、
  preflight 8/8 local PASS、guard 0 ERROR、staging ok（各 local 报告归档 `models/reports/m1_<id>_history_local_pass_0039_<sha12>.json`）。
- **结果**：
  1) `squeezenet11` `8629fa11a099` → **device PASS**：max_abs=0.01914954、ULP=121、fail=0、rc0、timeout false、无 fault；
     instantiate 273.962ms/sync 49.266ms/elapsed 6.03s；health before/pre/after OK。历史报告 `m1_squeezenet11_history_device_pass_0038_8629fa11a099.json`。
  2) `resnet18_v2` `1c7db427d821` → **device PASS**：max_abs=0.01482773、ULP=458、fail=0、rc0、无 fault；
     instantiate 450.778ms/sync 56.417ms/elapsed 10.72s；health OK。历史报告 `m1_resnet18_v2_history_device_pass_0038_1c7db427d821.json`。
  3) `mobilenetv2` `04a6102f86d8` → **device FAIL（SAFETY_STOP，runner rc=139 SIGSEGV）**：local PASS（0.0423231/fail0/guard 0/608/staging ok）、
     timeout=false、elapsed 26.55s、sync 未产生；stdout 末尾 `instantiate: graph nodes=11380 (segment 0..11379)`，stderr
     `libc: Fatal signal 11 (SIGSEGV), code 1 (SEGV_MAPERR), fault addr 0x48 in tid ... (xmnpu_kgraph_ru)`；设备 health before/pre/after OK
     （boot_id `26dedf3e-…` 不变、无重启、su root 正常）。主报告 `models/reports/m1_mobilenetv2.json` device/fail；历史
     `m1_mobilenetv2_history_device_fail_0039_04a6102f86d8.json` + `..._0039_evidence.json`；sidecar
     `/tmp/xmnpu_m1_queue_0036/mobilenetv2/device_summary_20261222_003903.json`；device log `/tmp/xmnpu_m1_queue_0036/logs/mobilenetv2.device.log`。
- **停止**：SAFETY_STOP 后未运行 densenet121/tinyyolov2/emotion_ferplus/mnist/super_resolution；设备已释放、未 retry。
- **离线根因线索**：`notes/xmnpu-fsr402-fast.md` §9.1：`midaGraphInstantiate` 单图边界 ~7081/7082 kgraph 节点、argbytes 1,622,452/1,622,560，
  多 buffer 6000 节点崩，最稳 ≤3000 节点；runner 支持 `--split-nodes` 分片，但 E2E 未传。移动端 kgraph=11380 远超上限；
  squeeze 2176、resnet 3242 未超限。待 lead/kc-conv2/kc-ir 决定自动分片（需 tools 授权）/降低节点数/调整队列；本代理未改 tools、未触设备。
- **下一步**：等 lead 指示；若批准 runner 自动 `--split-nodes 3000 --no-inspect` 或新计划，先更新 preflight/冻结快照，再按放行队列继续。

## 12. 队列 0133：tinyyolov2/superres 真机 PASS，googlenet FAIL（2026-12-22 01:52）

- **稳定快照**：558 文件（tools+notes+models）queue `/tmp/xmnpu_m1_queue_0133`；01:36 并发写（kc-ir efficientnet_lite4 depthwise fallback 落 lowering 50796e92…、guard 4672fd7f…）后被 lead 01:37 冻结，01:39 全员确认稳定；所有 model run 中 snapshot before/at-device/after 一致。
- **testing**：`PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py` **27/27 PASS**；auto-split（>4096 nodes 追加 `--split-nodes 3000 --no-inspect`）与 `--in-list`（>32768B 或 >512 项写 inlist.txt）均已有单测。
- **`tinyyolov2` 真机 PASS（01:40）**：plan `ba3db60e8170eb07…`（12,250 nodes/10,753 bufs，in-list 3,573 行/213,415 B，split 5 段 3000×4+250）；fresh local PASS（0.016690254/ULP12256/fail0/guard 0/waived476）；device max_abs=0.015150070/ULP12367/fail0，5 段 sync 全 0（总 188.366ms），elapsed 109.23s，rc0/无 fault/health OK；首段 26 conv W416/H18/smem520704 也 PASS。主报告 `m1_tinyyolov2.json`；history `..._device_pass_0142_ba3db60e8170.json`、`..._local_pass_0140_...`；旧 fail 0102/0110 保留。
- **`super_resolution` 真机 PASS（01:42）**：plan `baa804278ab7…`（6519 nodes，split 3 段 3000/3000/519）；device max_abs=0.001935482/ULP6455/nz942/fail0，sync 40.776/47.155/25.063ms 均 0，elapsed 9.37s，health OK；旧 16:04 单图 PASS 保留；主报告 `m1_super_resolution.json`；history `..._device_pass_0142_baa804278ab7.json`。
- **`googlenet` FAIL（01:43，停止不重试）**：plan `efade60954c9…`（5283 nodes，split 2 段）；首段 `StreamSync=10/DeviceSync=10` 3806.405ms→`graph run failed rc=8`，elapsed 17.60s；无 fault/无输出/健康/快照不变。主报告 `m1_googlenet.json` device/fail；history fail_0143 + evidence、local history 保留；sidecar `/tmp/xmnpu_m1_queue_0133/googlenet/device_summary_20261222_014258.json`，device.log 14252 行。离线首段：DemoAdd 2478/fmaF32 288（全 LRN：len 262080×144、200704×72、77952×72）/gatherHalf 162（K56×9 等 ≤64）/convSplitHW 64（K7 W230/smem509952、H8 W64/C64/OC192 K3p1 smem520192 等）/Dense CVT 各4；日志无逐节点/无 dump。疑点：LRN fmaF32 新路径、gather K56、未系统验证 K7 几何；等 kc-ir/kc-asm/kc-conv2 诊断与 lead 放行，单节点 probe 不自行执行。
- **报告刷新**：`inceptionv1` 用 `/tmp/kc_ir_reports/m1_inceptionv1.json` 导入为 local PASS（plan `04536e38…`/5002 nodes/split3000/max_abs0.00021957/ULP5/fail0/guard0/720），标 `waiting_device=true/device_status=waiting_device`，旧 blocked 报告备份 `m1_inceptionv1_history_blocked_1725.json`；`efficientnet_lite4` 仍 blocked（Transpose x1/grouped Conv）。18 主报告状态见 `m1-report.md` §1.2/§21。

## 13. googlenet 根因落盘与 18 模型 asm_param 扫描（2026-12-22 02:10）

- **根因（lead/kc-ir 02:04）**：LRN 展开的 `fmaF32Kernel` 大 len 标量循环超时（57.8M 元素 → >~3.8s → StreamSync=10），已在 `m1_googlenet.json` 写 `root_cause`（保留 device/fail、`summary.local_pass=true`）并在 `m1-report.md` §22.1 记录；不重试 efade609 原 plan。
- **静态扫描（14 个有 plan 模型；4 个无 plan）**：仅 `googlenet`（313 asm/57,812,791 元素）与 `inceptionv1`（312 fmaF32/55,765,815 元素，同为 LRN×2）出现 LRN 大 len；`ultraface_rfb320` 25 个 fmaF32 节点（max 70720、总 813,280，来自 Softmax）为中等风险；`densenet121` 已有 device PASS（scaleF32U64 3 个 >4096），`candy/mosaic` InstanceNorm 975 短 fma（max 128、总 104,000）低风险；其余 0 或 ≤1280；`clampFmaF32Kernel` 全 0。无 plan：efficientnet_lite4 blocked、mobilenetv2_int8/shufflenetv2_int8/tinyyolov3 local fail。
- **下一步**：`inceptionv1` 已标 `static_asm_param_risk` 且禁止在 LRN 向量化前上机；所有整图设备队列交由 lead 放行；等 kc-ir/kc-asm 向量化 LRN → 重编 googlenet/inceptionv1 local PASS → 按 lead 放行顺序 googlenet 最优先，然后 ultraface/shufflenet/candy/mosaic/inceptionv1。M1 gate 5/5 保持；15 v1 目标若 googlenet/inceptionv1/其余待设备均过可满 15。
- **局限**：扫描的是主报告绑定的现有 plan（未重编、工具版本各异）；blocked/fail 模型无 plan；不改 tools，不触设备，无 git 提交。

## 14. 最终队列 0301 与 15/18 真机 PASS（2026-12-22 03:30）

- **总表**：见 `notes/xmnpu-m1-report.md` §23（18 注册模型全表、plan sha、nodes/split/in-list、device max_abs/ULP/fail、证据与 mosaic 容差说明）；机器可读状态见 `models/models.json` 的 `e2e`/`e2e_summary` 与 `models/reports/m1_<id>.json`。
- **测试/冻结**：`tools/test_xmnpu_e2e_model.py` **27/27 PASS**；队列 0301 快照 `/tmp/xmnpu_m1_queue_0301/tool_snapshot.json`，wrapper `/tmp/xmnpu_m1_queue_0301/run_queue_guarded.py`；`tools/xmnpu_tilegen.py` 属 kc-ir P2 沙箱不参与编译/runner，按 lead 03:06 纳入快照并设 ignore/record-only；`notes/` 同步 record-only；运行时依赖（tools 生产文件/models/artifacts）严格不变才放行；每模型 fresh local + preflight `--allow-waiver` errors0（白名单 PLAN_LARGE_INSTANTIATE warning 仅提示 auto-split）；device 持 `.devlock`、timeout150、单次、前后 health/snapshot OK、无 fault、Launch/Stream/DeviceSync=0。
- **关键修复回归证据**：googlenet LRN fmaF32→`elem_affine_f32` 向量化后 plan `0fd768a7` 两段 PASS（旧 efade609 01:43 StreamSync=10 history 保留）；inceptionv1 同修复后 `92381185` 两段 PASS；tinyyolov2 `_POOL_GATHER_K_MAX` 64→新 plan `ba3db60e` 5 段 + `--in-list` 3573 行 PASS（首段 conv W416/smem520704 真机通过）；mobilenetv2 auto-split 4 段 PASS；candy/mosaic InstanceNorm width_pad/8 段 in-list 通过，mosaic 按声明容差 atol .6/rtol .02 `fail_count=0`（max_abs 1.043999 非缺陷，见报告 §23.1）；ultraface/ shufflenetv2 / efficientnet_lite4 全部单次 PASS。
- **非目标 3 个**：`tinyyolov3`（Loop/NMS 非 v1）、`mobilenetv2_int8`、`shufflenetv2_int8`（P1 二期）均为 local/fail 编译 blocker，不计入 15 个 f16 目标；所有历史失败证据（squeeze 16:56 NaN、resnet 三次 fail、tinyyolov2 0102/0110、mobilenetv2 rc139、googlenet fail_0143、inceptionv1 blocked 等）保留在 `models/reports` history/sidecar。
- **下一步（按 lead 03:30 指令，不触设备）**：留设备空闲；等 kc-asm task-74 Phase1（densenet121 n551/n891/n1501 scale_f32→tile_pointwise ELF，plan sha 变，旧 `1972129a` 不复用）落盘并通过 kc-guard 复核后，lead 通知 → 重编 densenet121 → local+preflight `--allow-waiver` → 单次真机复验（原队列流程）；之后若 lead 统一排 P2 探针窗口再执行 kc-elem task-75；当前不做额外设备实验、不改生产工具、不 git 提交。

- **03:42 Phase1 试跑报告事件（03:52 归档）**：kc-conv2 验证 task-74 Phase1 时默认写入覆盖 `m1_densenet121.json`（新 plan `0ab231787ced`，local PASS、guard 4 errors：`tile_pointwise_f32.elf` SHA 未登记）；kc-model 已将 trial 报告归档为 `m1_densenet121_history_local_phase1_guard_unregistered_0342_0ab231787ced.json`，并从 history 恢复主报告为 device PASS `1972129a`。不重试旧 plan；等 kc-guard 登记 + lead 通知后重编 densenet121 新 plan→local+preflight→单次真机；当前无设备操作。

## 15. densenet121 Phase1 新 plan 真机复验 PASS（2026-12-22 04:11）

- **背景**：kc-asm task-74 Phase1 将 densenet121 3 个 >4096 scale_f32 节点改为 `tile_pointwise_f32.elf`（已由 kc-guard 04:02 登记，sha `192de77ff9f2509b…`）；kc-conv2 04:05 local PASS（`--local-only --no-report`，plan `0ab231787ced5737…`，4,353,095B，3×tile + 1×asm_param，local max_abs .02159214/ULP11634/fail0）。lead 04:07 放行单次真机复验。
- **冻结/预检**：queue `/tmp/xmnpu_m1_queue_0408`；`PYTHONHASHSEED=0` 冻结 **573 文件**快照（`guard.py` sha16 `5d6b9715…`、`graph_compiler.py` `a9d7c6e0…`、`lowering.py` `50796e92…`、`ops.py` `6d8de8c9…`、`kernels_vecpoint.py` `b7f0fe23…`、`e2e_model.py` `1b723883…`）；`before/at-device/after` 严格快照均不变、`03:42` 后无工具写入。fresh local PASS：plan sha `0ab231787ced57375f9404ec5599e8f1c8709469e9b8b4c6611d32e5b0feb7c6`、4,353,095B、8042 nodes、split 3000（3 段）、**in-list 671 项**（45,103B，sha `227cfcf9…`）；guard errors=0/waived=674/warnings=1（自动 split 提示 `PLAN_LARGE_INSTANTIATE`）/ELFs=11、staging ok。
- **真机**：`.devlock`、远端 timeout 120s、总 round 180s；device `rc=0/timeout=False/fault=False`；3 段 sync 全 0（64.278/54.867/32.459ms，合计 151.604ms；instantiate 419.719/467.788/298.976ms，合计 1186.483ms；elapsed 31.94s）；**device PASS max_abs=0.023545265 / ULP 10554 / fail0 / close_frac 1.0**；输出与 01:01 旧 plan 完全一致（device output sha256 `0edc800c…`；Phase1 仅替换执行路径），前后 health OK、boot_id `26dedf3e…` 连续、无重启；主报告 `models/reports/m1_densenet121.json`（sha16 `ff882f24e3375342`）；新 history `m1_densenet121_history_device_pass_0411_0ab231787ced.json`、fresh local history `..._local_pass_0410_0ab231787ced.json`，旧 `1972129a` device pass/fail 与 03:42 trial 历史全部保留；sidecar `/tmp/xmnpu_m1_queue_0408/densenet121/device_summary_20261222_041038.json`。
- **收尾**：`models/models.json` 的 densenet121 e2e plan_sha256=`0ab231787ced57375f9404ec5599e8f1c8709469e9b8b4c6611d32e5b0feb7c6`、in_list=true/entries 671；`e2e_summary.phase1_status.status=complete_device_pass`；15 device PASS / 3 local fail 计数不变；`test_xmnpu_e2e_model.py` 27/27 PASS。后续设备窗口（P2 探针 kc-elem task-75 / kc-ir 集成 local-only 验证）等 lead 通知。

## 16. P4 base-15 真机队列与 int8 P1-d 口径（2026-12-22 10:36）

- **P4 队列 15/15 PASS**：`tools/xmnpu_p4_queue.py` 以 selective 475 文件快照（`/tmp/xmnpu_p4_freeze_1012/snapshot.json`，`e27e5145cd6ecac0`）在 10:08:52–10:18:29 串行执行；每模型 fresh local preflight + staging/plan sha 断言 + `.devlock`/timeout150/单次/前后 health + 快照；32 次快照检查不变，boot_id 连续，无 fault/timeout，Sync 全 0；`m1_*` 主报告未覆盖。报告 `models/reports/p4_device_20261222_100852.json` + `p4_device_bench_20261222_100852.json`（plan bytes sum 88,092,436；all_steps 367.387s；device_core 28,720.175ms；最慢 tinyyolov2 110.89s、efficientnet_lite4 83.05s、mosaic 35.27s、candy 34.63s、densenet121 26.27s）。
- **最新 tileir 两条**：densenet121 `74a6edaf405d79e0…`（4,357,751B, 8042/3000, tile_elf `tile_861b64d7bd92.elf` 235,800B sha `ceb5e531…`, device .023545/ULP1372/0, 26.27s）；googlenet `b89729e8766096dc…`（3,071,933B, 5283/3000, tile_elf `tile_c28ec5ad19bc.elf` 37,144B sha `7bbb9027…`, device .00049862/ULP6/0, 11.81s）。其余 13 模型 off 计划未变；`m1_*` 主报告与 `models.json e2e` 已同步（10:30；googlenet/densenet e2e 从旧 tileir/off 旧 sha 更新到上述）。
- **int8（lead 最终口径）**：两模型 = `P1-d semantic local PASS; compile/device pending (E_INT8_COMPILE_NOTIMPL)`，非 M1 真机 PASS、非 e2e local PASS。`test_xmnpu_onnx_int8.py` 2/2 PASS（mobile 69 nodes/13.5/434.4ms；shuffle 189/9.0/185.8ms；ReferenceEvaluator/int32 `.ref.npz`、0/1000 mismatch、max_abs 0）；e2e `--local-only`/`--dry-run` 报 `E_COMPILE_ERROR: [E_INT8_COMPILE_NOTIMPL] op=quant_u8_f32`（有意 refuse、无假 plan）。`m1_*_int8.json` 新增 `p1d_semantic_local`/`status_text`（保留旧 golden migration/status=fail/blockers 更新为 E_INT8_COMPILE_NOTIMPL）；`models.json` 计数：device_pass 15 / p1d_semantic_local_pass_compile_pending 2 / local_fail 1 (tinyyolov3) / blocked 0。
- **框架/测试**：`test_xmnpu_bench.py` 6/6、`test_xmnpu_p4_queue.py` 13/13、`test_xmnpu_robustness.py` 23/23、`test_xmnpu_model_lib.py` 8/8、`test_xmnpu_onnx_int8.py` 2/2、`test_xmnpu_e2e_model.py` 27/27（冻结前最后全跑）。P4 gate 缺项：SDK/README/最终交付由 lead 统筹；P3 优化对照队列 task-88 准备中（与 kc-p3 对齐，先离线 dry-run，不触设备）。
- **下一步**：task-88 与 kc-p3 对齐候选清单/队列设计（base/opt/memplan/conv_affine/autosplit，候选 6 模型，独立报告前缀，不覆盖 m1/p4 base 报告），等 kc-elem GC row_fallback 集成稳定 + lead 设备窗口批准；当前不触设备、不改 int8/生产验证逻辑、无 git 提交。
