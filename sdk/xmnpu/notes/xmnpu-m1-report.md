# xmnpu M1 端到端验收报告（完成：15/18 真机 PASS，M1 gate 5/5；P4 base-15 队列 15/15 PASS）

> 更新时间：2026-12-22 10:36（kc-model）。**最新最终结论（P4 base-15 真机队列 10:08:52–10:18:29 完成 15/15 PASS，exit 0；报告 `models/reports/p4_device_20261222_100852.json`、bench `p4_device_bench_20261222_100852.json`；M1 gate 5/5；15 v1 f16 全部真机 PASS；两 int8 = P1-d semantic local PASS; compile/device pending (E_INT8_COMPILE_NOTIMPL)，非真机/e2e PASS；tinyyolov3 = v1 非目标 local fail；无未解决 device fail）**——详见 §25。
> - P4 队列使用选择性冻结快照 `/tmp/xmnpu_p4_freeze_1012/snapshot.json`（475 files, sha `e27e5145cd6ecac0`）；32 次快照检查不变、health OK、boot_id 连续、0 fail/timeout/fault；覆盖 `googlenet` **tileir** `b89729e8…`、`densenet121` **tileir** `74a6edaf…`；其余 13 为 off。`m1_*` 主报告未覆盖，证据/timings 在 P4 报告与 `notes/xmnpu-p4-device-queue.md` §7、`notes/xmnpu-p4-bench.md` §7。
> - `models/models.json`（10:30 更新）：15 个 device_pass + 2 个 `p1d_semantic_local_pass_compile_pending` + 1 个 local_fail（tinyyolov3），blocked 0；`e2e` 逐项同步主报告（含 densenet/googlenet tileir plan/tile_elf、int8 p1d 字段），`e2e_summary.p4_device_queue` 记录 15/15 PASS。
>
> **历史快照（2026-12-22 04:15，保留；其中 googlenet `0fd768a7`/densenet `0ab231787ced` 等旧 plan 已被后续 tileir/P4 结果取代）**：
>
> **历史结论（队列 0301 完成全部 10 模型真机验证；densenet121 Phase1 于 04:11 新 plan `0ab231787ced` 复验真机 PASS；M1 gate 5/5；15 个 v1 f16 模型真机 PASS = 15/18；剩余 3 个为非 v1/P1 二期 local fail，无未解决 device fail）**：
> - **M1 gate 5/5 真机 PASS**：`mnist` `5c650c47…`、`super_resolution` `baa80427…`（split 3 段）、`mobilenetv2` `04a6102f…`（4 段）、`squeezenet11` `8629fa11…`、`resnet18_v2` `1c7db427…`。
> - **最终设备队列 10 个模型全部 PASS**（均经 lead 放行、冻结快照、fresh local+preflight `--allow-waiver`、持 `.devlock`、远端 timeout、单次、前后健康检查、无 fault、Sync=0、strict 快照不变）：`densenet121` `0ab231787ced`（Phase1 tile_pointwise；04:11 复验 PASS，in-list 671/3 段）、`tinyyolov2` `ba3db60e`（5 段+in-list）、`emotion_ferplus` `feb34737`、`googlenet` `0fd768a7`（LRN 向量化修复后 2 段、0.0004986/6/0）、`inceptionv1` `92381185`（同 LRN 修复后 2 段、0.0002196/5/0）、`ultraface_rfb320` `cfb7fb4f`（双输出 max .000890）、`candy` `b17438ef`（8 段、声明 atol=.6: .565681/fail0）、`mosaic` `d47526af`（8 段、声明 atol=.6: **1.043999/fail0**，按 lead 容差裁决相对/atol 门禁通过、非缺陷）、`shufflenetv2` `dca6d03b`、`efficientnet_lite4` `38d3cee1`（13 段/in-list 1682、30.68MB）。
> - **18 主报告（03:35 核对）**：**device/pass 15** = 上述 M1 5 个 + densenet121/tinyyolov2/emotion_ferplus/googlenet/inceptionv1/ultraface_rfb320/candy/mosaic/shufflenetv2/efficientnet_lite4；**local/fail 3** = `tinyyolov3`（v1 非目标 Loop/NMS）、`mobilenetv2_int8`、`shufflenetv2_int8`（P1 二期）；**blocked 0**。15 个 v1 f16 目标全部真机 PASS（M1 gate 5/5）。
> - **证据/历史**：所有旧 fail/旧 plan/旧 local PASS 证据保留在 `models/reports/m1_*_history_*.json` 与 `/tmp/xmnpu_m1_queue_*` sidecar；主报告为最新 PASS（`models/reports/m1_<id>.json`）；`models/models.json` 已增加 `e2e` 权威状态字段并保留 P0 tolerance/oracle/golden 字段；`notes/xmnpu-model-catalog.md` 与 `notes/xmnpu-m1-smoke.md` 同步。细节见 §23。
> - **测试/合规**：`tools/test_xmnpu_e2e_model.py` 27/27 PASS；全队列快照依赖严格未变（`notes/`、`tools/xmnpu_tilegen.py` 等沙箱仅 record-only，未参与编译/runner）；本代理未修改生产 lowering/convgen/guard/compile/GC，无 git 提交。设备 03:28 后仅执行两次 lead 放行的单次复验：04:11 `densenet121` Phase1 `0ab231787ced` PASS（573 文件快照严格不变、03:42 后无工具写入；`tools/xmnpu_guard.py` 04:02 + `xmnpu_graph_compiler.py` 03:42 + `xmnpu_kernels_vecpoint.py` 03:37 已冻结）；当前设备空闲。
>
> **历史快照（2026-12-22 01:30，保留）**：
> - **M1 目标 5/5 真机证据达标（lead 01:18 确认）**：`mnist` `5c650c47…` 新真机 PASS（01:16，max_abs=0.00485265 / ULP 10 / fail 0，单图 49 节点，instantiate 6.967ms/sync 1.494ms/elapsed 1.77s）；`super_resolution` `baa80427…` 旧单图 16:04 真机 PASS（max_abs=0.001935482 / fail 0；新 split 路径待 kc-ir 定位 tinyyolov2 后重验）；`resnet18_v2` `1c7db427…` 真机 PASS（max_abs=0.01482773 / ULP 458 / fail 0）；`squeezenet11` `8629fa11…` 真机 PASS（max_abs=0.01914954 / ULP 121 / fail 0）；`mobilenetv2` `04a6102f…` 真机 PASS（自动 split 4 段，max_abs=0.040369987 / ULP 15115 / fail 0）。
> - **扩展真机 PASS**：`densenet121` `1972129a…`（max_abs=0.023545265 / ULP 10554 / fail 0，split 3 段）、`emotion_ferplus` `feb34737…`（max_abs=0.00165303 / ULP 46 / fail 0，单图 937 节点，instantiate 98.459ms/sync 14.673ms/elapsed 6.01s）。
> - **暂停/待处理**：`tinyyolov2` `25dc0034…`（split 3000 第一段 `StreamSync=10/DeviceSync=10`、3807.640ms→rc8；无 fault、无输出、设备健康无重启；队列已停，等 kc-ir/kc-conv2 根因）；`super_resolution` split 重验、`googlenet`（**主报告已刷新：local PASS `efade609…`/5283 nodes、max_abs=0.0004986/ULP6/fail0、guard 0/698、staging split=3000/in_file_count=282，waiting device**）及 kc-ir 解锁模型待 lead 放行。
> - **测试/冻结**：`tools/test_xmnpu_e2e_model.py` **27/27 PASS**（含 lead in-list 修复，01:07）；375 文件快照全程一致；未改生产 lowering/convgen/guard/compile/GC（lead 仅改 e2e/test + in-list），无 git 提交。
> - **18 模型主报告现状（01:30 核对，含 googlenet 刷新）**：device/pass **6**（mnist、mobilenetv2、squeezenet11、resnet18_v2、densenet121、emotion_ferplus）；local/pass **6**（super_resolution、googlenet、ultraface_rfb320、shufflenetv2、candy、mosaic）；device/fail **1**（tinyyolov2）；local/blocked **2**（inceptionv1 LRN、efficientnet_lite4 Transpose）；local/fail **3**（tinyyolov3 Loop、mobilenetv2_int8、shufflenetv2_int8；非 v1 诊断/P1 二期）。历史 `m1_googlenet_history_blocked_1725.json` 保留旧 blocked 报告；googlenet 主报告标注 `waiting_device=true / device_status=waiting_device`。
> - 设备操作均经 lead 放行：每模型 fresh 快照、持 `.devlock`、远端 timeout、单次、失败停队列不重试、前后健康检查（boot_id `26dedf3e…` 连续）；只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`。
>
> **历史快照（2026-12-22 00:47，保留；详见 §18–§19）**：
> - 全量 width_pad 后新冻结队列 0036（25/25 测试、candy/mosaic 容差方案 A 已落盘）：
>   ① `squeezenet11` `8629fa11…`（1,357,014 B/938 buf）**真机 PASS**：device max_abs=0.01914954、max_ulp=121、fail=0，rc=0/无 fault，前后健康 OK；本地 max_abs=0.0152433/guard 0/waived 586；主报告 `models/reports/m1_squeezenet11.json`，历史 `m1_squeezenet11_history_device_pass_0038_8629fa11a099.json`。
>   ② `resnet18_v2` `1c7db427…`（2,197,441 B/864 buf）**真机 PASS**：device max_abs=0.01482773、max_ulp=458、fail=0，rc=0/无 fault，前后健康 OK；本地 guard 0/waived 608；主报告 `m1_resnet18_v2.json`，历史 `m1_resnet18_v2_history_device_pass_0038_1c7db427d821.json`。
>   ③ `mobilenetv2` `04a6102f…`（6,862,858 B/2726 buf）本地 PASS（max_abs=0.0423231/fail0/guard 0/waived 608/staging ok），但设备 **runner SIGSEGV rc=139（SAFETY_STOP，非数值）**：
>      health before/pre/after 全部 OK（boot_id `26dedf3e…` 不变、无重启、su root 正常）；stdout 停在 `instantiate: graph nodes=11380 (segment 0..11379)`，stderr `Fatal signal 11 (SIGSEGV, SEGV_MAPERR), fault addr 0x48`；未进入执行/sync。队列立即停止，余下 5 模型（densenet121/tinyyolov2/emotion_ferplus/mnist/super_resolution）未跑。
>      主报告 `m1_mobilenetv2.json`（device/fail），历史 `m1_mobilenetv2_history_device_fail_0039_04a6102f86d8.json` + `..._0039_evidence.json`，sidecar `/tmp/xmnpu_m1_queue_0036/mobilenetv2/device_summary_20261222_003903.json`。
> - mobilenetv2 rc=139 离线根因线索：已知 libxnumd 单次 `midaGraphInstantiate` 节点上限（`notes/xmnpu-fsr402-fast.md` §9.1：7081 OK/7082 FAIL、最稳 ≤3000 节点；`--split-nodes` 分片可用但 E2E runner 未传）。本模型 kgraph 11380 节点远超上限。等待 lead/kc-conv2/kc-ir 决定自动 `--split-nodes 3000 --no-inspect`、减少节点或调整队列；本代理不改 tools、不重试设备。
> - 测试：`tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py` **25/25 PASS**（00:46，kc-ir 容差方案 A 落盘后）；冻结 375 文件快照未变，设备已释放。
>
> **历史快照（2026-12-21 23:28，保留）**：18 模型注册表与本地闭环可用（`tools/test_xmnpu_e2e_model.py` **23/23**）。
> **本地 10/18 PASS**（`PYTHONHASHSEED=0`，主报告见 §15）：M1 `mnist`/`super_resolution`/`mobilenetv2`/`squeezenet11`/`resnet18_v2`
> + `densenet121`/`emotion_ferplus`/`tinyyolov2`/`ultraface_rfb320`/`shufflenetv2`；其余 5 个 blocked
> （candy/mosaic：InstanceNormalization；googlenet/inceptionv1：LRN；efficientnet_lite4：Conv）、2 个 int8 与 `tinyyolov3` 为非 v1 诊断。
> **真机证据（保留文件，不因主报告刷新丢失）**：`mnist`（18:30 plan `e98a2f86…`，max_abs=0.00485265 / fail 0 / 无 fault）与
> `super_resolution`（16:04 plan `baa80427…`）**PASS**；`squeezenet11`（16:56 plan `34fd892c…`，全 NaN，无 fault）与
> `resnet18_v2`（18:31 `2db3be5a…` fail 976/1000 max_abs=5.967；20:50 `ad2ea1cf…` fail 960/1000 max_abs=3.2763；
> **22:50 `11c443dc…` fail 850/1000 max_abs=1.13903**；三次均无 fault、设备健康）**FAIL**。所有历史设备证据保存在
> `models/reports/m1_*_history_device_{pass,fail}_*.json`（最新 resnet 失败证据 `m1_resnet18_v2_history_device_fail_2252_11c443dc4faa.json`
> 与 `..._2252_evidence.json`）。
> **22:50 失败归因（23:24 kc-conv2 确认）**：stock `convSplitHW` 在 OH=11、OW=14（W 非 16 对齐）且 OC>256 时，把输出第 10 行（OH-1）
> 覆盖进权重 smem 的 C-block0 → OC≥192 权重污染（C 无关；H10/H3、W13、W16、OC≤256、width_pad→W16 均通过）。与 11c443dc 真机 dump 对拍一致：
> 首坏层 `v_resnetv22_stage4_conv2_fwd`（K1 s2 C256→OC512 H=W14，行分块 11+3）；OC0–191 本地≈设备，OC192–511 err RMS≈0.008 / max 0.0674，
> chunk1（OH=3）clean；本地 C-block0 贡献拟合系数≈0.19。规避候选：K=1 也 width_pad W14→16（行分块 10+4）或 OC 分块≤256；kc-conv2 正在本地对拍。
> **当前真机暂停**：22:50 队列第一项 resnet18_v2 仍 FAIL 后立即停止；`squeezenet11` 当前本地 plan `a4a3fd39…`、`mobilenetv2`（`edd47e1f…`）等
> 后续项未执行、未重试 11c443dc，等 kc-conv2 新 plan 与 lead 放行。旧 18:31 根因是 stock `convSplitHW` 几何 bug（`stage1_conv0_fwd`）；
> 20:50→11c443dc 的 K=1 width_pad 门控漏网（`stage2_conv2`/`stage3_conv2`）已由 kc-conv2 修复，详见 `notes/xmnpu-conv-geometry.md` §10 与本文件 §17。
> `squeezenet11` 16:56 全 NaN 根因（conv9/conv12 unsafe 几何 → conv13 溢出 qNaN）已由 kc-ir §9 归因；其当前 local plan 尚未上机。
> 21:49 blocked 模型重扫（临时目录，未覆盖正式报告）：candy/mosaic 已仅缺 InstanceNormalization x1；googlenet/inceptionv1 仅缺 LRN x1；
> efficientnet_lite4 仍缺 Conv x1。`mobilenetv2`/`densenet121`/`tinyyolov2`/`emotion_ferplus` 等 local PASS 待 lead 设备窗口。
> 本文件为汇总验收证据；框架说明/操作细节见 `notes/xmnpu-m1-smoke.md`。
> 设备操作均经 lead 放行、单次、持 `.devlock` + 远端 `timeout`，只写 `/data/local/tmp/fsr4_npu` 与 `/tmp`，失败不重试。

## 1. 模型清单与当前结论

### 1.1 M1 五个目标模型（2026-12-22 03:30：M1 gate 5/5 PASS）

> 当前 `models/reports/m1_<id>.json` 为最新设备主报告或 local PASS 报告；所有历史失败/旧 PASS 证据另存 `m1_*_history_*.json` 保留。

| 模型 | 当前主报告（mode / 结果） | 真机证据（冻结/放行 sha） | 报告 / 备注 |
|---|---|---|---|
| `mnist` | **device PASS** max_abs=0.00485265 / ULP 10 / fail 0，plan `5c650c47…` | **PASS**（01:16，`5c650c473905…`；49 节点单图；instantiate 6.967ms/sync 1.494ms/elapsed 1.77s） | `m1_mnist.json`；`m1_mnist_history_device_pass_0116_5c650c473905.json`；旧 18:30 `e98a2f86…` PASS 历史保留 |
| `super_resolution` | **device PASS**（新 split）max_abs=0.001935482 / ULP 6455（nz 942）/ fail 0，plan `baa80427…` | **PASS**（01:42，`baa80427…`；split 3000=3 段 3000/3000/519；sync 40.776/47.155/25.063ms 均 0，elapsed 9.37s；旧 16:04 单图 PASS 保留） | `m1_super_resolution.json`；`m1_super_resolution_history_device_pass_0142_baa804278ab7.json`；旧 `..._device_pass_1604.json` 保留 |
| `mobilenetv2` | **device PASS** max_abs=0.040369987 / ULP 15115 / fail 0，plan `04a6102f…` | **PASS**（00:55，`04a6102f86d8…`；自动 split 4 段 3000/3000/3000/2380；instantiate 458.351/469.102/467.902/352.104ms，sync 均 0；elapsed 24.337s） | `m1_mobilenetv2.json`；`m1_mobilenetv2_history_device_pass_0056_04a6102f86d8.json`；旧 rc139 fail 历史保留 |
| `squeezenet11` | **device PASS** max_abs=0.01914954 / ULP 121 / fail 0，plan `8629fa11…` | **PASS**（00:38，`8629fa11a099…`；单图；instantiate 273.962ms/sync 49.266ms/elapsed 6.03s） | `m1_squeezenet11.json`；`m1_squeezenet11_history_device_pass_0038_8629fa11a099.json`；旧 16:56 全 NaN fail 历史保留 |
| `resnet18_v2` | **device PASS** max_abs=0.014827728 / ULP 458 / fail 0，plan `1c7db427…` | **PASS**（00:38，`1c7db427d821…`；单图；instantiate 450.778ms/sync 56.417ms/elapsed 10.72s） | `m1_resnet18_v2.json`；`m1_resnet18_v2_history_device_pass_0038_1c7db427d821.json`；历史 fail 1831/2050/2252 保留 |

- 历史真机证据链：mnist 18:30 PASS；super_resolution 16:04 PASS；squeezenet11 首次 16:56 NaN FAIL→00:38 PASS；resnet18_v2 18:31/20:50/22:50 三次 FAIL→23:44 `47856198…` PASS→00:38 `1c7db427…` PASS；mobilenetv2 00:39 rc139 SIGSEGV（无 NPU 执行）→00:55 自动 split PASS。
- 当前主报告中的旧失败/旧本地记录已由最新设备 PASS 覆盖但历史文件完整保留；设备证据均可追溯到 `/tmp/xmnpu_m1_queue_*` sidecar。

### 1.2 当前报告统计（2026-12-22 03:35 核对；18 个主报告）

- 主报告 `models/reports/m1_<id>.json`：**device/pass 15**（`mnist`、`super_resolution`、`mobilenetv2`、`squeezenet11`、`resnet18_v2`、`densenet121`、`emotion_ferplus`、`tinyyolov2`、`googlenet`、`inceptionv1`、`ultraface_rfb320`、`candy`、`mosaic`、`shufflenetv2`、`efficientnet_lite4`）；**local/fail 3**（`mobilenetv2_int8`、`shufflenetv2_int8`、`tinyyolov3`，非 v1/P1 二期）；**blocked 0；device/fail 0**。
- 15 个 v1 f16 目标 = **15 device PASS**（M1 gate 5/5 完整）；历史旧 fail 报告（resnet18_v2 三次、squeezenet11 16:56、tinyyolov2 01:09、mobilenetv2 rc139、googlenet LRN 超时等）均作为 `m1_*_history_*` 保留，主报告为最新 PASS。
- 明细 plan sha / nodes / split / `max_abs` / ULP / 报告路径见 §23 全表；报告与 `models/models.json` 的 `e2e` 字段为最终机器可读状态。

## 2. `mnist` 证据

- 模型/输入：`models/prepared/mnist.onnx` sha256 `d50d717f86c12bcc125c54890e346879ac8b3d40247bc2d60f284834a87ce43e`；
  输入 `Input3 [1,1,28,28]` f32 → 物理 NHWC f16 `[1,28,28,16]`；输出 `Plus214_Output_0 [1,10]`。
- **当前冻结 plan**（16:30 local，`PYTHONHASHSEED=0`）：24,400 B，sha256
  `e98a2f863d763f978069380fedb9fbbe461557dd22d8960e328d536e803d4d97`；45 nodes / 59 bufs；
   staging 1 input + 11 hex consts（12 个 `--in-file`，`unbound=[]`）；local max_abs=0.0058292、ULP 10、fail 0；
   guard errors=0 / waived=410。
- **当前冻结 plan 真机 PASS（18:30，单次，lead 18:28 放行）**：包装器
  `/tmp/xmnpu_m1_freeze_1822/run_device_guarded.py mnist`（冻结哈希校验 + fresh local precheck + 持 `.devlock` + 远端
  `timeout 60` + 前后健康检查）；runner **rc=0**、timeout=false、`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`
  （launch+sync 1.527 ms、instantiate 7.762 ms）；device vs golden **PASS**
  max_abs=**0.004852652549743652**、max_ulp=10、fail_count=0、close_frac=1.0（tol 0.02/0.02）；
  设备健康 before/pre-device/after 均 ok（boot_id `26dedf3e-…` 不变、root uid=0、uptime 3 days 14:40、MemAvailable
  8.06 GB 左右）。报告 `models/reports/m1_mnist.json`（mode=device, status=pass, plan sha `e98a2f86…`）；
  sidecar `/tmp/xmnpu_m1_freeze_1822/device_runs/mnist/device_summary_20261221_183041.json`，
  console `/tmp/xmnpu_m1_freeze_1822/device_mnist_console.log`；现场 `/tmp/xmnpu_m1_freeze_1822/device_runs/mnist/`。
- **历史真机 PASS**（14:35，旧 plan `b983ceb1ea007b7450b4297ba39a96db98a14db7a013f9ddb91910a560bb10c3`，24,400 B，seed=0）：
  单次运行 rc=0、timeout=false、run 步 0.136 s；device vs golden max_abs=0.00485265、max_ulp=10、fail 0，
  tolerance 0.02/0.02 `pass_atol_rtol=true`（ULP>2 非零域计数 5，仅报告）。
  现场：`/tmp/xmnpu_m1_e2e_precheck2/mnist/device/device.log`、`/tmp/xmnpu_m1_mnist_device_1.log`。
- 历史失败（14:09）根因已修复：旧 staging 漏 `hex:` 常量（rc=8、`StreamSync=14`，kernel fault/timeout 类，设备自动恢复、
  未重启/未丢 root）；修复后在 14:35 的旧 plan 真机 PASS 验证。详见 `m1-smoke.md` §2.1。

## 3. `super_resolution`：14:37 失败（历史）→ 16:04 真机 PASS（当前）

- **当前真机 PASS（16:04，仅 1 次）**：新 plan 3,240,726 B，sha256
  `baa804278ab745daf6bb05ad5639dc6e78329d2bfe17a2c6637f6e9b428d673d`；plan 6519 nodes / 406 bufs；staging
  1 input + 135 consts + 1 output（`unbound=[]`、`missing_elfs=[]`；5 ELFs）；guard errors=0 / waived=432。
  - 命令：`PYTHONHASHSEED=0 timeout 300 tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models super_resolution --timeout 180 --work-root /tmp/xmnpu_m1_e2e_super_resolution --report-dir models/reports`
  - 设备：runner rc=0、timeout=false、elapsed 3.918 s（instantiate 1117.027 ms；launch+sync 117.271 ms）；
    device vs golden：**PASS** max_abs=0.001935482、fail=0、max_ulp=6455、PSNR=72.1665 dB、mean_abs=1.823e-4；
    output sha256 `71c5e6c9…`；设备健康前后正常（无重启/root 丢失）。
  - 报告：`models/reports/m1_super_resolution.json`（mode=device, status=pass）；现场 `/tmp/xmnpu_m1_e2e_super_resolution/super_resolution/{report.json,device/...}`；驱动日志 `/tmp/xmnpu_m1_sr_rerun.log`。
  - 18:22 最终冻结复核（`PYTHONHASHSEED=0 --local-only`，`/tmp/xmnpu_m1_freeze_1822`）：run1/run2 plan sha 均为
    `baa804…`，local PASS max_abs=0.001935482 / ULP 6519（nz 878）/ fail 0，guard ok errors=0 waived=432，staging ok；
    未重复真机（lead 18:28 决定 superres 不重跑）。
- **历史失败（14:37，旧 plan `dd779709…`，2,788,580 B）**：rc=0、timeout=false、3.255 s，但 device vs golden
  FAIL max_abs=0.8440796、fail=181076/451584（40.1%）、max_ulp=26690、mean_abs=0.03933、corr=0.9888；误差呈
  v15 行周期 9 band 轮廓。staging 117 常量 + 1 输入全部写入且同一 plan 本地 PASS，排除编码/staging。
- **根因与修复**：kc-conv 离线/最小探针（§8）定位 kernel smem 约束应为 `p5+p6+p7 < 0x80000`：
  H=13 OC=64 probe（sum3=554,496 超限）复现行 0..3 损坏，H=13 OC=32（342,528）与 H=12 OC=64（518,144）均 PASS。
  kc-ir/kc-conv 15:49–15:52 落盘到 `xmnpu_lowering._stock_conv_fits` 与 `xmnpu_graph_compiler._conv_mem_check`；
  新 plan row-split 重排（128 conv bands）后真机误差回到本地水平。
- staging 排除证据：旧 plan 352 bufs 中 117 个 `hex:` 常量均对应 `in` buffer、`unbound=[]`；118 个 `--in-file`；
  `device.log` 的 `changed_vs_0x55` 与文件 0x55 字节数逐项吻合；输出 `out_0.bin` 907,264 B（payload 903,168 + 4096 guard）。

## 4. 其余 M1 模型与 `resnet18_v2` / `squeezenet11` 真机 FAIL 现场

### 4.1 `resnet18_v2` 真机 FAIL（18:31，单次，队列已停止）

> 19:52 根因已由 kc-ir 单节点复现：stock `convSplitHW` 几何 bug（见 §12）；下方为 18:31 现场与 18:56 首轮 FNV 记录。

- **当前冻结 plan**：1,920,555 B，sha256 `2db3be5a7aca94333f647b23f1125cc61f353c172747a32dec4ba8e128657417`；
  2826 nodes / 809 bufs；emitted 906 / ir 69；lowering stats：folded_bn 9、conv_stock 21、row_split 7、convgen 13、
  gemm_fused_conv 1、pool_node 2、tile_ops 56、copy2d 42、gather 0、consts 35、dense_cvt 20、hex_bytes 17,162,208、
  legacy_inputs 94；ELF 9 个（含 `dense_cvt.elf`、`demo_add_f32_mul.elf`、`demo_add_f32_add.elf`，以及
  `convSplitHW.elf`、`demo_add_f16_copy/add/max.elf`、`elf30_gatherFloat.elf`、`asm_param.elf`）。
  `PYTHONHASHSEED=0` 冻结双跑（`/tmp/xmnpu_m1_freeze_1822/run1|run2/resnet18_v2`）plan sha 完全一致；
  fresh precheck（18:30:57）：local **PASS** max_abs=0.014827728、ULP 1581（nz 586）、fail 0；
  guard ok errors=0 warnings=0 waived=608 / missing_unwaived=0（targets=10 / ELFs=9）；staging ok 1 input + 131 consts
  + 1 output、266 runner args、`unbound_in_buffers=[]`、`missing_elfs=[]`。
- **真机（18:30:57–18:31:11，lead 18:28 放行，仅 1 次）**：包装器 `/tmp/xmnpu_m1_freeze_1822/run_device_guarded.py resnet18_v2`
  （冻结哈希 before/at-device/after 全部一致；`lowering a9f3be86…`、`compile 4b884f8a…`、`convgen 4560b34f…`、
  `GC 27f55627…` 等 9 个工具均未变）；跑前/at-device/后健康检查均 ok：boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`
  不变、root uid=0、uptime 3 days 14:40、MemAvailable 8.06/8.05/8.09 GB；未重启、未丢 root。
  - 执行：runner rc=0、timeout=false、无 fault（`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`；launch+sync 54.818 ms；
    instantiate 373.955 ms；device.log 147 steps、1,107,916 B；无 stderr）。
  - 输出比较 **FAIL**：logical `resnetv22_dense0_fwd` `[1,1000]` f16，**fail_count=976/1000**、mismatch=976、
    close_frac=0.024、max_abs=**5.96745091676712**、max_ulp=32944；logical 1000 个输出全 finite（无 NaN/Inf），
    min=-6.5078125、max=+12.2265625、mean_abs=1.8587（golden min=-4.8431、max=+6.5272）；
    与 golden corr=**0.6956868**；argmax 仍为 **904**（同 golden），top5 golden `[904,644,556,811,619]`
    vs device `[904,794,556,669,599]`；误差整体放大/错乱，非单纯尺度或转置；输出尾部 2000..2047 为 0、2048..4095 为 `0x55` guard。
  - 物理输出：实际拉回 `out_0.bin` 4096 B，sha256
    `986ce4c34cdb1a5f8040664b5589af410441b1ccbcfe5841da8a201906b903a1`（logical 前 2000 B 的 sha256
    `6c80a38d7fec64b77305894d5c7ec513724079fbeb2caed6d895dca00ef47046` 与报告 `checks.device.outputs[*].sha256` 一致）；
    u16 物理布局：words 0..999=输出（finite，数值错），1000..1007=`0x0000`（payload_bytes=2016 的 8 个 pad），
    1008..1023=`0x0000`（16 个 fill），1024..2047=`0x5555`（1024 words guard）；manifest 记录 output
    `resnetv22_dense0_fwd`、buffer `v_resnetv22_dense0_fwd`、physical `[1,1008]`、payload 2016 B / buffer 4096 B。
  - 证据：`models/reports/m1_resnet18_v2.json`（mode=device/status=fail，保留 `checks.local` PASS 与完整 `checks.device`，
    顶层 `failure_evidence` schema `xmnpu.m1.device_failure_evidence.v1`：现象、物理字节、runner、冻结 plan、staging、
    设备健康、frozen_before、local_evidence、triage/报告对象）；sidecar
    `/tmp/xmnpu_m1_freeze_1822/device_runs/resnet18_v2/device_summary_20261221_183057.json`；console
    `/tmp/xmnpu_m1_freeze_1822/device_resnet18_v2_console.log`；工作目录
    `/tmp/xmnpu_m1_freeze_1822/device_runs/resnet18_v2/device_20261221_183057/`（`device/plan.xkg` 1,920,555 B、
    `device/device.log` 1,107,916 B、`device/outputs/out_0.bin`、manifest 76.5 KB、consts 131 个、hex/in_0.hex 3,211,265 B）；
    pre-run 旧报告备份 `/tmp/xmnpu_m1_reports_backup_1829/`；旧 16:30 plan `8919ccb5…`（1,909,558 B / 2806 nodes）
    仍在 `/tmp/xmnpu_m1_frozen_local4/resnet18_v2/plan.xkg`。
- **定位更新（18:56，离线 FNV64 对比，详见 §11）**：新冻结 plan（`2db3be5a…`）相对旧 `8919ccb5…` 开头新增 f32 BN 通路：
  `n0_dense_f16_f32 → n1_tile_mul_f32 → n2_tile_add_f32 → n3_dense_f32_f16 → n4_copy2d`（`resnetv22_batchnorm0_fwd`）。
  用真机 `in_0.bin` 在本地 `GC.interpret` 逐 buffer 计算 FNV64 与 `device.log` 803 条 dump 对比：**n0..n3 的 f32 BN0 链输出
  全部逐位一致**（`baa96eb7…`/`a005a906…`/`d8fc0f1a…`/`cc6c9bfd9a339f6e`），xpad 与 `cin_0_16` 也一致，**排除 BN0 f32 通路**
  （先前"疑似 f32 BN"的猜测作废）。**首个真实不一致为 `s_conv_resnetv22_conv0_fwd__c0_out`**（index 119，节点 `n6 … convSplitHW`，
  device `8314410ef41647e1` / local `4864dc96b51a5637`）：它是 convgen stride-2 分解的 7×7 pad0 全分辨率卷积 band0
  （p5=122880/p6=286720/p7=100352 近 smem 上限、Wp=230），且旧 `8919ccb5…` plan 的 conv0 已是同款 convSplitHW 节点/参数，
  **与 f32 BN 改动无关**。已发 kc-ir/lead，待 kc-ir + kc-asm 判断是 convSplitHW 该形状的 TMA/参数/边界问题还是 7×7 f16
  累加相对本地 f32-accum-cast-f16 的舍入差异；可配合最小离线复现或（经 lead 批准）真机隔离探针。
  **队列已停：mobilenetv2/tinyyolov2/densenet121/emotion_ferplus 未执行；不重试、不换配置。**

### 4.2 `mobilenetv2`（当前仅 local PASS，未上机）

- plan 4,280,740 B，sha256 `7a20f06403062fae37d661ee14865439d6393c1db6cbf84f86cd7f5c9c81c98a`；
  7516 nodes/1858 bufs；emitted 2214 / ir 100；stats：conv_stock 108、row_split 10、convgen 18、gemm_fused_conv 1、
  pool_node 1、tile_ops 133、copy2d 168、gather 0、consts 75、hex_bytes 19,203,744、legacy_inputs 353；
  local max_abs=0.0442762（声明 tol 0.05/0.02）、ULP 15191/nz 15191、fail 0；guard waived 608、errors 0；
  16:30 local PASS；18:22 冻结双跑 local+guard PASS，plan sha 不变。
- 原计划在 resnet18_v2 之后以 timeout 300 单次执行，**因队列 18:31 停止而未执行**；其 plan 含新 f32 BN 路径
  （`dense_cvt`/f32 tile 节点）；待 resnet 的 `convSplitHW` 几何规避 + kc-guard 后按 lead 新 sha 重新预检放行。

### 4.3 `squeezenet11` 真机 FAIL（16:56，单次，当前停止待诊断）

- **冻结 plan**：1,133,170 B，sha256 `34fd892c1e9224155318b01e5b54519c5dee13fcf60bdae896b6bf7050655b6c`；1813 nodes / 878 bufs；
  349 emitted / 66 ir；stats：conv_stock 28、row_split 4、convgen 2（含 OC 分块：conv0 n_oc_chunks=1/18 rows，
  conv25 n_oc_chunks=3 (480+480+48, weight 1,032,192)/27 rows）、gemm_fused_conv 0、folded_bn 0、pool_node 4、
  tile_ops 52、copy2d 32、gather 0、consts 36、hex_bytes 5,181,408、legacy_inputs 41。
  8 ELFs（report `checks.guard.counts={targets:9, elfs:8, plans:1}`）：`demo_add_f16_copy.elf`、`convSplitHW.elf`、
  `demo_add_f16_add.elf`、`demo_add_f16_max.elf`、`elf30_gatherFloat.elf`、`dense_cvt.elf`、`demo_add_f32_add.elf`、`asm_param.elf`。
- **precheck（16:52，`PYTHONHASHSEED=0 --local-only`）**：同一冻结 plan sha；local interpret **PASS**
  max_abs=0.015243292、max_ulp=328、nz=58、fail=0；guard strict(allow_waiver=True) **PASS** errors=0 warnings=0 waived=586、
  missing_unwaived=0（无豁免复扫 errors=8，均 `ABI_QUOTA_EXCEEDED` 基线豁免）；staging 1 input + 98 hex consts + 1 output、
  `unbound_in_buffers=[]`、`missing_elfs=[]`、runner args 覆盖全部输入/常量。
- **真机（16:56，lead 16:46 放行，仅 1 次）**：命令
  `PYTHONHASHSEED=0 timeout 360 tools/mlvenv/bin/python /tmp/xmnpu_m1_frozen_device/run_device_guarded.py squeezenet11`
  （包装器核对冻结文件哈希、调用 `E2E.run_case` 做 local precheck gate，再持 `.devlock` + 远端 `timeout 180` 单次运行，并生成 sidecar）。
  - 设备执行：runner **rc=0**、timeout=false；device.log：instantiate 214.607 ms、`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`
    （launch+sync 48.604 ms）、elapsed 1.246 s、1813 nodes、无 fault/kernel error、无重试；输出 pull 成功。
  - 结果：**FAIL**。设备输出 logical `[1,1000]` f16 **全为 NaN**（0x7e00），`E_DEVICE_FAIL: device output mismatch vs golden (precision=f16)`；
    报告字段 `device_max_abs=0.0`、`device_max_ulp=9007199254740992`（NaN 不可比）、`device_fail_count=1000`。
  - **物理字节分布**（`out_0.bin` 4096 B，sha256 `0db077f6120da1c3908b10f6f0c095facfea597f1d94aca3f623f9a2332b63ed`）：
    - manifest 记录输出 `squeezenet0_flatten0_reshape0`，buffer `v_squeezenet0_pool3_fwd`，logical `[1,1000]`，
      physical `[1,1008]`，payload_bytes=2016（1000+8 pad），buffer 4096 B；
    - bytes 0..1999：1000 个 f16 全部 `0x7e00`（NaN）；bytes 2000..2015：8 个 pad 也全部 `0x7e00`（NaN）；
    - bytes 2016..2047：16 个 `0x7c00`（+Inf）；bytes 2048..4095：1024 B `0x55` guard 未动；
    - 报告 `payload_bytes=2000`（1000 个 f16），payload sha256 `32736028be212da574e220e6659976e7b518fb54f6b113526dcaacc70b4e6178`。
  - **设备健康**：运行前后均 `adb get-state=device`、`su -c id` uid=0(root)、`ro.boot.boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、
    uptime 3 days 12:43→12:48，无重启、无 root 丢失；运行日志无 error/fault 行。仅写 `/data/local/tmp/fsr4_npu` 与 `/tmp`。
  - **现场/证据**：
    - 报告：`models/reports/m1_squeezenet11.json`（mode=device, status=fail, ok=false, blocker `E_DEVICE_FAIL`；
      保留 `checks.local` PASS、`checks.guard`、`checks.staging`、`checks.device` 与 `failure_evidence`）。
    - `failure_evidence`（schema `xmnpu.m1.device_failure_evidence.v1`, captured_at `2026-12-21T08:56:15Z`,
      status=`device_fail_open`）记录现象、物理输出字节、runner 统计、冻结 plan sha、staging、设备前后健康、
      frozen_before 工具哈希、本地证据与 triage；来源 sidecar：
      `/tmp/xmnpu_m1_frozen_device/squeezenet11/device_summary_20261221_163847.json`；
      工作目录 `/tmp/xmnpu_m1_frozen_device/squeezenet11/device_20261221_163847/`（含 `device/device.log`、`out_0.bin`、
      manifest、plan sha 文件）；包装器 console 日志 `/tmp/xmnpu_m1_frozen_device/squeezenet11_console.log`。
  - **判断/待办**：同一冻结 plan 本地 interpret PASS、guard 0 err、staging/manifest 完整、真机无 fault/rc=0，
    但设备输出全 NaN 且 padding 区为 +Inf，说明在 device 路径上某层产生 NaN/Inf 并传播/写出（非 plan 漂移、非缺文件、非 staging 编码）。
    根因交 kc-conv（及 kc-asm/kc-ir 协助）离线定位；**不重试、不换配置**，resnet18_v2/mobilenetv2 真机继续暂停，等根因修复后按新 sha 重走预检+放行。

## 5. 精度 / 复现性口径

- 默认 f16 门禁 `|a-b| <= 0.02 + 0.02|ref|`；ULP 报告指标：all-elements max ULP、`|ref|>=1e-3` 域 max ULP 与 >2 ULP 计数；
  `--strict-ulp` 才把非零域 `max_ulp<=2` 作为附加硬门禁。`mobilenetv2` 声明放宽 `atol=0.05, rtol=0.02`（100 节点深图 f16
  噪声底约 0.04 + kc-ir ORT f16 参考 max_abs=0.0365，非 lowering bug），已写入 spec §2、models.json、报告。
- 量化模型（int8/u8/fp8）按约定参考逐位/逐字节一致（`precision=exact, gate=bitwise_exact`）；M1 5 模型均 f16。
- golden：ORT CPU 1.32.0 f32，seed=0 输入 uniform[-1,1]；误差/ULP 由 `tools/xmnpu_model_lib.py` 计算。
- plan 可复现性：edge 行顺序受 `PYTHONHASHSEED` 影响；冻结/真机均用 `PYTHONHASHSEED=0`（mnist `e98a2f…`、superres `baa804…`、
  squeeze `34fd…`、resnet `2db3be5a…` 均与设备/预检一致；18:22 冻结 run1/run2 8 模型 sha 全一致）。
  未固定 seed 时 full sha 不具跨进程复现性；建议 kc-ir/GC 对 edge 排序。

## 6. 待完成（任务清单）

- [x] `super_resolution` 根因定位与修复（smem p7）；16:04 单次真机复测 PASS（§3、§8）。
- [x] 18 模型注册表与 local-only 框架扩展、容差声明、models.json 处置/缺口、`m1_squeezenet11.json` 保留 device FAIL 现场（§9、`m1-smoke.md`）。
- [x] `squeezenet11` 16:56 FAIL 证据落盘（报告 `failure_evidence` + 现场/sidecar）；本报告 §4.2。
- [x] `densenet121` 根因修复后独立复核：local PASS max_abs 0.019639、argmax/top5 对齐；默认 0.02/0.02 门禁通过，无容差特批（§9.2/§15）。
- [x] `tinyyolov2` 解锁后 local PASS；`tinyyolov3` v1 非目标记录、有效 17 模型。
- [x] 18:22 生产工具链稳定冻结 + 8 模型 `PYTHONHASHSEED=0` 双跑 local+guard 全 PASS、run1=run2 sha（`/tmp/xmnpu_m1_freeze_1822`）；18:28 lead 批准队列。
- [x] `mnist` 当前冻结 plan `e98a2f…` 真机 **PASS**（18:30 单次，max_abs=0.00485265 / fail 0 / 无 fault，报告已更新；§2）。
- [x] `resnet18_v2` 当前冻结 plan `2db3be5a…` 真机 **FAIL**（18:31 单次，976/1000，max_abs=5.967，无 fault，健康；报告含 `failure_evidence`，现场已保留；§4.1）。
- [x] **resnet18_v2 FAIL 根因定位**：19:50 离线 checkpoint 对比定位首个大误差层 `stage1_conv0_fwd`；19:52 kc-ir 单节点复现为 stock `convSplitHW` 几何 bug（H28/16 W56 C64 OC64 K3 pad1 等，W16 倍数/安全形状可过）；排除 f32 BN/conv0 1 ULP/诊断导出/别名误配（§11.1/§12）。
- [ ] **resnet18_v2 修复后重跑**：等 kc-conv lowering 几何规避 + kc-guard 白名单/模板；修复后先 local-only（新 plan sha）确认，再按 lead 放行单次真机；不重试旧 plan。
- [ ] **队列已停**：`mobilenetv2`（timeout 300）、`tinyyolov2`（180，`--allow-extended-device`）、`densenet121`（300，extended）、
      `emotion_ferplus`（300，extended）均未执行；等 resnet/squeezenet 修复与 lead 按新 sha 放行后按队列单次执行（持锁+timeout、前后健康检查、失败立即停止并保存现场）。
- [ ] `squeezenet11`：根因已定（conv9/conv12 unsafe 几何 → conv13 溢出 NaN，`notes/xmnpu-conv-geometry.md` §9）；等 kc-conv lowering 规避后按新 sha 重新预检+单次真机。
- [ ] 准备 10 个 local PASS 模型（M1 5 + `densenet121`/`emotion_ferplus`/`tinyyolov2`/`ultraface_rfb320`/`shufflenetv2`）设备前 precheck/staging，待 lead 设备窗口放行（不自行触设备）。
- [ ] 后续扩展解锁（Pad/Transpose/Reshape/Split/Concat/LRN/Softmax/ReduceMean/channel shuffle/efficientnet/ultraface/candy/mosaic）
      后逐个 local-only + 报告；`emotion_ferplus` 18:09 local PASS 待统一重冻结复核。
- [ ] int8 两模型 P1 第二阶段（缺口见 §9.3）；`tinyyolov3` 保持非目标。
- [ ] 全部 M1 真机通过后刷新最终结论并标 task-42 完成（当前未完成）。
- [x] lead 18:39/19:55 指示：配合 kc-ir/kc-asm 最小探针/离线 checkpoint 与诊断导出（已完成 dump/compare/alias 更正）；后续设备队列等 lead/kc-ir 放行。
- [x] 20:50 resnet18_v2 真机仍 FAIL（`ad2ea1cf…`）后队列立即停止；旧失败/通过设备报告保全为 `m1_*_history_device_*.json`（§15）。
- [x] 21:32 `PYTHONHASHSEED=0` local-only 批跑：10/18 模型 local+guard PASS（§15）；`densenet121` 默认 0.02/0.02 PASS，无容差特批。
- [x] 21:49 blocked 模型重扫（`/tmp/xmnpu_m1_rescan_2150`）：candy/mosaic 仅缺 `InstanceNormalization`；googlenet/inceptionv1 仅缺 `LRN`；efficientnet_lite4 仍缺 `Conv`（§15）。
- [x] 离线逐 buffer 比对脚本 `/tmp/xmnpu_m1_diag_compare/compare_dumps.py` 就绪并验证（diag_kconv2/env_resnet，输出 max_abs/ULP/fail 表），可供 kc-conv2 新诊断直接使用。
- [ ] resnet18_v2 新 plan `ad2ea1cf…` 真机 FAIL 根因：首坏 `stage3_conv1`（convgen full-res 路径，非 width_pad）；等 kc-conv2/kc-ir 新诊断与修复，设备队列继续冻结。

## 7. 已知限制

- M1 未完成 5/5：已验证真机 PASS 2 个（`mnist` 18:30 旧 plan `e98a2f…`、`super_resolution` 16:04 `baa804…`）；
  `resnet18_v2` 20:50 新 plan `ad2ea1cf…` 仍 FAIL（fail 960/1000、max_abs 3.2763、无 fault、健康；旧 18:31 `2db3be5a…` fail 976/1000）；
  `squeezenet11` 16:56 plan `34fd892c…` FAIL（全 NaN，无 fault），其 20:43 新 plan `c037dece…` local PASS 但未上机；`mobilenetv2` local PASS 但真机未执行。
- 本地 10/18 PASS；5 个 blocked（candy/mosaic 缺 InstanceNormalization；googlenet/inceptionv1 缺 LRN；efficientnet_lite4 缺 Conv）；
  2 个 int8 与 tinyyolov3 为非 v1 诊断项。其余 local PASS 模型待 lead 设备窗口放行，不自行触设备。
- `resnet18_v2` 20:50 失败首坏 `stage3_conv1`（convgen full-res 路径，非 width_pad）；旧 18:31 的 stock `convSplitHW` 几何 bug
  已由 width-pad+slice 规避，但规避后真机仍错，等 kc-conv2/kc-ir 根因（`notes/xmnpu-conv-geometry.md`、`diag_kconv2`）。
  设备队列在 20:50 停止后保持冻结，禁止重试/换配置上机。
- `models/reports/m1_*.json` 21:32 主报告已刷新为 local PASS；设备 PASS/FAIL 证据保存在 `m1_*_history_device_*.json`，
  本报告 §12–§15 记录完整轨迹（含历史数值）。
- `tools/xmnpu_model_lib.py::build_models_json` 重建 manifest 会丢手动注册字段（suite/tolerance/phase/disposition 等）；
  当前 `models.json` 已含，重跑 build 前需补保留逻辑。
- f16 门禁不等同逐位一致；int8/量化模型未完成精确路线；`PYTHONHASHSEED` 未固定时 plan sha 不可跨进程复现。
- 真机执行均单次、持锁、超时、失败不重试；只写 `/data/local/tmp/fsr4_npu`（m1_e2e / xmnpu 子目录）与 `/tmp`；
  18:30 mnist / 18:31 resnet 由 `/tmp/xmnpu_m1_freeze_1822/run_device_guarded.py` 包装执行（冻结哈希核对 + fresh local precheck +
  健康 before/at-device/after + 持锁/远端 timeout + sidecar），未修改系统分区/属性、未重启、未丢 root。

## 8. 最小单 conv 探针组（15:45，已执行；历史证据）

- 目的：验证 super_resolution 旧 plan 的 row-band 假说（H=13/OC=64 vs 对照）。三个探针均由 lead 15:44 批准、每项独立持锁+timeout 60：
  顺序 H=13 OC=64 → H=13 OC=32 → H=12 OC=64，均在 `/tmp/xmnpu_m1_h13_probe/work_*/`（报告、plan、device.log、out_0.bin 保留）。
- 结果（vs ORT golden，tol 0.02/0.02）：

| 探针 | 几何 / smem 参数 | p5+p6+p7 vs 0x80000 | 真机结果 | max_abs | 逐行误差 |
|---|---|---|---:|---|---|
| H=13 OC=64 | C=16 K=5 pad=2 p5=130560 p6=372736 p7=51200 | 554,496 > 524,288（超 30,208） | **FAIL** rc=0 | 1.7618 | 行0..3: .287/.282/.275/.186；行4..12: .00012–.00016 |
| H=13 OC=32 | p5=130560 p6=186368 p7=25600 | 342,528 < 524,288 | **PASS** | 0.0012715（=local） | 全部行 .00012–.00016 |
| H=12 OC=64 | p5=122880 p6=344064 p7=51200 | 518,144 < 524,288 | **PASS** | 0.0016062（=local） | 全部行 .00012–.00016 |

- 三组 rc=0、timeout=false、无 fault；设备前后 root/boot_id/uptime 正常。H=13 OC=64 的 row0..3 损坏在 superres row-split
  band（有效行 2..10，halo 0..1）中正好映射为每带 valid offset 0,1 错、offset 2..8 对，与旧 plan 周期 9 行误差吻合。
- 结论驱动 kc-ir/kc-conv 15:49–15:52 将 p7 纳入 smem 约束；superres 16:04 复测 PASS（§3）。

## 9. 模型清单、来源/许可与处置

### 9.1 全量 18 模型（P0 模型库，prepared 统一 opset 13、静态 batch=1，oracle 全部 `oracle_ok`）

共同来源：`https://github.com/onnx/models`（ONNX Model Zoo，公开模型；用于研究/基准/互操作，详见 `models/README.md`、`models/sources.json`
及各模型随附许可）；raw 在 `models/onnx/`（不入库，`.gitignore`），prepared 在 `models/prepared/<id>.onnx`，golden 在 `models/golden/<id>.npz`。
18/18 prepared 与 golden 校验通过（§10.1）。**模型库有效口径 = 17**（`tinyyolov3` 为 v1 非目标，由 `tinyyolov2` 替代）；
其中 `mobilenetv2_int8`/`shufflenetv2_int8`/`tinyyolov3` 为**非 v1 诊断项**（`models.json` 标 `v1_diagnostic_only=true, m1_gate=false`），不计入 M1 门禁。

| 模型 id | 优先级/阶段 | 类别 | 来源路径（ONNX Model Zoo） | prepared sha256 前缀 | 当前报告状态 |
|---|---|---|---|---|---|
| `mnist` | P0 / M1 | classification | `validated/vision/classification/mnist/model/mnist-12.onnx` | `d50d717f86c1` | local PASS（21:32 `0804bed6…`）；历史真机 PASS 18:30 `e98a2f86…` |
| `super_resolution` | P0 / M1 | super_resolution | `validated/vision/super_resolution/sub_pixel_cnn_2016/model/super-resolution-10.onnx` | `e3472f705af5` | local PASS（21:32 `baa80427…`）；历史真机 PASS 16:04 |
| `mobilenetv2` | P0 / M1 | classification | `validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx` | `def147e93549` | local PASS（21:32 `e38fce09…`，tol 0.05/0.02）；真机未跑 |
| `squeezenet11` | P0 / M1 | classification | `validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx` | `3fd274a85fa2` | local PASS（21:32 `c037dece…`）；历史真机 FAIL 16:56（`34fd892c…`） |
| `resnet18_v2` | P0 / M1 | classification | `validated/vision/classification/resnet/model/resnet18-v2-7.onnx` | `2c1c8fc24d47` | local PASS（21:32 `ad2ea1cf…`）；历史真机 FAIL 18:31 & 20:50 |
| `candy` | P1 / extended | style_transfer | `validated/vision/style_transfer/fast_neural_style/model/candy-9.onnx` | `3358b79b8c02` | blocked（仅缺 InstanceNormalization×1，21:49） |
| `mosaic` | P1 / extended | style_transfer | `validated/vision/style_transfer/fast_neural_style/model/mosaic-9.onnx` | `ca21d11c617f` | blocked（仅缺 InstanceNormalization×1，21:49） |
| `ultraface_rfb320` | P1 / extended | detection | `validated/vision/body_analysis/ultraface/models/version-RFB-320.onnx` | `6d063aba993b` | **local PASS（21:32 `1d6f08da…`，max_abs 0.000974）** |
| `shufflenetv2` | P1 / extended | classification | `validated/vision/classification/shufflenet/model/shufflenet-v2-12.onnx` | `30fa1973ba13` | **local PASS（21:32 `a70bb25c…`，max_abs 0.035399）** |
| `googlenet` | P1 / extended | classification | `validated/vision/classification/inception_and_googlenet/googlenet/model/googlenet-12.onnx` | `7fe47aeb8203` | blocked（仅缺 LRN×1，21:49） |
| `inceptionv1` | P1 / extended | classification | `validated/vision/classification/inception_and_googlenet/inception_v1/model/inception-v1-12.onnx` | `0eb1d69e02d8` | blocked（仅缺 LRN×1，21:49） |
| `efficientnet_lite4` | P1 / extended | classification | `validated/vision/classification/efficientnet-lite4/model/efficientnet-lite4-11.onnx` | `515d45d555d6` | blocked（仍缺 Conv×1：grouped/5x5 depthwise，21:49） |
| `emotion_ferplus` | P1 / extended | classification | `validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx` | `64223a8cfc0e` | **local PASS（21:32 复核 `d574e385…`，max_abs 0.001531）** |
| `densenet121` | P1 / extended | classification | `validated/vision/classification/densenet-121/model/densenet-12.onnx` | `4d613552221d` | **local PASS（18:00 `983c945c…`，默认 0.02/0.02）** |
| `tinyyolov2` | P1 / extended | detection | `validated/vision/object_detection_segmentation/tiny-yolov2/model/tinyyolov2-8.onnx` | `373d76693852` | **local PASS（17:55 `cf36031a…`）** |
| `tinyyolov3` | P1 / extended（非 v1 诊断） | detection | `validated/vision/object_detection_segmentation/tiny-yolov3/model/tinyyolov3-11.onnx` | `bfc37d94eec0` | fail：v1 非目标诊断项（Loop/NonMaxSuppression）；`v1_diagnostic_only=true, m1_gate=false`；`replacement=tinyyolov2` |
| `mobilenetv2_int8` | P1 第二阶段（非 v1 诊断） | classification_quant | `validated/vision/classification/mobilenet/model/mobilenetv2-12-int8.onnx` | `6c0cb71feaad` | fail（precise quant 未实现）；`v1_diagnostic_only=true, m1_gate=false`；gaps 见 §9.3/§15 |
| `shufflenetv2_int8` | P1 第二阶段（非 v1 诊断） | classification_quant | `validated/vision/classification/shufflenet/model/shufflenet-v2-12-int8.onnx` | `dafdc10d6ed2` | fail（precise quant 未实现）；`v1_diagnostic_only=true, m1_gate=false`；gaps 见 §9.3/§15 |

### 9.2 扩展模型关键证据

- **`densenet121`**：首轮 17:25 local FAIL max_abs=0.0714648（fail 70/1000；|ref|<0.5 45 个、0.5–2 25 个；top-5 / argmax 偏差）。
  kc-ir 定位为 standalone BN 在 f16 中两次 RNE 舍入（scale 一次、shift 一次）被 `conv5_blk` BN scale 均值 19.8、最大 43.4 放大；
  改为 f32 BN（`dense_f16_f32 → tile_mul_f32 → tile_add_f32 → dense_f32_f16`，62 个 BN，+124 dense_cvt nodes，emitted 1351→1475，
  hex_bytes 115.1→157.3 MB）。独立复测（18:00，`--work-root /tmp/xmnpu_m1_densenet_1801`）：plan sha
  `983c945c6b3559e6eba67e8fd6b25e01b51ca1793bfff80a0db5b2524554daeb`，local PASS max_abs=0.019639015、fail 0、ULP 11202/nz 1022；
  guard ok errors=0 warnings=0 waived=630；**argmax ref=539 / local=539；top-5 同序一致 `[539,852,34,911,462]`**
  （golden 7.59684/5.27831/4.87549/4.46864/4.45832 vs local 7.59375/5.26562/4.87109/4.46484/4.45703，margin 2.32）。
  默认 0.02/0.02 门禁通过（无容差特批）；失败分布/对拍证据存 `/tmp/xmnpu_dn_final_outputs.npz`、`/tmp/xmnpu_dn_argmax.json`。
  遗留 P3：conv + f16 BN 融合/成对 mul+add 减少一次 RNE。`densenet121` 属 extended，不替代 M1 5 模型。
- **`tinyyolov2`**：63.48 MB 权重；17:44 kc-ir `_pool_fallback` 按输出位置分块（K≤112，严格 guard sreg/vreg 约束）解锁后，
  17:55 local PASS plan `cf36031a07ace18a379afe75122e452941fc0bff8b018d2192913a6b22a5ca30`，max_abs=0.016690254、fail 0、ULP 12294；
  guard ok errors=0 waived=476（8 个 `ABI_QUOTA_EXCEEDED` 豁免）；13 个 ELF，输出 grid 正确；作为检测模型替代 `tinyyolov3`。
- **`emotion_ferplus`**：18:09 kc-ir 解锁（const-alias Reshape [256,4,4,1024]→[4096,1024] 零成本视图、Div 常量分母、rank-2 Relu、
  LOWERING_OPS+Div）后 local PASS（`models/reports/m1_emotion_ferplus.json`，plan `d574e385…`，542,525 B，max_abs=0.00153096，fail 0）；
  21:32 local-only 复跑仍 PASS（ULP 46 / fail 0）。
- **`ultraface_rfb320`**（21:32 local PASS）：plan `1d6f08daf730…`，max_abs=0.000973821、ULP 623/nz 145、fail 0，默认 0.02/0.02；
  **`shufflenetv2`**（21:32 local PASS）：plan `a70bb25c2d6b…`，max_abs=0.035398960、ULP 1177、fail 0，默认 0.02/0.02；
  两者均待 lead 设备窗口（extended 需 `--allow-extended-device`）。
- **`tinyyolov3`**：2 输入/3 输出含空 int32 `[1,0,3]`、Loop + NonMaxSuppression 控制流（v1.0 非目标）；lead 同意记录为 v1 非目标并排除，
  由 `tinyyolov2` 替代；`models.json` 标 `phase="v1-non-goal"`, `disposition="excluded-v1-control-flow"`, `replacement="tinyyolov2"`，
  顶层 `effective_model_count=17`、`excluded_models`。

### 9.3 `mobilenetv2_int8` / `shufflenetv2_int8`（P1 第二阶段，精确逐位路线）

- 共同：`models/models.json` 标 `phase="P1-2"`, `p1_phase=2`, `blocking_gaps`（4 条/模型），顶层 `p1_phase2_models`；tolerance
  `{precision:"exact", gate:"bitwise_exact", atol:0, rtol:0, quantized:true}`；golden 为 f32 dequantized（逐位对比参考）。
- **`mobilenetv2_int8`**（prepared 74 节点、348 初始化器、opset13/IR7）：
  1) `com.microsoft` 域 12 节点：`QLinearAdd×11` + `QLinearGlobalAveragePool×1`（importer 只处理默认域；首错 `E_UNSUPPORTED_OP Add_15_quant`）；
  2) 默认域量化算子：`QLinearConv×52`、`QLinearMatMul×1`、`QuantizeLinear×1`、`DequantizeLinear×2`（u8/i8 激活、int8 权重）；
  3) 静态 shape 未冻结：输出 `batch_size` 符号、内部 `465: unk__0`（`Shape_98→Gather_100→Unsqueeze_101→Concat_102→Reshape_103`）；
  4) 量化执行需逐位一致（exact 路线，P1-2）。
- **`shufflenetv2_int8`**（prepared 202 节点、414 初始化器、opset13/IR7）：
  1) `com.microsoft` 域 `QLinearAdd×1`；
  2) `MaxPool_3_quant` 输入 `341_quantized` dtype u8 被 IR v2 拒绝（`[E_DTYPE] MaxPool input ... expected f16/f32/f64`）；
  3) 默认域 `QLinearConv×56`、`QLinearMatMul×1`、`QuantizeLinear×18`、`DequantizeLinear×34`（u8/i8 激活、int8 权重）；
  4) 同上逐位一致（exact 路线，P1-2）。
- 已同步 kc-ir（18:06 消息 m02835；kc-ir 18:09 回复：待 B0/B1 后处理 importer com.microsoft、静态化（unk__0）、int8 QLinear* lowering）。

### 9.4 M1 5 模型 IO 与 golden

| 模型 | prepared sha256 / 输入 / 输出 | golden |
|---|---|---|
| `mnist` | `d50d717f…`；`Input3 [1,1,28,28] f32` → `Plus214_Output_0 [1,10]` f32 | `models/golden/mnist.npz` |
| `super_resolution` | `e3472f70…`；`input [1,1,224,224] f32` → `output [1,1,672,672]` f32 | `models/golden/super_resolution.npz` |
| `mobilenetv2` | `def147e93549…`；`input [1,3,224,224] f32` → `output [1,1000]` f32 | `models/golden/mobilenetv2.npz` |
| `squeezenet11` | `3fd274a85fa2…`；`data [1,3,224,224] f32` → `squeezenet0_flatten0_reshape0 [1,1000]` f32 | `models/golden/squeezenet11.npz` |
| `resnet18_v2` | `2c1c8fc24d47…`；`data [1,3,224,224] f32` → `resnetv22_dense0_fwd [1,1000]` f32 | `models/golden/resnet18_v2.npz` |

## 10. 一致性检查、复现命令与测试记录

### 10.1 只读一致性检查（2026-12-21 18:14）

- `models/models.json`：18 个模型条目；`model_count=18`；`effective_model_count=17`；`p1_phase2_models=2`；
  `p1_dispositions` 5 项（densenet121/tinyyolov2/tinyyolov3/mobilenetv2_int8/shufflenetv2_int8）；
  18 个 `prepared/*.onnx` 存在且 sha256 与 manifest 一致；18 个 `golden/*.npz` 存在且文件 sha256 与 manifest 一致；**issues=[]**。
- 18 份 `models/reports/m1_*.json` 状态计数：local/pass 6、device/pass 1、device/fail 1、local/fail 3、local/blocked 7（合计 18）。
- `m1_squeezenet11.json`：`checks.local.ok=True`、`checks.staging.ok=True`、`checks.guard.ok=True`、`checks.device.ok=False`；
  `failure_evidence` 含 schema/captured_at/source_sidecar/work_dir/phenomenon/physical_output/runner/frozen_plan/staging/
  device_health/frozen_before/local_evidence/triage；`unbound_in_buffers=[]`、`missing_elfs=[]`。
- M1 5 份报告与 `models/models.json` 容差一致：mobilenetv2 atol=0.05/rtol=0.02，其余 0.02/0.02；扩展 int8 exact/bitwise；
  扩展 f16 provisional 0.02/0.02（报告 `declared=true` 由框架 spec 声明）。

### 10.2 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python

# 单测（不触设备）
PYTHONHASHSEED=0 $PY tools/test_xmnpu_e2e_model.py

# 18 模型本地（不触设备；须先等 kc-ir checkpoint 冻结）
PYTHONHASHSEED=0 $PY tools/xmnpu_e2e_model.py --models all --local-only \
  --work-root /tmp/xmnpu_ext_work --report-dir models/reports

# M1 5 模型本地预检
PYTHONHASHSEED=0 $PY tools/xmnpu_e2e_model.py --models mnist super_resolution mobilenetv2 squeezenet11 resnet18_v2 \
  --local-only --work-root /tmp/xmnpu_m1_local --report-dir models/reports

# 真机单次（仅 lead 放行 + 冻结 sha 核对后；顺序执行、单次、失败停止；extended 加 --allow-extended-device）
PYTHONHASHSEED=0 timeout 120 $PY tools/xmnpu_e2e_model.py --models mnist --timeout 60 \
  --work-root /tmp/xmnpu_m1_e2e_mnist --report-dir models/reports
PYTHONHASHSEED=0 timeout 240 $PY tools/xmnpu_e2e_model.py --models resnet18_v2 --timeout 180 \
  --work-root /tmp/xmnpu_m1_e2e_resnet18_v2 --report-dir models/reports
PYTHONHASHSEED=0 timeout 360 $PY tools/xmnpu_e2e_model.py --models mobilenetv2 --timeout 300 \
  --work-root /tmp/xmnpu_m1_e2e_mobilenetv2 --report-dir models/reports
PYTHONHASHSEED=0 timeout 240 $PY tools/xmnpu_e2e_model.py --models tinyyolov2 --allow-extended-device --timeout 180 \
  --work-root /tmp/xmnpu_m1_e2e_tinyyolov2 --report-dir models/reports
PYTHONHASHSEED=0 timeout 360 $PY tools/xmnpu_e2e_model.py --models densenet121 --allow-extended-device --timeout 300 \
  --work-root /tmp/xmnpu_m1_e2e_densenet121 --report-dir models/reports
```

- 说明：e2e CLI **无** `--i-have-lead-approval`（该 flag 仅旧 /tmp 探针驱动使用）；真机门禁由 lead 放行、冻结 sha 核对、
  持 `.devlock` + 远端 timeout 负责；每模型单次、失败不重试；extended 必须显式 `--allow-extended-device`。
- 历史真实设备命令：squeezenet11 16:56 使用 `/tmp/xmnpu_m1_frozen_device/run_device_guarded.py` 包装（冻结哈希校验 + precheck + 健康检查 + 运行 + 摘要 sidecar）；
  superres 16:04 与 mnist 14:35 见 §2/§3。

### 10.3 测试与设备记录

- 框架单测：16:00/16:08 `17/17 passed`；17:45 扩至 23 项，**18:18 复跑 `23/23 passed`**（18 模型注册表/选择器/扩展门禁/布局/量化 exact/BN 修复后报告；`PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py`，约 4 s）。
- P0 模型库单测 `tools/test_xmnpu_model_lib.py` 15/15（P0 阶段）；真实模型 local 由本框架验证。
- 真机记录：14:09 mnist 首次失败（staging 漏 hex 常量，rc=8 StreamSync=14，设备恢复未重启）；14:35 mnist 旧 plan PASS；
  14:37 superres 旧 plan FAIL；15:45 三探针（H13 OC64 FAIL / 另两 PASS）；16:04 superres 新 plan PASS；
  16:56 squeezenet11 冻结 plan FAIL（全 NaN，无 fault，设备健康）。全部单次、持锁、超时、仅写 `/data/local/tmp/fsr4_npu`；
  未重启设备、未改系统分区/属性、未丢 root。

## 11. resnet18_v2 离线逐 buffer FNV64 对比（18:56，lead m03111 任务）

- 目的：在不再触设备的前提下，用本地 `GC.interpret` 运行冻结 plan，逐 buffer 计算 FNV64 与 18:31 真机 `device.log`
  dump 比对，找首个不一致 buffer/节点（重点排除或确认 BN0 f32 通路）。
- 方法/环境：
  - 输入/编译：`XC.compile_model("models/prepared/resnet18_v2.onnx", precision="f16", out_dir="/tmp/xmnpu_resnet_fnv_build",
    emit_ir=False, emit_plan=True, analyze_only=False, default_batch=1)`，plan 1,920,555 B、sha256 `2db3be5a…` 与真机
    `device/plan.xkg` **逐字节一致**；把真机 `inputs/in_0.bin`（1,609,728 B）写成 `in_data` 的 hex 初始化，再
    `GC.interpret(res.legacy_ir, res.compiled)`。
  - FNV64：使用 `tools/xmnpu_graph_compiler.py` 的 `fnv64`（basis 1469598103934665603、prime 0x100000001b3，与设备
    runner 一致；注意不是标准 FNV offset basis）；对每个 buffer 取完整物理字节（含顶部/保护尾）。
  - 真机 dump：`/tmp/xmnpu_m1_freeze_1822/device_runs/resnet18_v2/device_20261221_183057/device/device.log` 共 803 条
    `buf <name> size= fnv64= changed_vs_0x55=`；alloc 809 条。
  - 脚本/输出：`/tmp/xmnpu_resnet_fnv_work/run.py`（生成 env）、`detail.py`（对比），结果
    `/tmp/xmnpu_resnet_fnv_work/compare.json`，日志 `/tmp/xmnpu_resnet_fnv.log`。
- 汇总：**MATCH 160 / DIFF 621 / MISSING_ENV 22**（本地 env 787 个 buffer vs dump 803）。22 个 MISSING_ENV 均为
  `__b` zero-helper 临时 buffer（`init=0`，本地 interpret 未建模，非真实分歧）。
- 关键链路：
  - **BN0 f32 链全 MATCH**：`s_bnx32_resnetv22_batchnorm0_fwd__c` = `baa96eb7ace64211`（changed 3,210,509）、
    `s_bnmul_resnetv22_batchnorm0_fwd` = `a005a9067bc4179a`、`s_bnadd_resnetv22_batchnorm0_fwd` = `d8fc0f1a5b7d3a57`、
    `v_resnetv22_batchnorm0_fwd` = `cc6c9bfd9a339f6e`；`xpad` = `d85c6fe2cc4217ee`、`cin_0_16` = `4d4db8c77c6c78ce` 一致。
    → 排除了 n0..n3 f32 BN 执行/dense_cvt。相关 zero helper `s_bnx32…__b`（device `d855aa63dd430383`）与
    `v_resnetv22_batchnorm0_fwd__b`（`895c29a346e90383`）是 MISSING_ENV 的 unmodeled zero init。
  - **首个真实 DIFF：index 119 `s_conv_resnetv22_conv0_fwd__c0_out`**，由节点
    `n6_s_conv_resnetv22_conv0_fwd__c0_out convSplitHW.elf convSplitHW` 产生：
    device `fnv64=8314410ef41647e1`（size 290,816，changed 286,182）vs local `4864dc96b51a5637`（changed 286,162）。
  - n6 参数：`arg=u32:122880`(p5) `arg=u32:286720`(p6) `arg=u32:100352`(p7) `arg=u32:10`(OH) `arg=u32:224`(OW)
    `arg=u32:16`(Hp) `arg=u32:230`(Wp)，其余 0,0,1,1,0,0,0,1（pad=0, stride=1, f16）；`block=32,1,1 dispatch=1 grid=1
    shared=0x20000`。p5+p6+p7=509,952 < 0x80000=524,288（接近上限）。该节点是 **convgen stride-2 分解**：
    xpad 230×230×16 → copy2d 分 4 个 16 行 band（`cin_*_16`，121,856 B）→ pad=0 的 7×7 全分辨率 stride-1 conv
    （每 band 写 OH=10×OW=224×OC=64，payload 286,720 B）→ copy2d 拼 full（6,422,528 B）→ 下采样。
  - 下游：4 个 conv0 band 中 `cin_*_16` 输入 copy 仍 MATCH（后续 43 个 MATCH 基本均为输入切片），但 `c0_out` 起所有
    conv 输出与下游 buffer 均 DIFF。
  - 旧 16:30 plan `8919ccb5…`（f16 BN 时代）的 conv0 已是同款 convSplitHW 节点/参数，仅 BN 由 f16 改 f32 导致节点编号后移；
    故该分歧**不是 f32 BN 引入**，而是 resnet conv0 的 convgen/convSplitHW 路径在 7×7、Wp=230、Hp=16 形状上的问题
    （可能是 kernel 形状/TMA/边界 bug，也可能仅是 f16 累加与本地 f32-accum-cast-f16 的舍入差；待 kc-ir/kc-asm 判定）。
- 处理：结论已于 18:56 发 kc-ir 与 lead；等待 kc-ir/kc-asm 方案（可配合最小离线复现或经 lead 批准的真机隔离探针）；
  期间不触设备、不改生产工具链。
- 形状覆盖佐证：`notes/xmnpu-conv-general.md:4` 记载 convgen 扩展几何（含 **7×7**）**仅本地验证**；`:164` 明确
  "**K>5（如 7x7）**…在旧探针里没有真机记录，仅本地 interpret/预检验证；contract 上 stock kernel 按其 TMA 布局
  数学上可用，待 §7 最小真机确认"；`:232` 将 "**K=7（7x7）**" 列入未真机覆盖清单。resnet18_v2 conv0 正好命中首个
  7×7 convSplitHW，已提醒 kc-ir/lead 优先核 KH=KW=7 / Wp=230 / Hp=16 的 kernel/TMA 行为。

### 11.1 更正与新定位（19:50；lead m03396 单节点/probe 结论 + 离线 checkpoint 对比）

> §11 上文 18:56 的“首个 DIFF 在 n6 conv0 `c0_out`、疑似 7×7 convSplitHW 形状 bug”结论已被新证据**取代**：
> 该 FNV 分歧只是 f16 1 ULP 级（见下），不是大误差根因；**首个大误差层已定位到 `stage1_conv0_fwd`**。
> **19:52 最终根因**：kc-ir 单节点复现 `stage1_conv0_fwd` 坏块 = **stock `convSplitHW` 几何 bug**（H28/16、W56、
> C64、OC64、K3、pad1 等；W16 倍数/安全形状可过；详见 §12）。

- **conv0 1 ULP 复核**（kc-ir 单节点真机探针，lead m03396 汇总）：用真实 resnet `c0_out` 同几何的单节点
  convSplitHW 真机输出 fnv64=`8314410ef41647e1`（与 18:31 真机 log `c0_out` 一致）；本地 interpret 仅
  **2035/143360 元素差 1 ULP，max_abs 9.77e-4**。把 device `c0_out` 注入本地全链后仍 max_abs=0.0148277/fail0/
  argmax904（与纯本地一致）→ conv0 的 1 ULP 不会放大为真机 5.97，根因在**后续节点**。
- **batch1/2 探针结论（lead m03396 转述）**：K7 正常；K5 `W=222/224, OC=64` 坏、`W=226` 正常；conv0 的 1 ULP
  对最终误差无影响。（先前 §11 建议的 7×7/Wp=230 形状 bug 假说不成立。）
- **离线 checkpoint 方法**（不触设备）：
  - 本地产物：`/tmp/resnet_ckpt_local/`（`dump_local.py`、`manifest.json`、64 个 buffer `.bin/.npy/.json`、
    `compare.py`、`compare.txt`、`compare.json`、`device_diag_vs_log.json`）。使用冻结生产工具编译
    resnet18_v2，plan sha256=`2db3be5a7aca94333f647b23f1125cc61f353c172747a32dec4ba8e128657417`（与真机
    `plan.xkg` 逐字节一致），输入为真机 18:31 冻结 `inputs/in_0.bin`，`GC.interpret` 跑本地参考后 dump 57 个
    模型 buffer + 7 个 stage1 convgen 内部 buffer（共 64）。
  - 设备产物：kc-ir `/tmp/conv_probe/resnet_diag/` 的 13 个导出文件（`bn0/conv0full/pool0/stage1..4/gap/
    s1_*`），全部通过 **GC.fnv64 与真机 `device.log` 最终 FNV 逐 buffer 校验 MATCH**（`device_diag_vs_log.json`）；
    另核对 `device.log` 809 条 alloc 地址**无重叠复用**（stage1_conv0 va=0x61b2000 等 0 overlap），因此导出文件
    是真实最终 buffer，不是 arena 复用污染。
  - 校验脚本 `compare.py` 将本地 manifest payload 与设备别名文件按 payload_bytes 对比，输出 max_abs/mean_abs/
    corr/fail>0.05/fail(atol=rtol=0.02)/bit_exact 及首个大误差层。
- **逐层结果（关键）**：
  | buffer | 设备别名 | max_abs | mean_abs | corr | fail>0.05 | 判定 |
  |---|---|---:|---:|---:|---:|---|
  | `v_resnetv22_batchnorm0_fwd` | bn0 | 0 | 0 | 1.0 | 0 | exact（BN0 f32 链无问题） |
  | `s_conv_resnetv22_conv0_fwd`（raw，bias 前） | conv0full | 0.0009766 | 7.2e-7 | 1.0 | 0 | 1 ULP（更正上文别名误比；`v_conv0` 是 bias 后不能与 raw 比） |
  | `v_resnetv22_pool0_fwd` | pool0 | 0.0009766 | 1.3e-6 | 1.0 | 0 | 1 ULP |
  | `v_resnetv22_stage1_batchnorm0_fwd` | s1_bn0 | 0.001953 | 2.3e-6 | 1.0 | 0 | 1 ULP |
  | `v_resnetv22_stage1_conv0_fwd` | s1_conv0 | **4599.35** | **105.14** | **-0.00986** | **52901/200704** | **首个大误差层** |
  | `v_resnetv22_stage1_conv1_fwd` | s1_conv1 | 149.54 | 0.201 | 0.078 | 101019 | 下游传播 |
  | `v_resnetv22_stage1__plus1` | stage1/s1_plus1 | 202.64 | 0.424 | 0.121 | 123944 | 下游传播 |
  | `v_resnetv22_stage2__plus1` | stage2 | 3.68 | 0.323 | 0.429 | 88712 | 下游传播 |
  | `v_resnetv22_stage3__plus1` | stage3 | 3.95 | 0.250 | 0.587 | 42065 | 下游传播 |
  | `v_resnetv22_stage4__plus1` | stage4 | 1.47 | 0.162 | 0.437 | 19325 | 下游传播 |
  | `v_resnetv22_flatten0_reshape0` | gap | 3.68 | 0.587 | 0.501 | 444 | 下游传播（最终 output 5.97） |
- **`stage1_conv0_fwd` 异常细节**（shape `[56,56,64]` f16 NHWC，401408 B）：
  - 全 finite、无 NaN/Inf；前 5 个值 `[-0.1919,-0.2974,-0.6597,-0.3508,-0.2288]` 与本地完全一致；
    本地范围 `[-1.5645,0.8589]`，设备范围 **`[-4600.0,1.5068]`**，max 处 `(row16,col53,ch42)` dev=-4600.0、
    loc=-0.6543。差距为数千量级而非舍入。
  - 坏块呈**高度结构化**（不是随机）：通道分层 ch0–15 坏 62.1%、ch16–31 33.6%、ch32–47 9.7%、**ch48–63 全好**；
    列 0–15 全好、坏点只在 cols16–55；行模式：rows 0–6/26–32/52–55 坏 32ch×cols32–55（约 512 行），
    rows 7–25/33–51 坏 48ch×cols16–55（1152/行）。提示与 convgen/row-chunk 的 band/tile 边界或 TMA 写入/布局
    相关，而非数值累积。
- **计划节点路径**：stage1_conv0 为 convgen/row-chunk 路径（非单节点 stock conv）：
  `n246_copy2d copy2d → s_cband_0 → n247_s_cchunk_0 convSplitHW → n248_copy2d → s_conv_resnetv22_stage1_conv0_fwd`
  → `n249 copy2d → s_cband_26 → n250_s_cchunk_26 convSplitHW → n251_copy2d → ... → s_cband_52 →
  n253_s_cchunk_52 convSplitHW → n254_copy2d`；随后 `n255_tile_add_f16` 加 bias 写
  `v_resnetv22_stage1_conv0_fwd`，`n256_tile_max_f16` ReLU 写 `v_resnetv22_stage1_activation1`。
  band 拷贝的 TMA 维度为 26/28/5 行、512 block（具体参数见 `plan.xkg` n246–n254）。
- **FNV 线索（无法仅凭 FNV 定量，待设备导出更多 buffer 确认）**：真机 `device.log` 最终 FNV：
  `s_cband_0`=`422d4581da5faace`、`s_cchunk_0`=`01528f4255e6cf21`、`s_conv_resnetv22_stage1_conv0_fwd`=
  `60e2306291f76cc1`、`s_cband_26`=`eb529a1b28209400`、`s_cchunk_26`=`c50c37048f34c51d`、
  `s_cband_52`=`660327d45724dc2e`、`s_cchunk_52`=`0da017ff9350b5eb`、`v_resnetv22_stage1_conv0_fwd`=
  `267d454cfdee3024`（已由 s1_conv0 导出文件校验）。本地对应全 buffer FNV 分别为 `18fc8eeb15110838`、
  `bb0c8fc09215a11d`、`6be273974dc94792`、`93bb8b28ed26c47f`、`4830f4c255ef94aa`、`a0ceec0300b2e32c`、
  `b7d622ef1c687801`、`cefeffb6617086cb`。由于上游 `s_cband_0` 本身受 1 ULP 输入差影响导致 FNV 不同，
    不能从 FNV 判断 `s_cband_0`/`s_cchunk_0` 是否仍有大错；需 kc-ir 若继续定位可导出 `v_resnetv22_stage1_activation0`、
    `s_cband_0`、`s_cchunk_0`、raw `s_conv_resnetv22_stage1_conv0_fwd` 做元素级对比（经 lead 批准，不自行上机）。
- **当前动作**：结果已发 kc-ir 与 lead（19:50）；不触设备、不改 lowering/convgen/GC/runner 生产文件；
  等待 kc-ir/kc-asm 判定与 lead 指示。
- **`conv0full` 别名更正与 v2 报告**（lead 19:49 指出）：kc-ir `conv0full.bin` = `s_conv_resnetv22_conv0_fwd`
  （bias 前 raw conv），不是 manifest 主链的 `v_resnetv22_conv0_fwd`（bias 后）；两者 payload 同为
  1,605,632 B，旧版按 size 误配导致 first_large_error_layer 误报 `v_resnetv22_conv0_fwd` 0.579。已修正
  `compare.py`：**仅按别名/名称精确映射、不做 size 匹配**，`conv0full → s_conv_resnetv22_conv0_fwd` 并在 JSON
  标记 `device_alias_note` / `in_original_manifest_main_chain: false`，不再与 `v_conv0_fwd` 混用。重生成报告：
  `/tmp/resnet_ckpt_local/compare_report_kcir_diag_v2.json`（文本 `...v2.txt`）。去掉误配后第一个超过阈值 0.05 的
  层仍是 **`v_resnetv22_stage1_conv0_fwd`（order 7，max_abs 4599.35，fail 52901）**；conv0 raw 仅 1 ULP。
- **dump 期覆盖/导出错误的排除**：`device_diag_vs_log.json` 显示 13 个 diag 导出文件的 GC.fnv64 与
  `device.log` 最终 `buf` FNV **全部 MATCH**；`device.log` 中 809 条 alloc 地址两两无重叠（stage1_conv0
  0x61b2000、s_conv 0x60a4000、BN0 0x37bc000 等重叠数均为 0）。因此 `s1_conv0.bin` 是真实 `v_stage1_conv0_fwd`
  最终内容，非导出覆盖/重用污染；`s1_conv0` 也不是 bias 前 raw buffer。
- **stage1_conv0 的 pre-bias / 中间子 buffer**：本地已 dump（`/tmp/resnet_ckpt_local/`）raw
  `s_conv_resnetv22_stage1_conv0_fwd`（401408 B，f16 NHWC，bias 前）及 convgen 内部 `s_cband_0/26/52`、
  `s_cchunk_0/26/52`；设备 `/tmp/conv_probe/resnet_diag/` 暂只导出 post-bias 的 `s1_conv0` 和分段 stage
  `s1_*`，**无设备 raw `s_conv_stage1_conv0_fwd` 元素文件**（仅 device.log 最终 FNV `60e2306291f76cc1`，与本地
  `6be273974dc94792` 不同，但 FNV 对 1 ULP 也敏感，不能据此断言 raw 有大错）。要区分“convgen/copy2d 组装坏”
  还是“n255 tile_add bias/写回坏”，需 kc-ir 下次 diag（经 lead 批准）导出 raw
  `s_conv_resnetv22_stage1_conv0_fwd` 及 `s_cband_0`/`s_cchunk_0`（及可选 `v_resnetv22_stage1_activation0`）做
  元素级对比；本地文件已就绪。

## 12. 根因与后续（19:52，kc-ir 单节点复现）

- **根因**：`resnet18_v2` 真机大误差来自 **stock `convSplitHW` 内核的几何/形状 bug**（kc-ir 19:52 单节点真机复现
  `stage1_conv0_fwd` 坏块；涉及 H28/16、W56、C64、OC64、K3、pad1 等几何；W16 倍数/安全形状可过；完整分析见
  `notes/xmnpu-conv-geometry.md`（20:11 落盘，§5 判据/§4 规避验证）与 lead m03583）。不是 f16 舍入累积、不是 f32 BN、不是 staging/导出问题。
  - `notes/xmnpu-conv-geometry.md` 要点：C64/OC64/K3/pad1/H16 时 **PASS ⇔ OW≤16 或 OW mod 16 ∈ {0,13,14,15}**
    （OW mod16=1..12 FAIL）；C≥32 且 OC≥32 且 K≥3 可出现坏块，C=16 或 OC=16 未观察到 FAIL；K=1 已测全 PASS；
    输入右侧零 pad 使 `OW'=align16(OW)`（输出 slice 回逻辑 OW）在 batch D/E 全部 PASS；resnet stage1_conv0
    （H28,W56,C64,OC64,K3,p1）正落在 UNSAFE 集合；`squeezenet11` conv13（K1）单节点 PASS，整网 NaN 首坏点另查；
    `super_resolution` 行带 9 行周期错误与行带 H 相关（已通过 row-split 重排修复，§3/§8）；
    `squeezenet11` 73 个 conv 中仅 conv9/conv12（H27 W27 C32 OC128 K3 p1，OW=27 mod16=11）unsafe，conv9 首污染 →
    conv13 1×1 对 256 通道溢出/Inf-Inf 产生 NaN → 全下游 qNaN（§9）。
- **证据链**：
  1. 18:31 真机最终输出 fail 976/1000、max_abs=5.9675、corr=0.6957，无 NaN/Inf/fault（§4.1）。
  2. 19:40–19:50 离线 checkpoint：`GC.interpret` 本地与设备 13 个 diag 文件逐层对比，f32 BN0 链 exact/1 ULP；
     `stage1_conv0_fwd` 首先出现结构化坏块（max_abs 4599、fail 52901/200704；ch0–47、cols16–55、行周期 pattern）；
     下游 `stage1_conv1`/`__plus1`/stage2–4 级联，最终 output 误差 5.97（§11.1）。
  3. 诊断导出可信：用 GC.fnv64 核验 13/13 diag 文件与 `device.log` 最终 FNV MATCH；809 条 alloc 地址无重叠（§11.1）。
  4. 19:52 kc-ir 单节点复现 `stage1_conv0` 坏块，确认 stock `convSplitHW` 几何 bug；W16 倍数/安全形状通过。
- **已证伪/更正的旧猜测**：
  - ~~首个差异是 `n6 conv0 c0_out`（7×7 pad0）~~：该差异仅 1 ULP（2035/143360 元素；max_abs 9.77e-4），单节点/注入
    本地全链后仍 max_abs=0.0148277/fail0/argmax904；7×7 形状本身在 kc-ir 探针下正常（K7 正常）。
  - ~~新 f32 BN 通路 / BN 放大~~：BN0 f32 链与设备 exact/1 ULP，且单节点复现不经过 BN。
  - ~~诊断导出覆盖/别名误配~~：`compare_report_kcir_diag.json` 中 `conv0full` 被按 size 误配到 bias 后 `v_conv0_fwd`
    是旧 compare 脚本问题；已修正为 `conv0full → s_conv_resnetv22_conv0_fwd`（raw pre-bias）并重生成
    `compare_report_kcir_diag_v2.json`，首个大误差层仍为 `v_resnetv22_stage1_conv0_fwd`。见 §11.1 别名更正段。
  - ~~bias/BN/copy2d 组装损坏~~：单节点 `stage1_conv0` 几何复现与 `conv0full`/下游拷贝结果已排除。
- **`squeezenet11` 关联**：`notes/xmnpu-conv-geometry.md` §9（kc-ir 20:38）已离线闭环：conv13（K1, C256 OC48 K1 p0）
  单节点 PASS，首 NaN 来自 unsafe 几何 conv9/conv12 污染下游导致的 conv13 256 通道求和溢出；与 resnet 同源同修复；
  不再归因 conv25 OC 分块/convgen；保留旧 plan 失败现场，不重试，待 lowering 规避后新 sha 重跑。
- **修复与重跑流程**（等待中，当前不触设备、不改生产文件）：
  1. kc-conv lowering 几何规避/修复 + kc-guard 模板/白名单复核（新 ELF/新 plan 须 preflight 0 ERROR）。
  2. 重新 `PYTHONHASHSEED=0` 编译 `resnet18_v2`、`squeezenet11` → 记录新 plan sha → `--local-only` PASS。
  3. 报 lead 按新 sha 放行真机队列（先 resnet/squeezenet，再 `mobilenetv2` 等；其余 8 个 local PASS 模型报告已就绪）；
     单次、持 `.devlock` + 远端 `timeout`、前后健康检查、失败立即停止存现场，不重试旧 plan。

## 13. 几何规避后本地预检（20:43，未上机；已完成）

`PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models resnet18_v2 squeezenet11 --local-only
--work-root /tmp/xmnpu_postfix_local --report-dir /tmp/xmnpu_postfix_local_reports`，工具链 lowering 20:36:41 / convgen 20:37:21 /
guard 20:27:56：

- `resnet18_v2`：plan `ad2ea1cf4ff7e4fb66641590dee1b7f6644738584a7a56e70c6ab6d8425d2fd1`，1,989,195 B / 809 bufs / 894 emitted /
  ELFs 9；local max_abs 0.0148277、max_ulp 444（旧 12482）、nz 444、fail 0；guard 0 err / waived 608；stats `conv_width_pad=7`
  （stage1 W56→64、stage2 W28→32 等）、copy2d 62、dense_cvt 20。报告 `/tmp/xmnpu_postfix_local_reports/m1_resnet18_v2.json`。
- `squeezenet11`：plan `c037dece7d4654d428a23144943818a1a6ee36b8efa8b48a330d2d8e62688098`，1,177,202 B / 887 bufs / 358 emitted /
  ELFs 8；local max_abs 0.0152433、max_ulp 328、nz 60、fail 0；guard 0 err / waived 586；stats `conv_width_pad=4`
  （conv3/6 W55→64、conv9/12 W27→32）、copy2d 40。报告 `/tmp/xmnpu_postfix_local_reports/m1_squeezenet11.json`。
- stage dump：`/tmp/xmnpu_m1_squeeze_dump/postfix/`（824 buffers + 65 ONNX stage 解码，plan sha c037 一致；relu9/relu12/pool2/conv9/conv12 finite）。
- 单测 23/23 PASS；旧冻结 device FAIL 报告未覆盖，已另存 history 文件。

## 14. 20:50 修复后真机队列：resnet18_v2 仍 FAIL，队列停止

- lead 20:46 批准顺序：resnet18_v2 → squeezenet11 → mobilenetv2 → densenet121 → tinyyolov2 → emotion_ferplus；
  单模型 fresh compile 断言 plan sha、local+guard PASS、单次、持 `.devlock` + 远端 timeout、前后健康检查、失败即停。
- 包装器 `/tmp/xmnpu_m1_queue_2047/run_queue_guarded.py`（工具+ELF 快照 357 文件，before/at-device/after 均未变）；队列第一项
  `resnet18_v2` 20:50:08–20:50:22 执行：
  - fresh precheck：plan sha `ad2ea1cf…` 与批准一致，local PASS（max_abs 0.0148277 / max_ulp 444 / fail 0），guard 0 err waived 608，
    staging ok、ELFs 9、unbound=[]、missing_elfs=[]；
  - 真机单次：**FAIL** max_abs=3.2763142585754395、max_ulp=31329、fail_count=960/1000、close_frac=0.04；rc=0、timeout=False、
    LaunchGraphAsync=0 / StreamSync=0 / DeviceSync=0（无 fault）；instantiate 416.202ms、sync 52.452ms、总 9.61s；
  - 健康：before / pre-device / after 均 `ok=True`，boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变、uptime 3d16:59、
    `uid=0(root)`、MemAvailable ~8.0GB；
  - 证据：`models/reports/m1_resnet18_v2.json`（device FAIL，保留 local/guard/staging）；旧 18:31 FAIL 备份
    `models/reports/m1_resnet18_v2_history_device_fail_1831.json`；console `/tmp/xmnpu_m1_queue_2047/console_resnet18_v2.log`；
    sidecar `/tmp/xmnpu_m1_queue_2047/resnet18_v2/device_summary_20261221_205008.json`；device.log
    `/tmp/xmnpu_m1_queue_2047/logs/resnet18_v2.device.log`（完整在 work_dir `.../device_20261221_205008/`）；
    out_0.bin 同 work_dir。
- 对比旧冻结：fail 976→960、max_abs 5.967→3.276，有变化但仍明显错误；几何规避未在真机闭环，待 kc-conv/kc-ir 离线归因。
- **队列状态**：FAIL 后立即停止；`squeezenet11`、`mobilenetv2`、`densenet121`、`tinyyolov2`、`emotion_ferplus` 本次**未执行**，
  旧 `m1_squeezenet11.json` 等报告未覆盖；未重试、未再触设备。

## 15. 21:50 状态快照：10 模型 local PASS、blocked 重扫与报告保护

### 15.1 当前 10 个 local PASS 模型（main reports，`PYTHONHASHSEED=0`）

| 模型 | suite | plan sha256（前 12） | local max_abs | ULP all / nz | fail | 容差 | 报告时间（UTC） |
|---|---|---:|---:|---|---:|---|---|
| `mnist` | M1 | `0804bed6de94` | 0.005829215 | 10 / 10 | 0 | 0.02/0.02 | 21:32:15 |
| `super_resolution` | M1 | `baa804278ab7` | 0.001935482 | 6519 / 878 | 0 | 0.02/0.02 | 21:32:15 |
| `mobilenetv2` | M1 | `e38fce09df94` | 0.044276238 | 15191 / 15191 | 0 | 0.05/0.02（声明） | 21:32:22 |
| `squeezenet11` | M1 | `c037dece7d46` | 0.015243292 | 328 / 60 | 0 | 0.02/0.02 | 21:32:17 |
| `resnet18_v2` | M1 | `ad2ea1cf4ff7` | 0.014827728 | 444 / 444 | 0 | 0.02/0.02 | 21:32:18 |
| `densenet121` | extended | `983c945c6b35` | 0.019639015 | 11202 / 1022 | 0 | 0.02/0.02 | 18:00:34 |
| `emotion_ferplus` | extended | `d574e385d7e7` | 0.001530960 | 46 / 46 | 0 | 0.02/0.02 | 18:09:45 |
| `tinyyolov2` | extended | `cf36031a07ac` | 0.016690254 | 12294 / 12294 | 0 | 0.02/0.02 | 17:55:39 |
| `ultraface_rfb320` | extended | `1d6f08daf730` | 0.000973821 | 623 / 145 | 0 | 0.02/0.02 | 21:32:26 |
| `shufflenetv2` | extended | `a70bb25c2d6b` | 0.035398960 | 1177 / 1177 | 0 | 0.02/0.02 | 21:32:28 |

- `densenet121` 在 kc-ir 18:00 standalone BN f32 修复后默认 `0.02/0.02` 即通过（max_abs 0.019639、fail 0、argmax=539、top5 同序），
  **无需任何容差特批**；此前 17:25 失败属 f16 BN 放大约 20× 的精度问题，非算子 bug。
- 21:32 `local-only` 批跑覆盖了 10 个可运行模型并刷新 main reports；`densenet121`/`emotion_ferplus`/`tinyyolov2` 早先报告保持原时间。
- 主报告刷新前置：kc-ir 于 21:32 跑本地批时覆盖了设备通过/失败报告；已按备份恢复为历史设备文件（见 15.3）。

### 15.2 blocked 模型重扫（21:49–21:50，临时目录 `/tmp/xmnpu_m1_rescan_2150`）

命令：`PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models candy mosaic googlenet inceptionv1 efficientnet_lite4
--local-only --work-root /tmp/xmnpu_m1_rescan_2150/work --report-dir /tmp/xmnpu_m1_rescan_2150/reports`（未覆盖正式报告；日志 `run.log`，RC=1）。

| 模型 | 结果 | 缺口（`E_LOWERING_UNSUPPORTED`） | 备注 |
|---|---|---|---|
| `candy` | blocked | `InstanceNormalization x1` | Pad/Resize 已解，仅剩 InstanceNorm |
| `mosaic` | blocked | `InstanceNormalization x1` | 同上 |
| `googlenet` | blocked | `LRN x1` | 等 kc-asm 补 LRN |
| `inceptionv1` | blocked | `LRN x1` | 同上 |
| `efficientnet_lite4` | blocked | `Conv x1` | 含 grouped/5x5 depthwise Conv（blocks_5/6/7/...） |

### 15.3 设备证据保全与当前真机状态

- 现有历史设备文件：`m1_mnist_history_device_pass_1830.json`、`m1_super_resolution_history_device_pass_1604.json`、
  `m1_squeezenet11_history_device_fail_1656.json`、`m1_resnet18_v2_history_device_fail_1831.json`、
  `m1_resnet18_v2_history_device_fail_2050.json`（20:50 ad2ea1cf 完整 device 报告，199,370 B，22:38 自
  `/tmp/xmnpu_m1_queue_2047/resnet18_v2/device_20261221_205008/report.json` 归档）、
  `m1_resnet18_v2_history_device_fail_2050_evidence.json`（同次 sidecar：stdout_tail/健康检查/对比）、
  `m1_squeezenet11_history_local_pass_c037dece.json`（c037 local/guard PASS 快照，22:38 归档，待真机）。
- 20:50 后队列保持冻结，未触设备；`squeezenet11` 新 plan `c037dece…` 与 `mobilenetv2`/`densenet121`/`tinyyolov2`/`emotion_ferplus` 未上机。
- 新增离线比对脚本 `/tmp/xmnpu_m1_diag_compare/compare_dumps.py`（env 自 `env_resnet.npz`，device dump 来自 `diag_kconv2`）：
  输出逐 buffer max_abs/mean_abs/max_ulp/fail/first_bad，供 kc-conv2 新 plan 增导诊断直接使用；
  对 `diag_kconv2` 复算确认首坏 `s3_conv1` max_abs=0.776611、fail=22626（atol/rtol 门禁）、first_bad=1549。
- **待 lead 放行/下一步**：① 等 kc-conv2 task-64 修复（22:35 dump C 根因见 §16）；旧假设 "stage3_conv1 附近 convgen full-res" 已由 §16 修正；
  ② 修复后先 local+guard（新 sha），再按 lead 队列放行真机；③ 5 个 blocked 随 InstanceNorm/LRN/Conv 支持逐步解锁并 local 复跑；
  ④ all M1 5/5 真机 PASS 后再标 task-42 complete。

## 16. 22:36 根因同步（K=1 width_pad 漏网）与修复轮准备

> 状态：**设备队列继续冻结**；等 kc-conv2 task-64 完成 → lead 冻结新 plan 并发放行通知；本次仅做模板/证据/清单准备，无生产代码改动、无设备操作。

### 16.1 resnet18_v2 新失败根因（lead 22:36 同步 kc-conv2 dump C 结论）

- `ad2ea1cf…` 新 plan 最早坏层 = **`stage2_conv2`**：1×1 stride-2 Conv，`C=64→OC=128`，`W=56`；
  原因是 width_pad 仅对 `K>1` 生效，漏掉 `K=1` 的 unsafe 几何。
- **`stage3_conv2`**（K=1 stride-2，`W=28`）同类；此前 21:00 后看到的 `stage3_conv1` 失配为其下游传播（旧判断 "convgen full-res 路径" 已修正）。
- 修复方案（kc-conv2 task-64）：K=1 也做 width_pad（右 pad 至 align16），本地重编+回归后通知 lead 冻结新 plan/sha；随后 lead 放行队列：
  `resnet18_v2` 单次先行 → `squeezenet11` → `mobilenetv2` → `densenet121` → `tinyyolov2` → `emotion_ferplus` →（后续 ultraface/shufflenet，extended 需 `--allow-extended-device`）。

### 16.2 新 plan 报告模板与历史证据保留路径

- 预置准备目录 `/tmp/xmnpu_m1_postfix_prep/`：
  - `README.md`（本轮流程、队列顺序、门禁、命名约定）
  - `M1_REPORT_TEMPLATE.md`（新 plan local/device 指标与产物模板）
  - `pre_fix_manifest.json`（22:39 主/历史报告 sha256、plan sha、工具/notes 快照）
  - `reports_backup_pre_k1fix/`（18 主报告 + 历史报告 + models.json，共 26 文件）
- 历史证据命名约定（主报告保留最新 mode 结果；每个不同 plan 的结果都留历史副本）：
  - local：`models/reports/m1_<id>_history_local_pass_<sha12>.json`（设备运行覆盖 main 前复制）
  - device：`models/reports/m1_<id>_history_device_{pass,fail}_<HHMM>_<sha12>.json`
  - fail sidecar：`m1_<id>_history_device_fail_<HHMM>_evidence.json`
- 当前已归档：
  - `m1_resnet18_v2_history_device_fail_2050.json`（完整 device 报告，plan `ad2ea1cf4ff7…`，mode=device/fail，199,370 B）
  - `m1_squeezenet11_history_local_pass_c037dece.json`（plan `c037dece7d46…`，mode=local/pass，82,605 B）
  - 既有 4 份 16:04–18:31 历史设备文件（§15.3）+ 20:50 sidecar evidence 均在。

### 16.3 squeezenet11 新 plan 待真机

- 新 plan `c037dece…`（1,177,202 B）：local PASS（max_abs 0.0152433、ULP 328 / nz 60、fail 0），guard 0 ERROR / waived 586；
- 旧冻结 `34fd892c…` 16:56 真机全 NaN（conv9/conv12 W27 unsafe + conv13 1×1 溢出 qNaN）证据保留；新 plan **尚未上机**，等 lead 队列放行（若 K=1 修复改变 plan 则按新 sha 重新 local+guard 后再放行）。

### 16.4 blocked 模型清单（21:49 重扫；仅剩 3 类缺口）

| 模型 | 状态 | 缺口（`E_LOWERING_UNSUPPORTED`） | 负责/备注 |
|---|---|---|---|
| `candy` | blocked | `InstanceNormalization x1` | kc-asm IN 内核中；Pad/Resize 已解 |
| `mosaic` | blocked | `InstanceNormalization x1` | 同上 |
| `googlenet` | blocked | `LRN x1` | kc-asm LRN 内核中 |
| `inceptionv1` | blocked | `LRN x1` | 同上 |
| `efficientnet_lite4` | blocked | `Conv x1`（grouped / 5×5 depthwise） | lowering/depthwise 支持待排期 |

### 16.5 M1 门禁快照（22:40 历史；最新见 §17.4）

| 模型 | 当前 plan | local | 真机证据 | 门禁 |
|---|---|---|---|---|
| `mnist` | `0804bed6de94…` | PASS | 历史 `e98a2f86…` device PASS（18:30，max_abs 0.00485265/fail0）；当前 plan 未重跑真机（lead 同意不重复跑） | 待 lead 确认 |
| `super_resolution` | `baa804278ab7…` | PASS | 同 plan device PASS（16:04，max_abs 0.00193548/fail0） | ✅ |
| `resnet18_v2` | `ad2ea1cf4ff7…`（历史）→ `11c443dc…` | PASS | 旧 `2db3be5a…`/`ad2ea1cf…`/`11c443dc…` 均 history device FAIL | ❌ 11c 22:50 FAIL，待新 plan |
| `squeezenet11` | `c037dece7d46…`（历史）→ `a4a3fd39…` | PASS | 旧 `34fd892c…` device FAIL（全 NaN） | ⏳ 等 resnet 修复后真机 |
| `mobilenetv2` | `edd47e1fef27…` | PASS | 无 | ⏳ 等队列放行 |

## 17. 22:50 `resnet18_v2`（11c443dc）真机 FAIL 与 root cause 同步（23:28）

### 17.1 真机结果（22:50，plan `11c443dc4faa4e7e68112c2337de96161c19a647b16bb7f03b423046fcd298cf`）

- 单次持锁设备运行：**FAIL**（rc=1，数值失败；无 device fault，sync 全 0，timeout=false，health before/after OK，boot_id/uptime 未变）。
- 指标：device `max_abs=1.1390295`、`max_ulp=27270`、`fail_count=850/1000`、`close_frac=0.15`、argmax=904（与 golden 一致）、
  corr=0.99037、mean_abs=0.22746；instantiate 402.998 ms、sync 57.06 ms、elapsed≈9.88 s。
- 输出：`out_0.bin` 4096 B（逻辑 1000 个 f16，min -4.8359/max 6.8164，无 NaN/Inf；golden range -4.8431..6.5272）。
- 本地同 plan `11c443dc` PASS（max_abs 0.0148277、ULP 493/nz 478、fail 0、guard 0 ERROR/waived 608、staging 303/303、9 ELFs）。
- 主报告 `models/reports/m1_resnet18_v2.json` 已更新为 mode=device/fail；历史副本
  `m1_resnet18_v2_history_device_fail_2252_11c443dc4faa.json`、`m1_resnet18_v2_history_device_fail_2252_evidence.json` 与
  local PASS 副本 `m1_resnet18_v2_history_local_pass_11c443dc4faa.json` 均在；队列立即停止，后续 5 个模型未执行。

### 17.2 离线对拍与首坏层

- 真机 dump `/tmp/xmnpu_conv2_work/diag_kconv2_d/` 与本地 11c env `/tmp/xmnpu_conv2_work/env_resnet_11c443dc.npz`
  按 plan 输出/中间 buffer 对拍（`/tmp/xmnpu_m1_diag_11c/compare_new.py`、`local_vs_kconv2_d_i.json`）：
  stage2/3 的 K1 width_pad 层、`s4_conv0` 均已与本地一致；**首个大误差层 = `v_resnetv22_stage4_conv2_fwd` / `s4_conv2`**
  （max_abs 0.067398、>0.01 共 2694/25088、corr 0.9635），之后 `stage4_activation3`/`dense0` 为其下游传播。
- `s4_conv2` 结构（本地 env `/tmp/xmnpu_m1_diag_11c/s4_conv2_local_internal.npz`）：K=1×1 stride=2，C=256→OC=512，H=W=14，
  行分块 11+3（`c0_out` 11×14×512、`c1_out` 3×14×512、`full` 14×14×512），输出 7×7×512。
  形态：OC 0–191 与本地一致（err RMS≈2.5e-5 / max≈1.2e-4，corr≈0.999999）；**OC 192–511 全部有广泛误差**，
  err RMS≈0.007–0.009、max≈0.056–0.0674（相对 loc RMS 30–42%）、corr 0.932–0.962；误差集中在 row chunk0（logical 输出行 0–5），
  chunk1（输出行 6 = full row12）全 clean。误差与 `|loc|` 无关（非溢/舍入放大），逐 OC 拟合 D≈a·loc+b（a median 0.962）。
- 本地按输入 16 通道块拟合：bad OC 的 C-block0 贡献系数 median≈0.19、其余≈1.0，单块缺失解释不完全（残差 RMS 0.0065）；
  23:24 kc-conv2 单节点探针 11 例确认根因是 stock `convSplitHW` 输出第 10 行（OH-1）覆盖权重 smem C-block0（OH=11, OW=14, OC>256；
  C 无关；H10/H3、W13、W16、OC≤256、width_pad→W16 均通过）。

### 17.3 修复候选与冻结状态

- 候选：(a) K=1 也做 width_pad 到 16 对齐（`s4_conv2` W14→W16，行分块 10+4）；(b) OC 分块 ≤256。
  由 kc-conv2 本地对拍后落最小 hunk 并报新 plan sha/bytes；本代理不改生产 lowering/convgen/guard。
- 设备冻结中：不重试 11c443dc；等新 plan 到达后按 `PYTHONHASHSEED=0` fresh compile + local + guard 复验，再由 lead 放行队列
  `resnet18_v2` → `squeezenet11` → `mobilenetv2` → `densenet121` → `tinyyolov2` → `emotion_ferplus`。
- 相关工具文件：`notes/xmnpu-conv-geometry.md` §10、本地对比脚本 `/tmp/xmnpu_m1_diag_11c/`；旧 20:50 `ad2ea1cf` 报告与证据见 §16。

### 17.4 当前 M1 门禁快照（23:28）

| 模型 | 当前 local plan | local | 真机证据 | 门禁 |
|---|---|---|---|---|
| `mnist` | `0804bed6de94…` | PASS | 历史 `e98a2f86…` device PASS（18:30，max_abs 0.00485265/fail0） | 待 lead 确认（不重复跑） |
| `super_resolution` | `baa804278ab7…` | PASS | 同 plan device PASS（16:04，max_abs 0.00193548/fail0） | ✅ |
| `resnet18_v2` | `11c443dc4faa…` | PASS | 22:50 device FAIL（fail 850/1000、max_abs 1.13903、无 fault） | ❌ 待 kc-conv2 新 plan |
| `squeezenet11` | `a4a3fd39bcae…` | PASS | 历史 `34fd892c…` device FAIL（全 NaN）；`a4a3fd39` 未上机 | ⏳ 等 resnet 修复后队列 |
| `mobilenetv2` | `edd47e1fef27…` | PASS | 无 | ⏳ 等队列放行 |

扩展 local PASS（6）：`densenet121`（`1a9579ca…`）、`emotion_ferplus`（`d574e385…`）、`tinyyolov2`（`f693ae4f…`）、
`ultraface_rfb320`（`3584ca13…`）、`shufflenetv2`（`bc021dc7…`）；blocked 5（candy/mosaic InstanceNormalization、googlenet/inceptionv1 LRN、
efficientnet_lite4 Conv）；2 个 int8 + `tinyyolov3` 为非 v1 诊断（主报告 `models/reports/m1_*.json` 为准）。

## 18. 2026-12-22 00:30 最新状态：resnet18_v2 真机 PASS / squeezenet11 新 plan 真机全 NaN / NaN 聚合修复

### 18.1 `resnet18_v2` 新 plan 真机 PASS（23:43）

- 计划：`PYTHONHASHSEED=0` fresh compile sha `47856198b7874ab9460af37f2c20babbcef66e0e1e0fd5cfe93a280a841c4c07`，
  `plan_bytes=2,016,896`（813 buf / 2992 node）；修复为 kc-conv2/kc-ir 合成几何修复后的新 plan（相对 11c443dc 变更
  stage4_conv2/相关 K1 非对齐宽度处理），不触碰 production lowering。
- 本地：max_abs=`0.014827728271484375`、ULP 493、fail 0；guard strict 0 ERROR / waived 608；报告 `models/reports/m1_resnet18_v2.json`（pass/device）。
- 真机：wrapper `/tmp/xmnpu_m1_queue_2342/run_queue_guarded.py`（helpers `freeze_snapshot`/capture/staging/preflight/health，375 文件快照前后一致），
  `rc=0`、timeout false、elapsed≈9.82s、instantiate 399.933ms、sync 52.804ms、health before/after OK、boot_id `26dedf3e-…`、无 fault；
  device max_abs=`0.014827728271484375`、max_ulp=458、fail/mismatch=0、close_frac=1.0；guard 0 ERROR / waived 608。
- 证据：device dir `/tmp/xmnpu_m1_queue_2342/resnet18_v2/device_20261221_234345/`，sidecar
  `.../resnet18_v2/device_summary_20261221_234345.json`，历史报告 `models/reports/m1_resnet18_v2_history_device_pass_2344_47856198b787.json`；
  原 11c443dc 失败证据/历史保留在 `models/reports/m1_resnet18_v2_history_device_fail_*.json`。

### 18.2 `squeezenet11` 新 plan 真机 FAIL 全 NaN（23:44）与根因候选

- 计划：`ca5e3591def8f0d417223aae92ecf4e629ba00c72e6b2f21ac47e963f19350aa`，`plan_bytes=1,338,691`（930 buf）；本地 max_abs=`0.015243291854858398`、
  ULP 328 / nonzero 58、fail 0、guard strict 0 ERROR / waived 586（416.055ms）。
- 真机：wrapper 同队列；`rc=0`、timeout false、elapsed≈6.11s、instantiate 256.63ms、sync 48.365ms、health OK / 无 fault；
  **output 1000/1000 NaN**（`nan_test=1000`、`nonfinite_mismatch=1000`、`finite_count=0`、`close_frac=0`），报告 `models/reports/m1_squeezenet11.json`（fail/device）。
  证据：device dir `/tmp/xmnpu_m1_queue_2342/squeezenet11/device_20261221_234431/`、sidecar
  `.../squeezenet11/device_summary_20261221_234431.json`、历史 `m1_squeezenet11_history_device_fail_2344_ca5e3591def8.json`
  + evidence JSON；本地 env `/tmp/xmnpu_m1_squeeze_dump/ca5e3591/`（827 dumped env buffers + 65 stage npy；脚本 `/tmp/xmnpu_m1_squeeze_dump/dump_squeeze.py`）。
- **输出 sha256 口径澄清**：raw `out_0.bin` 4096B sha256=`0db077f6120da1c3908b10f6f0c095facfea597f1d94aca3f623f9a2332b63ed`
  （与 16:56 旧失败 raw 文件一致）；报告 `outputs[0].sha256=32736028be212da574e220e6659976e7b518fb54f6b113526dcaacc70b4e6178`
  是 decoded 2000B payload（1000 个 f16）sha，不矛盾。
- **离线首层调查（未完结）**：device log 930 buf（初始 parser 只读 919 是 bug），无 VA 重叠/别名；`in_data`、`conv0` 权重/偏置、`xpad` 的 FNV 与本地 env 一致；
  但 `v_conv0`/`s_conv_conv0` 等 FNV 从旧 16:56 失败（34fd892c）起就与本地不同，说明 full-buffer FNV 无法直接定位 NaN（可能 1 ULP/guard/tail 差异）；
  本地 `v_pool3` 正常（range -4.816..4.492、no NaN），device 全 NaN。**0x55 字节启发式**（raw`0x55` 计数对比 device `size - changed_vs_0x55`）显示
  conv25/relu25 是首个 d55=0 的 buffer（本地 671/651/499 → device 0/0/0），而 conv0–24 仍含近似正常分布的 0x55 字节（不代表无错，只说明非全 NaN 填充）。
- **kc-ir 假设（00:08）**：当前 plan 75 个 convSplitHW 节点全部被 guard 判 safe，但其中 4 个是未 width_pad 的直接 stock conv：
  `conv15/conv18`（H=W=13,K3,p1,OW=13,C48,OC192）与 `conv21/conv24`（H=W=13,K3,p1,OW=13,C64,OC256），因 `_conv_width_pad_delta` 的
  `OW<=16 and KH!=1` 豁免未 pad；历史探针只测过 C64/OC64。若设备窗口允许，建议单节点探针确认 conv15 几何；确认后修复方向是去掉该豁免（全 pad，
  真正修复由 kc-conv2/lead 定 scope）。本代理已回复并补充上述 0x55 启发式与 conv0–24 观察；**设备冻结，不自行跑探针/其余模型**。
- **NaN 聚合修复**：`tools/xmnpu_e2e_model.py` 已增加非有限计数与 all-nonfinite 处理（`max_abs` 等全为 None 而非 0.0；`ulp_nonzero.pass=False`；
  保留 raw ULP sentinel 为诊断字段）；`models/reports/m1_squeezenet11.json`、`..._2344_...json`、`..._2344_evidence.json`、旧 `..._1656.json`
  已打字段补丁；`tools/test_xmnpu_e2e_model.py` 新增 2 个 NaN 回归测试。**当前测试 22/25，失败 3 项为 kc-ir 容差改动尚在落盘中的暂态**
  （candy/mosaic tolerance 期望 `provisional=True`、extended device gate/local drive 旧 blocked 断言）；我们暂停编辑上述两文件与 `models/models.json`，
  等 kc-ir 完成后刷新 core 测试与 notes 数字。

### 18.3 队列 / 18 模型当前状态（00:30，主 reports 为准）

- M1 五模型：`mnist` local PASS（plan `0804bed6…`；历史 device PASS 证据保留）、`super_resolution` local+device PASS（`baa80427…`）、
  `resnet18_v2` local+device PASS（`47856198…`）、`squeezenet11` local PASS / device FAIL 全 NaN（`ca5e3591…`，待根因修复）、
  `mobilenetv2` local PASS（`edd47e1f…`，待队列放行）。
- 扩展：`candy` (`b17438ef…`, local PASS max_abs 0.68718 under lead 容差方案 A atol=0.6/rtol=0.02)、`mosaic` (`d47526af…`, PASS 1.33270)、
  `densenet121` PASS、`emotion_ferplus` PASS、`tinyyolov2` PASS、`ultraface_rfb320` PASS、`shufflenetv2` PASS（共 8 extended pass报告）。
  blocked：`googlenet`（LRN×1）、`inceptionv1`（LRN×1）、`efficientnet_lite4`（Transpose×1）；非 v1 诊断 fail：`tinyyolov3`（Loop）、
  `mobilenetv2_int8`（QLinearAdd contrib domain）、`shufflenetv2_int8`（u8 MaxPool）。
- 设备冻结：在 lead/kc-conv2 给出 squeezenet 根因/修复或放行前不运行任何真机，包括队列余下 `mobilenetv2 → densenet121 → tinyyolov2 → emotion_ferplus`；
  不重试失败 scene。candy/mosaic 容差依据 `notes/xmnpu-candy-mosaic-f16-tolerance.md`（lead 裁决方案 A，仅此二模型；`models/models.json`/test 由 kc-ir 更新）。
- TODO：等 kc-ir 完成 tolerance hunk 后跑 `tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py`（期望 25/25），刷新本文件/`notes/xmnpu-m1-smoke.md`
  顶部与 §18 数字；跟进 squeezenet 根因（conv15 几何探针/全 pad 修复）后由 lead 放行新 plan 本地→真机，再继续队列。

## 19. 全量 width_pad 新冻结队列 0036（2026-12-22 00:35–00:45）

### 19.1 冻结与放行

- kc-ir 落完整数容差迁移（candy/mosaic 方案 A atol=0.6,rtol=0.02，models.json/test 同步），00:46 本代理复跑
  `tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py` **25/25 PASS**。
- lead m05230 放行 8 模型串行队列；`/tmp/xmnpu_m1_queue_0036/` 下保存 375 文件工具快照、`reports_before/`、
  `preflight/<model>/report.json`、`preflight/<model>/device/plan.xkg`。8 模型 fresh local 全部 PASS（plan sha/bytes/bufs 与 lead 给定一致、
  guard 0 ERROR、staging ok）；各模型 local-pass 报告已归档 `models/reports/m1_<id>_history_local_pass_0039_<sha12>.json`。
  kc-conv2 00:39 补充：新规则所有方核 K≥1 且 OW%16!=0 右 pad 到 16 对齐（无 K1/小宽度豁免）；squeeze 新 plan 中 conv15/18、conv21/24
  W13→16 pad，conv25 仍 3 OC 块，resnet 相对 47856198 变 7 个 K3 层+K1 convgen+dense0 W1→16（dense0 padded sum=523264 经真机 PASS）。

### 19.2 运行结果（串行、持 .devlock、timeout=150s/20s、快照前后一致）

| 顺序 | 模型 | plan sha12 | 本地 | 设备结果 | 备注 |
|---|---|---|---|---|---|
| 1 | squeezenet11 | `8629fa11a099` | PASS max_abs 0.0152433/guard 0/waived 586 | **PASS** max_abs 0.01914954、ULP 121、fail 0；instantiate 273.962ms、sync 49.266ms、6.03s | 历史 `m1_squeezenet11_history_device_pass_0038_8629fa11a099.json` |
| 2 | resnet18_v2 | `1c7db427d821` | PASS max_abs 0.0148277/guard 0/waived 608 | **PASS** max_abs 0.01482773、ULP 458、fail 0；instantiate 450.778ms、sync 56.417ms、10.72s | 历史 `m1_resnet18_v2_history_device_pass_0038_1c7db427d821.json` |
| 3 | mobilenetv2 | `04a6102f86d8` | PASS max_abs 0.0423231/guard 0/waived 608/staging ok | **FAIL rc=139 SIGSEGV**（runner instantiate 时；无输出、未 sync；fault 0x48；instantiate 之前 health OK、无重启） | 主报告 device/fail；历史 `..._device_fail_0039_...` + evidence；队列立即停止 |
| 4–8 | densenet121/tinyyolov2/emotion_ferplus/mnist/super_resolution | — | 各自 local PASS | **未运行**（SAFETY_STOP） | 待 lead 决定新方案后再放行 |

- 设备运行前后 health 均 OK：boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变、uptime 连续、`su -c id` 正常；无 reboot、无 kernel fault。
- 设备日志（含 `instantiate` 前后）在 `/tmp/xmnpu_m1_queue_0036/logs/<model>.device.log`；mobilenetv2 末尾：
  `graph edges skipped (n=11380 > 4096; n*n inspection too large)`、`instantiate: graph nodes=11380 (segment 0..11379)`，
  随后 `libc: Fatal signal 11 (SIGSEGV), code 1 (SEGV_MAPERR), fault addr 0x48 in tid ... (xmnpu_kgraph_ru)`。

### 19.3 mobilenetv2 SIGSEGV 离线分析

- 运行/编译层面无 staging/guard 错误：local PASS、plan `04a6102f…` 6,862,858 B/2726 bufs、staging ok、guard 0 ERROR/waived 608；
  E2E 无 retry、设备无重启；问题发生在 `midaGraphInstantiate` 前/内（stdout 刚打印完 instantiate 入口，无 `midaGraphInstantiate ->` 返回行）。
- 已知 libxnumd 图规模上限：`notes/xmnpu-fsr402-fast.md` §9.1 记录 compiled 7081 节点/argbytes 1,622,452 OK，7082/1,622,560 FAIL；
  多 buffer 6000 节点即崩；单次 instantiate **≤3000 节点最稳**；`--split-nodes 3000 --no-inspect` 将 plan 节点表分片逐片 instantiate
  （`tools/npu/src/xmnpu_kgraph_run.cpp:767-891` 支持，`tools/xmnpu_fsr402_fast.py` 对 >4096 自动加）。
- E2E `tools/xmnpu_e2e_model.py` 目前不传 `--split-nodes/--no-inspect`；mobilenetv2 为 **11380 graph nodes**，远超单次上限；
  resnet（3242）/squeeze（2176）未超限且 PASS。
- 待定方案（lead/kc-conv2/kc-ir 决定）：① e2e runner 加自动 `--split-nodes 3000 --no-inspect`（需 tools 写权限/授权）；② kc-conv2/kc-ir 降低
  kgraph 节点数；③ 调整队列。**本代理未改 tools，未触设备，等 lead 指示。**

## 20. 最新验收闭环（2026-12-22 01:18；M1 gate PASS）

### 20.1 M1 Gate 结论（lead 01:18 确认）

**M1 门禁（5 个目标模型）判 PASS/达标**：`mnist`、`super_resolution`、`resnet18_v2`、`squeezenet11`、`mobilenetv2` 均有真机 PASS 证据；
其中 `mnist`/`resnet18_v2`/`squeezenet11`/`mobilenetv2` 为最新冻结 plan 的 device PASS（主报告）；`super_resolution` 保留 16:04 旧单图真机 PASS 证据
（plan `baa80427…`，max_abs=0.001935482、fail 0），**自动 split 新路径尚未重验，待 kc-ir 定位 tinyyolov2 后按 lead 放行重跑**。

| M1 模型 | 当前主报告 plan sha256（sha12） | 当前主报告 | 真机证据（history / 主报告） |
|---|---|---|---|
| `mnist` | `5c650c473905…` | device PASS（01:16）max_abs=0.00485265 / ULP 10 / fail 0；49 nodes 单图；instantiate 6.967ms、sync 1.494ms、elapsed 1.77s | `m1_mnist_history_device_pass_0116_5c650c473905.json`；`m1_mnist.json`；旧 `e98a2f86…` 1830 PASS 保留 |
| `super_resolution` | `baa804278ab7…` | local PASS max_abs=0.001935482 / ULP 6519（nz 878）/ fail 0 | 16:04 真机 PASS `m1_super_resolution_history_device_pass_1604.json`（旧单图；新 split 待重验） |
| `mobilenetv2` | `04a6102f86d8…` | device PASS（00:55）max_abs=0.040369987 / ULP 15115 / fail 0；自动 split 4 段（3000/3000/3000/2380）；sync 均 0；elapsed 24.337s | `m1_mobilenetv2_history_device_pass_0056_04a6102f86d8.json`；`m1_mobilenetv2.json` |
| `squeezenet11` | `8629fa11a099…` | device PASS（00:38）max_abs=0.01914954 / ULP 121 / fail 0；单图；instantiate 273.962ms、sync 49.266ms、elapsed 6.03s | `m1_squeezenet11_history_device_pass_0038_8629fa11a099.json`；`m1_squeezenet11.json` |
| `resnet18_v2` | `1c7db427d821…` | device PASS（00:38）max_abs=0.014827728 / ULP 458 / fail 0；单图；instantiate 450.778ms、sync 56.417ms、elapsed 10.72s | `m1_resnet18_v2_history_device_pass_0038_1c7db427d821.json`；`m1_resnet18_v2.json` |

### 20.2 扩展模型真机 PASS 与阻断

- **device PASS**：`densenet121` `1972129af7f5…`：max_abs=0.023545265 / ULP 10554 / fail 0；split 3 段（3000/3000/2042；instantiate 473.893/458.79/299.316ms），
  after-health OK；`m1_densenet121.json`、`m1_densenet121_history_device_pass_0101_1972129af7f5.json`（队伍 0100，timeout 150s）。
  `emotion_ferplus` `feb347374a09…`：max_abs=0.00165303 / ULP 46 / fail 0；937 nodes 单图（no split，无 `--in-list`），instantiate 98.459ms、sync 14.673ms、elapsed 6.01s；
  `m1_emotion_ferplus.json`、`m1_emotion_ferplus_history_device_pass_0116_feb347374a09.json`（队伍 0116，mnist timeout 60 / emotion 90）。
- **tinyyolov2 阻断（`25dc00342b1e…`）**：
  - 首次（queue 0100，01:02）因 lead in-list 修复前 adb argv 过大：**`OSError: [Errno 7] Argument list too long: 'adb'`**（staging 2128 个 in 文件=4261 tokens/149,572B；`build_device_command` 拼成单条 adb arg 超 `MAX_ARG_STRLEN`），**尚未触发 NPU**、无输出、无 fault、健康 OK；报告 device fail、history `m1_tinyyolov2_history_device_fail_0102_25dc00342b1e.json` + evidence 保留。
  - lead 01:06 在 `tools/xmnpu_e2e_model.py`/test 落 **`--in-list inlist.txt`**（>32768B 或 >512 项时写 `inlist.txt`，runner 参数不再展开；manifest 增 `in_list/in_file_count/in_arg_bytes`；runner 支持见 `xmnpu_kgraph_run.cpp` `--in-list`；新增单测），复跑 **27/27 PASS**。
  - 01:09 新快照重放（queue 0109，375 files，`in_list=True, in_file_count=2128`；bounds/条目/sha 校验通过）：仅 **第一段（nodes 0..2999）** 执行；
    `midaGraphInstantiate -> 0 (305.582ms)` → `LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 (3807.640ms)` → `graph-launch nodes=9916 ... FAILED` stderr `graph run failed rc=8`；
    后 3 段未跑、`outputs/` 空；仍无 fault、无重启、health before/pre/after OK；报告 `m1_tinyyolov2.json` device fail、history `..._device_fail_0110_25dc00342b1e.json` + evidence；
    sidecar `/tmp/xmnpu_m1_queue_0109/tinyyolov2/device_summary_20261222_010903.json`；device log 在 `.../device_20261222_010903/device/device.log`（23586–23589 行）。
  - 第一段节点组成：9916 全图 = convSplitHW 1060 + copy2d 5365 + gatherHalfTmaSt 1984 + tile_max_f16 1472 + add18/mul9/min8；首段 3000 = 26 convSplitHW + 1508 copy2d +
    835 gatherHalfTmaSt + 625 tile_max_f16 + 3 add + 2 mul + 1 min。首段 26 个 conv 都是 `n3_s_cchunk_0…n78_s_cchunk_400`（H18 W416 C16 OC16 K3 pad1 stride1，
    p5 276480 + p6 239616 + p7 4608 = 520704 < 524288）。`StreamSync=10` 是已知 ~3.8s 内核异常/挂起返回，未定位到具体节点（kc-ir/kc-conv2 离线分析中；**不重试、不触设备，等 lead 放行**）。
- **其余**：googlenet 主报告已于 01:23 刷新为 **local PASS**（plan `efade609…`，3,007,837 B，5283 nodes，split 3000，max_abs=0.0004986/ULP6/fail0，guard 0/698，staging in_file_count=282；独立运行一致性确认；`waiting_device=true`，旧 blocked 报告存为 `m1_googlenet_history_blocked_1725.json`）；
  `inceptionv1` LRN、`efficientnet_lite4` Transpose/grouped Conv 仍 blocked；tinyyolov3/两个 int8 仍为非 v1 诊断或 P1 二期项。

### 20.3 测试、冻结与复现

- 工具测试：`PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py` → **27/27 PASS**（01:07，含 in-list 单测；NaN 聚合、容差方案 A 已在其中）。
- 当前工具（01:18 核对）：`xmnpu_e2e_model.py` sha256 `1b7238837978a135…`（size 160899，01:06）；`test_xmnpu_e2e_model.py` `378124906b891045…`（79881B，01:07）；
  `xmnpu_lowering.py` sha256 `62c3409b18981bf399b60ce8078f7259bbc3a6be3daefe133a436e7586d02931`（177272B，00:58:50 冻结）；`xmnpu_convgen.py` 00:18 冻结；
  `xmnpu_graph_compiler.py` 23:27:42；`xmnpu_guard.py` 00:10:23；375 文件快照 `/tmp/xmnpu_m1_queue_0116/tool_snapshot.json` 在 mnist/emotion 全程不变。
- 真机执行采用 guarded wrapper（`/tmp/xmnpu_m1_queue_0116/run_queue_guarded.py` 等）：fresh 快照 before/at-device/after、local+guard+staging precheck、plan sha 断言、
  持 `.devlock` + 远端 timeout、单次、health before/pre/after、失败停队列不重试；`mnist` timeout=60s / `emotion_ferplus` timeout=90s（wrapper `RUNNER_TIMEOUTS`）。
- 复现命令（非真机，安全）：
  ```bash
  cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
  tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py
  PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models mnist --local-only --report-dir models/reports
  ```
  真机命令仅在 lead 按当前 plan sha 放行后、经 wrapper/持锁执行（示例见 `notes/xmnpu-m1-smoke.md`，不自行触设备）。

### 20.4 后续任务（lead 01:18 指派）

1. 整理 M1 交付文档：本报告/汇总表/复现命令、15+ 模型目标清单与现状（本 §20 已汇总当前；继续整理 §9 清单与 18 模型对照）。
2. 等解冻后：`googlenet` local PASS `efade609…` 真机（split 3000，主报告已刷新并标 waiting device）及 kc-ir 解锁模型逐批 precheck/真机。
3. 维护设备队列：当前 kc-ir/kc-conv2 离线诊断 tinyyolov2（勿上机）；`super_resolution` 新 split 重验、其余模型等 lead 放行；
   继续盯 `m1_googlenet.json`、`m1_inceptionv1.json`、`m1_efficientnet_lite4.json` 的 blocked→pass 更新，不修改生产编译器与设备系统分区。

## 21. 2026-12-22 01:30–01:52 队列 0133：tinyyolov2/superres PASS、googlenet FAIL 与报告刷新

### 21.1 M1 收尾：`super_resolution` 新 split 真机 PASS

- 队列 0133（稳定快照 558 文件、`/tmp/xmnpu_m1_queue_0133/tool_snapshot.json`）按 lead m05675 放行；M1 其余 4 个已有真机 PASS。
- `super_resolution` plan sha256 `baa804278ab745daf6bb05ad5639dc6e78329d2bfe17a2c6637f6e9b428d673d`（3,240,726 B，6519 nodes，split=3000 → 3 段 3000/3000/519）。
  fresh local max_abs=0.001935482 / ULP 6519 / fail 0，guard 0 errors/waived 432。
  真机（01:42:34–01:42:47，timeout 150）：device max_abs=0.001935482 / max_ulp=6455 / nz 942 / fail 0 / close_frac=1.0；
  3 段 sync 40.776/47.155/25.063 ms 均 0，instantiate_total 853.637ms，elapsed 9.37s；无 fault、rc0、timeout false、health/snapshot 不变。
  主报告 `models/reports/m1_super_resolution.json`（device/pass）；history `m1_super_resolution_history_device_pass_0142_baa804278ab7.json`、local history `..._local_pass_0142_...`；旧 16:04 单图 PASS 保留。

### 21.2 `tinyyolov2`：K_MAX=64 修复后 5 段真机 PASS

- kc-ir/kc-conv2 根因与修复：`_POOL_GATHER_K_MAX` 112→64（kc-ir 01:25 lowering sha `fd8b1832…`/后续冻结 `50796e92…`）+ lead 的 `--in-list` 与自动 split；新 plan `ba3db60e8170eb07d95cf0f6d91624f2a514dee5cfd4019cc2876041b0c0d2d3`
  （7,086,632 B，12,250 nodes/10,753 bufs，`--in-list` 3,573 行/213,415 B，split 3000 → 3000×4+250 共 5 段；gather K>64 数 0）。
- fresh local PASS：max_abs=0.016690254 / ULP 12256 / fail 0 / guard 0/waived 476；首段 26 convSplitHW（H18 W416 C16 OC16 K3 p1 smem 520704）含在新真机路径中。
- 真机（01:40:25–01:42:24）：**PASS**，device max_abs=0.015150070 / max_ulp=12367 / fail 0 / close_frac=1.0；5 段 sync 45.762/40.727/40.616/56.182/5.079ms（总 188.366ms），instantiate_total 2807.145ms，elapsed 109.23s；timeout false/rc0/无 fault/health OK/558 快照不变。
  主报告 `models/reports/m1_tinyyolov2.json` device/pass；history `..._device_pass_0142_ba3db60e8170.json`、`..._local_pass_0140_...json`；旧 fail 0102 E2BIG/0110 StreamSync=10 证据保留；sidecar `/tmp/xmnpu_m1_queue_0133/tinyyolov2/device_summary_20261222_014025.json`。

### 21.3 `googlenet`：新 split 真机 FAIL（StreamSync=10），停止待离线定位

- plan `efade60954c94e475afbc895ecf2cf26d51e6d9d6bea9f4220a06846f0682fcf`（3,007,837 B，5283 nodes，split=3000 → 2 段 3000+2283）；fresh local PASS max_abs=0.00049862/ULP6/fail0，guard 0/698，staging in_file_count=282、elfs 14。
- 真机（queue 0133，01:42:58–01:43:21，timeout 150）：首段 0..2999 `instantiate nodes=3000` → `midaGraphInstantiate -> 0 (240.873ms)` → `LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 (3806.405ms)` → `graph-launch nodes=5283 ... FAILED`，rc=8，elapsed 17.60s；无 fault、无输出、health before/after OK、快照不变。队列立即停止，未运行其它项、未重试。
  主报告 `models/reports/m1_googlenet.json` device/fail；history `m1_googlenet_history_device_fail_0143_efade60954c9.json` + `..._0143_evidence.json`；local history 保留；sidecar `/tmp/xmnpu_m1_queue_0133/googlenet/device_summary_20261222_014258.json`；device.log 14252 行/1,356,715 B。
- 离线日志审计（不是新设备运行）：无逐节点 exec/launch、无 buf dump（`--no-inspect` 且失败前未 dump）；末尾仅至 n1263_copy2d_5 依赖、`graph inspection skipped`、instantiate、StreamSync=10。首段 0..2999（末 n1263_copy2d_5，边界切 copy2d 链 n1263_copy2d_6）。
- 首段 kernel 组成：DemoAddKernel 2478、**fmaF32Kernel 288（全为 LRN 节点 n248..n992 `*_lrn__*`，u64 长度 262080×144、200704×72、77952×72）**、gatherHalfTmaSt 162（最大 block=32,56,1 ×9，其余 K≤48；全部 K≤64）、convSplitHW 64、Dense CVT 4+4。
  convSplitHW 64 个全部 guard safe：K7 p0 C16 OC64 W230 smem 509952（22×H16+1×H10）、H4 W34 C128 OC192 K3 p0 smem 516096（14）、H8 W64 C64 OC192 K3 p1 smem 520192（9）、H16 W32 C96 OC128 K3 p1 smem 518144（2）、H18 W32 C256 OC128 K1 p0 smem 507904（2）等；最大 smem 520192（tinyyolov2 PASS 已含 520704）。
- 后续（2026-12-22 02:04 根因已定，详见 §22）：kc-ir 定位为 **LRN 展开的 fmaF32Kernel 大 len 标量循环（288 个 >4096 节点，57.8M 元素）触发 ~3.8s StreamSync=10 超时**，不是工具/上下文 bug，也不是 local/数值失败；待 kc-ir/kc-asm 向量化 LRN 替代落地后重编、local PASS 再按 lead 放行真机。主报告 device/fail 保留并已写入 `root_cause`；不重试原 plan `efade60954c9`。

### 21.4 `inceptionv1` 报告刷新（waiting device）

- 来源：kc-ir 本地 PASS 报告 `/tmp/kc_ir_reports/m1_inceptionv1.json`（生成 2026-12-21T17:32:46Z）；kc-model 独立导入并标注 `waiting_device=true / device_status=waiting_device`，备份旧 blocked 报告到 `models/reports/m1_inceptionv1_history_blocked_1725.json`。
- 数据：plan sha256 `04536e38079d0158b0e424fd78b38a1b721147a0625d46bba90eebb4536025d9`（2,836,092 B，5002 nodes，split=3000 → 2 段 3000+2002），local max_abs=0.0002195686 / ULP 5 / fail 0，guard 0 errors/waived 720，in_file_count/staging ok；未上机（不触设备）。
- 报告 `models/reports/m1_inceptionv1.json`（mode local/status pass/ok true、imported_from、imported_at）；`efficientnet_lite4` 仍 blocked（主报告 17:26，Transpose x1/grouped Conv），未伪造 PASS。

### 21.5 工具、测试、快照与后续

- 工具测试：`PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py` **27/27 PASS**（含 auto-split 与 in-list 单测）。
- 稳定基线（01:39 确认）：lowering `50796e92…`、guard `4672fd7f…`、e2e `1b723883…`、test_lowering `ee51ff62…`、models.json `4366b21c…`；队列 0133 快照 558 文件在 tinyyolov2/superres/googlenet 全程；所有设备操作经 lead 放行、单次/持锁/timeout 150/失败停队列；本代理未修改生产 lowering/compile/convgen/GC/guard。
- 后续（lead m05767）：① 已有记录的 tiny/superres/squeeze/resnet/densenet/mobilenet/emotion/mnist 证据保留；② 等 kc-ir/kc-asm/kc-conv2 离线定位 googlenet（fmaF32/LRN vs gather K56 vs K7），修复后新 plan 经 lead 放行再真机；③ 刷新 `inceptionv1` 已做；`efficientnet_lite4` 等解锁；④ 不修改生产编译器与设备系统分区、无 git 提交；15 模型路线还需 googlenet PASS + efficientnet_lite4 解锁或候选补充。

## 22. googlenet 根因确认与 18 模型 `asm_param.elf` 静态扫描（2026-12-22 02:10）

### 22.1 根因确认（lead/kc-ir 02:04）

- **结论**：`googlenet` 真机 `StreamSync=10/DeviceSync=10 (3806.405ms)` 的根因是 **LRN 展开的 `fmaF32Kernel` 大 len 标量循环**：首段含 288 个 LRN fmaF32 节点（len 262080×144、200704×72、77952×72，共 **57,802,752** 标量元素；全 plan `asm_param` 313 节点/57,812,791 元素），首段累计执行超过设备 ~3.8s 看门狗 → 超时 `rc=8`。这是**运行时/内核实现问题，不是工具/上下文 bug，也不是 local/数值失败**（同 plan local PASS max_abs=0.00049862 / ULP 6 / fail 0；无 fault、无输出、设备健康、558 文件快照不变）。
- 报告记录：`models/reports/m1_googlenet.json` 顶层新增 `root_cause`（含机制、静态统计、local/device 证据、excluded_causes、next_action），保留 `mode=device/status=fail` 与 `summary.local_pass=true`；history fail_0143 + evidence + local history 原样保留；**不要用原 plan `efade60954c9` 重试真机**。
- 后续：等 kc-ir/kc-asm 向量化 LRN 替代落地 → 重编 googlenet local PASS → lead 放行再排真机（最优先）；其他待设备模型在 P1 修复后排队；固定快照期间只写 notes/models 报告，不改 tools。

### 22.2 18 模型 `asm_param.elf` 静态检查（02:08，只读扫描现有最新主报告 plan）

方法：读取 18 份主报告中 `checks.staging.plan` 指向的 plan（14 份有 plan；efficientnet_lite4 blocked、mobilenetv2_int8、shufflenetv2_int8、tinyyolov3 local fail compile，无 plan），解析 `node ... asm_param.elf <kernel> ...`，取第一个 `arg=u64:` 为 len（`fmaF32Kernel`/`scaleF32U64Kernel`/`clampFmaF32Kernel` 均如此；`scaleF32U64Kernel` 第二个 u64 是 scale bits）。扫描结果 JSON 暂存 `/tmp/xmnpu_asm_param_scan_0208/scan.json`；未改 plan/工具/报告数值。

| 模型（主报告状态） | nodes | asm 节点（kernel / len>4096 / max len / 总标量） | 来源（IR/plan） | 风险判断 |
|---|---:|---|---|---|
| `googlenet`（device/fail） | 5283 | fmaF32 312（**288** / 262080 / fma 57,811,767）+ scaleF32U64 1（0 / 1024）；合计 **313 节点 / 57,812,791** | LRN×2（288 大 len 节点 57,802,752）+ Softmax×1（24 小节点 9,015 + scale 1024）；plan lrn 前缀 buffer 684 | **已实证超时；原 plan 禁重试**，等向量化 LRN |
| `inceptionv1`（local/pass，waiting device） | 5002 | fmaF32 312（**288** / 262080 / **55,765,815**） | LRN×2（288 大 len 节点 55,756,800）+ Softmax×1（24 小节点 9,015）；lrn 前缀 buffer 684；`scaleF32U64` 0 | **与 googlenet 同风险，vectors 前不得排真机**；已在 `m1_inceptionv1.json` 写 `static_asm_param_risk`，待向量化 LRN 后重编 local PASS |
| `ultraface_rfb320`（local/pass，待设备） | 1737 | fmaF32 25（**25** / 70720 / 813,280；len 4420×6、8840×9、70720×10） | Softmax×1（IR Softmax_242，输出 scores_intermediate）+ 相关 reshape/transpose；无 LRN | 中等/待验证：>4096 节点 25 个但总量 0.813M（约 googlenet 1.4%），远低于 57.8M；真机排队后如超时优先怀疑 Softmax fma 路径 |
| `densenet121`（device/pass） | 8042 | scaleF32U64 4（**3** / 100352 / 176,640；len 100352/50176/25088/1024）；Phase1 后 3 个 >4096 改 tile_pointwise ELF | GAP/pool 缩放路径（IR BatchNorm 121、GAP 1） | **已真机 PASS 023545**；01:01 旧 plan `1972129a` 与 04:11 Phase1 plan `0ab231787ced` 均通过；scale 大 len 本身不必然超时，不是 LRN |
| `candy` / `mosaic`（local/pass，待设备） | 23262 各 | fmaF32 975（0 / 128 / 104,000；len 32×130、64×130、128×715） | InstanceNormalization×15 | 低风险：len 全 ≤128、无 >4096；节点数多但每节点短，待真机验证 |
| `mobilenetv2`（device/pass） | 11380 | scaleF32U64 1（0 / 1280 / 1,280） | GAP/Clip 路径（IR GAP1、Clip35） | 已真机 PASS |
| `resnet18_v2`（device/pass） | 3242 | scaleF32U64 1（0 / 512 / 512） | GAP 路径 | 已真机 PASS |
| `shufflenetv2`（local/pass，待设备） | 5740 | scaleF32U64 1（0 / 1024 / 1,024） | ReduceMean | 低风险；待设备 |
| `squeezenet11`（device/pass） | 2176 | scaleF32U64 1（0 / 1008 / 1,008） | pool/scale 路径 | 已真机 PASS |
| `emotion_ferplus` / `mnist` / `super_resolution` / `tinyyolov2`（均 device/pass） | 937 / 49 / 6519 / 12250 | 0 asm 节点 | 无 asm_param 节点 | 已真机 PASS，无此风险 |
| `efficientnet_lite4`（local/blocked） | — | 无 plan（blocked：Transpose/grouped Conv） | 未编译到 plan | 无静态数据；解锁后按同一扫描复查 |
| `mobilenetv2_int8` / `shufflenetv2_int8` / `tinyyolov3`（local/fail） | — | 无 plan（compile fail：量化域/Loop 非 v1） | 未编译到 plan | 不计入 v1；P1 二期 / 非目标 |

- **LRN 出现范围**：14 个有 plan 模型中仅 `googlenet` 与 `inceptionv1` 含 LRN（各 LRN×2、plan 中 684 个 lrn 前缀 buffer）；其余模型无 LRN。`clampFmaF32Kernel` 在所有 14 个 plan 中均 **0 次**；`scaleF32U64Kernel` 仅用于 GAP/ReduceMean/Softmax 等缩放且除 densenet 外 len ≤1280。
- **结论优先级**：① 立即阻止 `googlenet`（原 plan）与 `inceptionv1`（同 LRN 大 len）真机运行，等向量化 LRN；② `ultraface_rfb320` 25 个 >4096 fma 节点（0.813M 总量）是下一风险观察项，但预估远未达 3.8s；③ candy/mosaic InstanceNorm 975 短 fma 低风险；④ 其余 0 或小 len / 已 PASS。
- **局限**：扫描的是各主报告绑定的现有 plan（编译时间/工具快照不同；blocked/fail 模型无 plan）；未重新编译 18 模型（冻结保持、不改 tools）；len 触发是 LRN 展开实现层的总量问题，最终以向量化 LRN 后的新 plan 与真机为准。

## 23. 最终真机验收全表与收尾（2026-12-22 03:30，队列 0301）

### 23.1 全表（18 个注册模型；15 device PASS / 3 local fail）

| id | 主报告状态 | plan sha12 | kgraph nodes / split 段 / in-list | device max_abs / ULP / fail | 关键真机证据 |
|---|---|---|---:|---|---|
| `mnist` | device PASS（M1） | `5c650c473905` | 49 / 0 / — | 0.00485265 / 10 / 0 | 01:16 单图；49 nodes，timeout60 |
| `super_resolution` | device PASS（M1） | `baa804278ab7` | 6519 / 3000（3 段）/ — | 0.001935482 / 6455 / 0 | 01:42 新 split；elapsed 9.37s；旧 16:04 单图 PASS 保留 |
| `mobilenetv2` | device PASS（M1） | `04a6102f86d8` | 11380 / 3000（4 段）/ — | 0.040369987 / 15115 / 0 | 00:55；auto-split 修复 rc139；声明 atol .05 |
| `squeezenet11` | device PASS（M1） | `8629fa11a099` | 2176 / 0 / — | 0.01914954 / 121 / 0 | 00:38；旧全 NaN 16:56 history 保留 |
| `resnet18_v2` | device PASS（M1） | `1c7db427d821` | 3242 / 0 / — | 0.01482773 / 458 / 0 | 00:38；三次历史 fail 保留 |
| `densenet121` | device PASS | `0ab231787ced` | 8042 / 3000（3 段）/ in-list 671 | 0.02354527 / 10554 / 0 | 04:11 Phase1 复验（tile_pointwise ELF；elapsed 31.94s；旧 01:01 `1972129a` history 保留） |
| `emotion_ferplus` | device PASS | `feb347374a09` | 937 / 0 / — | 0.00165303 / 46 / 0 | 01:16；单图，elapsed 6.01s |
| `tinyyolov2` | device PASS | `ba3db60e8170` | 12250 / 3000（5 段 3000×4+250）/ 3573 行 | 0.015150070 / 12367 / 0 | 01:40；elapsed 109.23s；K>64 修复后；旧 fail 0102/0110 保留 |
| `googlenet` | device PASS | `0fd768a73ce0` | 5283 / 3000（2 段）/ — | 0.00049862 / 6 / 0 | 03:09；LRN `elem_affine_f32` 修复后；elapsed 16.05s；旧 01:43 StreamSync10 fail 保留 |
| `inceptionv1` | device PASS | `9238118531d4` | 5002 / 3000（2 段）/ — | 0.00021957 / 5 / 0 | 03:16；同 LRN 修复后；elapsed 17.54s |
| `ultraface_rfb320` | device PASS | `cfb7fb4fdb1c` | 1882 / 0 / — | 0.000889659（scores .000682 / boxes .000890）/ 507 / 0 | 03:19；双输出；elapsed 7.58s |
| `candy` | device PASS | `b17438ef52bb` | 23262 / 3000（8 段）/ 652 | 0.565681 / 20744 / 0 | 03:21；声明 atol=.6/rtol=.02；elapsed 43.07s；inst 4558.645ms |
| `mosaic` | device PASS | `d47526afd83c` | 23262 / 3000（8 段）/ 652 | **1.043999** / 21517 / **0** | 03:22；声明 atol=.6/rtol=.02；同 candy 容差裁决（非缺陷；|ref| 大处相对误差内）；elapsed 42.78s |
| `shufflenetv2` | device PASS | `dca6d03becca` | 5997 / 3000（2 段）/ — | 0.035398960 / 921 / 0 | 03:24；elapsed 10.05s |
| `efficientnet_lite4` | device PASS | `38d3cee17c5f` | 38606 / 3000（13 段）/ 1682 | 0.000443317 / 20 / 0 | 03:26；30,676,268B；in-list 1682；elapsed 93.89s；inst 9078.531ms |
| `tinyyolov3` | local FAIL | — | — | — | v1 非目标（Loop/NonMaxSuppression），非 f16 目标 |
| `mobilenetv2_int8` | local FAIL | — | — | — | P1 二期量化，非当前 f16 目标 |
| `shufflenetv2_int8` | local FAIL | — | — | — | P1 二期量化，非当前 f16 目标 |

- 验收口径：15 个 v1 f16 目标全部真机 PASS（M1 gate 5/5 含在 15 内）；3 个非目标/P1 二期不计入；所有 device PASS 均在 lead 放行的冻结队列 0301 中单次执行，无设备重启（boot_id `26dedf3e…` 连续保持）、无 fault、Sync=0、前后健康/快照检查通过。
- **mosaic 容差说明**：`mosaic` device `max_abs=1.0439987` 超过 `atol=0.6` 的绝对阈值但 `atol_rtol` 规则（`|a-b|<=atol+rtol*|ref|`, atol=.6/rtol=.02）全部通过（fail_count=0）；这是 2026-12-22 lead/kc-ir 对 candy/mosaic 深 f16 累积的容差裁决（`notes/xmnpu-candy-mosaic-f16-tolerance.md`），不是编译缺陷；candy device `0.565681`，local 指标仍保留在报告。
- **queue/工具/历史**：队列工作根 `/tmp/xmnpu_m1_queue_0301`；wrapper `/tmp/xmnpu_m1_queue_0301/run_queue_guarded.py`（fresh local+preflight、严格快照、`.devlock`、timeout、health、history）；历史 fail/pass 报告全部保留在 `models/reports/m1_*_history_*.json`；当前主报告均为最终 PASS/local fail。`models/models.json` 已加 `e2e`/`e2e_summary`（权威状态）并保留 P0 字段/容差；`tools/test_xmnpu_e2e_model.py` 27/27 PASS；沙箱 tilegen/notes 在队列期间 record-only，不阻断。
- **后续 gate（已执行，见 §23.3）**：kc-asm task-74 Phase1 已落盘，kc-guard 04:02 登记 `tile_pointwise_f32.elf`（sha `192de77f…`），04:11 按 lead 指令完成 densenet121 新 plan `0ab231787ced` 的单次真机复验并 PASS；设备当前空闲，P2 探针（kc-elem task-75）等 lead 统一排窗口。无 git 提交。

### 23.2 Phase1 试跑报告归档与主报告恢复（2026-12-22 03:52）

- 03:42 kc-conv2 为验证 kc-asm task-74 Phase1 跑了 `xmnpu_e2e_model.py --models densenet121 --local-only`，默认写入并覆盖了 `models/reports/m1_densenet121.json`（新 plan `0ab231787ced5737`，local PASS max_abs 0.021592/max_ulp 11634/mismatch0，但 guard 报 4 个 `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED`：`tile_pointwise_f32.elf` SHA 尚未登记）。该 trial 报告已作为历史归档为 `models/reports/m1_densenet121_history_local_phase1_guard_unregistered_0342_0ab231787ced.json`；主报告已从 `m1_densenet121_history_device_pass_0101_1972129af7f5.json` 恢复为 **device PASS**（旧 plan `1972129a…`；主报告 sha16 `4032967d6bb45f0d`；不重跑旧 plan）。后续等 lead 通知 kc-guard 登记 + Phase1 完成后重编 densenet121 新 plan/local+preflight 再单次真机复验；当前不触设备。`models/models.json.e2e_summary.phase1_status` 已记录。
- 该 trial 报告已作为历史归档为 `models/reports/m1_densenet121_history_local_phase1_guard_unregistered_0342_0ab231787ced.json`；待 kc-guard 04:02 登记 `tile_pointwise_f32.elf`（sha `192de77f…`）后，已于 **04:11 完成新 plan `0ab231787ced` 真机复验 PASS**（见 §23.3，旧 plan `1972129a` history 保留）。

### 23.3 densenet121 Phase1 单次真机复验 PASS（2026-12-22 04:11）

- **批准与前置**：lead 04:07 放行（task-74 Phase1 由 kc-guard 04:02 登记 `tile_pointwise_f32.elf` sha `192de77ff9f25…`；kc-conv2 04:05 离线 local PASS）；kc-model 在 `/tmp/xmnpu_m1_queue_0408` 建新队列 wrapper，`PYTHONHASHSEED=0` 冻结 **573 文件**快照（`tools/xmnpu_guard.py` sha `5d6b9715…`、`xmnpu_graph_compiler.py` `a9d7c6e0…`、`xmnpu_lowering.py` `50796e92…`、`xmnpu_ops.py` `6d8de8c9…`、`xmnpu_kernels_vecpoint.py` `b7f0fe23…`、`xmnpu_e2e_model.py` `1b723883…`）；before/at-device/after 严格快照均不变，03:42 后无其它写工具（`tile_pointwise_f32.elf` sha `192de77f…`）。
- **fresh local+preflight**：`PYTHONHASHSEED=0` 重编 plan sha `0ab231787ced57375f9404ec5599e8f1c8709469e9b8b4c6611d32e5b0feb7c6`、4,353,095B、8042 nodes、split=3000（3 段）、in-list 671 项（45,103B，sha `227cfcf9…`）；local PASS `max_abs=0.02159214 / max_ulp=11634 / max_ulp_nonzero=561 / fail=0`；guard ok errors=0 waived=674 warnings=1（`PLAN_LARGE_INSTANTIATE` 按段拆分）、ELFs=11、staging ok、manifest/in-list/节点数校验通过；无 `1972129a` 复用。
- **单次真机**：`.devlock`、远端 timeout 120s、总 round 180s；device `rc=0/timeout=False/fault=False`，3 段 split 3000/3000/2042 sync 全 0：`64.278/54.867/32.459ms`（sum 151.604ms；instantiate `419.719/467.788/298.976ms` sum 1186.483ms；elapsed 31.94s）；device PASS `max_abs=0.023545265 / max_ulp=10554 / max_ulp_nonzero=1372 / fail_count=0`（close_frac 1.0）；设备输出与 01:01 旧 plan PASS 完全一致（output sha256 `0edc800c…`；Phase1 仅改执行路径，数值行为不变）；前后健康 `ok=True`、boot_id `26dedf3e…`、uptime 连续、无重启；主报告 `models/reports/m1_densenet121.json`（sha16 `ff882f24e3375342`）；历史归档 `models/reports/m1_densenet121_history_device_pass_0411_0ab231787ced.json` 与 fresh local history `..._local_pass_0410_0ab231787ced.json`，旧 `history_device_pass_0101_1972129af7f5.json` 保留；sidecar `/tmp/xmnpu_m1_queue_0408/densenet121/device_summary_20261222_041038.json`。
- **收尾**：`models/models.json` 的 `densenet121.e2e` 更新为 `0ab231787ced`（in_list=true/entries 671；local/device metrics 保留），`e2e_summary.phase1_status.status=complete_device_pass` 记录全部证据；15 device PASS / 3 local fail 计数不变；测试 `tools/test_xmnpu_e2e_model.py` 27/27。设备自此空闲，P2 探针等 lead 统一排窗口；未改生产 tools、无 git 提交。

## 24. task-80：int8 golden 迁移（2026-12-22 07:10）

- kc-asm 发现 ORT 1.32 CPU `QLinearConv` 在 int16 饱和边界与 int32 规范值有 1 差（最小例 REF 136/ORT 135、
  负值 120/121）；两 int8 模型当前**尚未编译（无 plan）、未真机**，故只迁移 golden 参考、不扩大 v1 支持声明。
- 两模型 canonical golden 改为 `models/golden/<id>.ref.npz`（`ReferenceEvaluator` + 自定义
  `com.microsoft::QLinearAdd`/`QLGAP`，int32 精确累加/舍入；opset 副本 13→19 仅用于评估）；旧 ORT golden
  保留 `models/golden/<id>.ort.npz`（`.npz` alias 指向规范参考）。legacy ORT diff：mobile 915/1000
  (max_abs=2.242024、mean_abs=.601503)、shuffle 774/1000 (max_abs=1.206800、mean_abs=.250497)，
  证明 ORT 偏差经网络可放大，旧 golden 不再作量化真值。
- e2e 主报告 `m1_mobilenetv2_int8.json`/`m1_shufflenetv2_int8.json` 已更新 `golden`/`checks.golden`/
  `golden_source` 并写入 `quant_golden_migration`（status/blockers 保留历史 fail 快照；最新 local-only
  复跑 blocked：`E_LOWERING_UNSUPPORTED QuantizeLinear×1`）；`models.json` 写入 golden_source 与
  `v1_compiled=false/device_tested=false`（`e2e_summary` 15/18 计数未改）；旧报告备份
  `models/reports/m1_<id>_history_local_fail_ort_golden_0708.json`。
- 测试：`tools/test_xmnpu_model_lib.py` 8/8 PASS（含新增 `test_quant_reference_golden`）；e2e targeted
  pass；helper `tools/xmnpu_onnx_int8.py` 尚未落盘，待 kc-asm 提供后做独立交叉核对；未触设备、无 git 提交。

## 25. P4 base-15 真机队列 15/15 PASS 与 int8 P1-d 最终口径（2026-12-22 10:36）

- **P4 队列**：lead 10:05 GO、冻结快照 `/tmp/xmnpu_p4_freeze_1012/snapshot.json`（475 files，sha `e27e5145cd6ecac0`，10:07:36；9 个核心模块排除非 base-15/易并发项），10:08:52–10:18:29 以 `tools/xmnpu_p4_queue.py --device` 串行执行 base 15 模型，**15/15 PASS、exit 0**。每模型 fresh local-only preflight + guard/staging/plan sha 断言、`.devlock`+timeout150+单次、前后 health/snapshot；32 次快照检查未变、boot_id `26dedf3e…` 连续、全部 rc0/无 timeout/fault、Launch/Stream/DeviceSync=0；**主报告 `models/reports/m1_*` 未被覆盖**。
- **两次启动失败（均零 NPU 执行，现场保留）**：09:56 首启 argparse 失败（bench argv 传入已废弃 `--device`；修复 `xmnpu_bench.build_device_plan` 与 `p4_queue._derive_preflight_argv`、测试 6/6+13/13）；10:00 第二次因宽 glob 快照含非依赖 `tools/xmnpu_p2_probes.py`（kc-elem 10:01 改）在设备前 exit 2；改 selective 依赖闭包快照后成功。证据：`/tmp/xmnpu_p4_queue_0956`、`/tmp/xmnpu_p4_queue_1000`、`models/reports/p4_device_20261222_095622.json`。
- **最终 plan/口径**：`densenet121` tileir `74a6edaf405d79e0…`（4,357,751B，8042 nodes/split3000，tile ELF `tile_861b64d7bd92.elf` sha `ceb5e531…`，device max_abs .023545/ULP1372/fail0，26.27s）；`googlenet` tileir `b89729e8766096dc…`（3,071,933B，5283/3000，tile ELF `tile_c28ec5ad19bc.elf` sha `7bbb9027…`，device max_abs .0004986/ULP6/fail0，11.81s）；其他 13 模型 off 仍为 §23 计划。P4 队列 bench（`p4_device_bench_20261222_100852.json`）：15/15 PASS，plan_bytes total 88,092,436、nodes 147,889、compile_ms 17,549.08、device_core_ms 28,720.175、run_step_elapsed_s 106.187、all_steps_elapsed_s 367.387；耗时最长 tinyyolov2 110.89s / efficientnet_lite4 83.05s / mosaic 35.27s / candy 34.63s / densenet121 26.27s。
- **int8 最终口径（lead 裁决）**：`mobilenetv2_int8`、`shufflenetv2_int8` 状态 = **`P1-d semantic local PASS; compile/device pending (E_INT8_COMPILE_NOTIMPL)`**；归 P1-d 二阶段，**不是 M1 真机 PASS、不是 e2e local PASS**。证据：`tools/mlvenv/bin/python tools/test_xmnpu_onnx_int8.py` 2/2 PASS（mobile 69 nodes / lower 13.5ms / interp 434.4ms；shuffle 189 nodes / 9.0ms / 185.8ms；ReferenceEvaluator/int32 ref golden、bitwise 0/1000、max_abs=0）；e2e `--local-only`/`--dry-run` 均 `E_COMPILE_ERROR: XmnpuError: [E_INT8_COMPILE_NOTIMPL] op=quant_u8_f32`（无假 plan）；`compile_node` 有意 refuse。`m1_*_int8.json` 已更新（保留历史 `quant_golden_migration`，新增 `p1d_semantic_local`/`status_text`/summary 字段，status 仍 fail/compile、不改称 PASS）；`models.json` 同步字段与 e2e_summary：device_pass 15 / p1d_semantic_local_pass_compile_pending 2 / local_fail 1 (tinyyolov3) / blocked 0。
- **证据文件**：`models/reports/p4_device_20261222_100852.json`、`models/reports/p4_device_bench_20261222_100852.json`、`models/reports/m1_*`（15 PASS 主报告 + 2 int8 fail-compile 报告 + tinyyolov3）、`/tmp/xmnpu_p4_queue_1012`、`/tmp/xmnpu_int8_reports_1027`、`/tmp/int8_test_1026.log`；notes `xmnpu-p4-device-queue.md` §7、`xmnpu-p4-bench.md` §7、`xmnpu-m1-smoke.md` §16、`xmnpu-model-catalog.md` 末尾、`xmnpu-p4-model-catalog.md` §5、`xmnpu-model-library.md` §8。
- **测试/合规**：`tools/test_xmnpu_bench.py` 6/6、`tools/test_xmnpu_p4_queue.py` 13/13、`tools/test_xmnpu_robustness.py` 23/23、`tools/test_xmnpu_model_lib.py` 8/8、`tools/test_xmnpu_onnx_int8.py` 2/2；本代理未改生产 lowering/convgen/guard/compile/GC；未触设备除 lead 批准 P4 队列；无 git 提交。
- **P4 gate 缺项（交给 lead 统筹）**：SDK/README/最终交付文档、P3 优化对照（task-88 准备中，base 真机基线已具）、后续 P2 设备窗口尚未执行。
