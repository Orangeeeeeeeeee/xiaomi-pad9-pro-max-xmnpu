# 玄戒 O3 NPU 性能/调频 API、设备链路与 xnnl 图节点数审计（静态逆向）

日期：2026-12-16（设备 adb 192.168.233.158:5555，root ksu）。
素材：`rom/vendor_root/lib64/libxnumd.so`（sha256 135a5fe6…，与设备 /vendor/lib64/libxnumd.so 同）、`rom/vendor_root/lib64/libxnnl.so`（c3f96635…，与设备同）、设备上 `/vendor/lib/modules/{npu_freq_qos,npu_freq_drv}.ko`（已拉到 /tmp/npufreq/）、`libNPURuntime.so`、`libVDSPRuntime.so`、`perfflinger` 进程、sysfs/selinux 现状。反汇编用 `tools/aarch64.py`（capstone 5.0.7）。本文件仅静态逆向 + 现场只读检查，未改 runtime/compiler 代码。

## 1. 设备调频链路（实测 + 驱动逆向）

### 1.1 现状
- governor=`npu_freq_qos`，可用频率 440/620/850/1094/1280/1530 MHz；`min_freq=440MHz`、`max_freq`（当前 max 1530）、曲线 `/sys/class/devfreq/*/`（devfreq 节点名 `xr_npu_freq_t` 与 `xr_npu_freq_t` 下 `available_frequencies/npufreq_usage/trans_stat`）。
- 采样时 `cur_freq=1530MHz`（高负载/boost 时）。`npufreq_usage` 显示大量 440MHz 驻留与 1530MHz 短驻留（基线空闲落 440）。
- 两个设备节点（**仅在 `npu_freq_qos` governor 处于 START 状态时存在**）：
  - `/dev/npu_freq_qos_min`、`/dev/npu_freq_qos_max`：char 10:293 / 10:294，权限 `crw-rw-rw- system:system u:object_r:npu_device:s0`。
  - 实测读值：min=0，max=2147483647（即当前无显式 QoS 请求时的初始值）。
  - 其他 NPU 相关节点：`/dev/hpc-cdev`（cr--r--r--）、`/dev/hpc-heap`、`/dev/hpc-rpmsg`、`/dev/hpc-mdr`、`/dev/xrp-mdr`、`/dev/xvp_queue`。

### 1.2 `npu_freq_qos.ko`（devfreq governor + QoS 字符设备，25696B，未 strip）
- `init_module`：注册 devfreq governor `npu_freq_qos`（`devfreq_npu_qos` 结构）。`devfreq_npu_qos_func`（governor get_target_freq）从全局 `g_npu_freq_cons` 读 `min_freq@+0x10` 与 `max_freq@+0x80`，返回 `min(min_freq, max_freq)`（governor 层目标频率）。
- notifier/handler（`devfreq_npu_qos_handler`）：devfreq 事件 = START(1) 时：
  - `misc_register` 注册上述 min/max 两个 misc 设备（名字对应 `/dev/npu_freq_qos_min`、`_max`）；
  - `freq_qos_add_notifier(&g_npu_freq_cons, ..., devfreq_npu_qos_notifier_call)`；回调里取 devfreq 指针（req 对象 +0x18）→ `mutex_lock(devfreq+0x10)` → `update_devfreq(devfreq)` → unlock。即 QoS 请求变化会立刻驱动 devfreq 重算目标频率。
  - 事件 = STOP(2) 时反注册 misc 设备与 notifier。
- 文件操作（`/dev/npu_freq_qos_min` 对应 type=1 FREQ_QOS_MIN；`_max` 对应 type=2 FREQ_QOS_MAX）：
  - `open`：`kmalloc(64, GFP_KERNEL)` 请求对象，`freq_qos_add_request(&g_npu_freq_cons, req, type, 初始值)`（min=0，max=INT_MAX），请求对象挂到 `file->private_data+0x18`。
  - `write`：`count==4` 时 `copy_from_user` 4 字节二进制小端 u32（单位 Hz）；否则 `kstrtoint_from_user(buf, count, base=0x10, &val)`（**注意 base=16：ASCII 为十六进制**，如 `"5b31f280"`=1530000000）。随后 `freq_qos_update_request(req, val)`（更新 min/max 约束并触发 notifier → update_devfreq），成功返回 count。**没有上下限范围校验**（仅 kmalloc/指针检查）。
  - `read`：返回 4 字节二进制小端 u32，即请求对象当前值（min=0/max=INT_MAX 为“无约束”）。
  - `release`：`freq_qos_remove_request(req)` + `kfree`。
- 结论：**写 min 节点（或同时写 min/max）为 1530000000 即可把 governor 目标拉到 1530MHz；max 节点只作上限**。写 4 字节 LL 可避免十六进制 ASCII。副作用：节点随着切 governor 消失，写入前需检查 open 失败（`-ENOENT`）。
- 权限：节点 mode 0666，但 SELinux 标签 `npu_device`：`vendor_sepolicy` 中允许 `hal_*`、`system_app_202604`、`platform_app_202604`、`priv_app_36_202604`、`system_server_202604`、`vendor_xring_vpp_service`、`theme`、`minetd` 等；**没有 `untrusted_app` allow**。sysfs `xr_npu_freq_t`（`min_freq/max_freq/cur_freq/governor`）只有 `system_app_202604` 读、`hal_perfflinger_default` 读写等，第三方 app 不可写。adb root (ksu) 可直接操作。

### 1.3 `npu_freq_drv.ko`（devfreq 设备 + vote_mng，20512B）
- probe：`of_property_read_string` 读 governor 名（默认 `npu_freq_qos`）、`dev_pm_opp_of_add_table`、`vote_mng_get(...)`（外部模块 `xr_vote_mng` 导出 `vote_mng_get/vote_mng_vote_min/vote_mng_vote_max`）、`devm_devfreq_add_device(dev, &g_npu_devfreq_profile, gov_name, NULL)`、`sysfs_create_group(devfreq+0x38, &npufreq_usage_attr_group)`。
- `npu_set_target_freq`（devfreq profile 的 target 回调）：`devfreq_get_freq_range(dev,&min,&max)` → `vote_mng_vote_max(vote_mng, 2, max/1e6)`、`vote_mng_vote_min(vote_mng, 0, target/1e6)`（除以 1e6 的魔数 0x431bde82d7b634db >> 18）。即最终向 vote manager（→ATF/时钟驱动）投票的单位是 MHz。失败日志：`vote npu freq max fail: %d` / `vote npu freq fail: %d`。
- 所以链路：`devfreq` 目标（governor 由 QoS min/max 与其它 devfreq 客户端/thermal 共同决定）→ `npu_set_target_freq` → `xr_vote_mng` 聚合（perfflinger 等也投）→ ATF 设频。

### 1.4 用户态调频者
- `libNPURuntime.so`（186552B，camera provider-service 等加载）：`open("/dev/npu_freq_qos_min", O_RDWR)`（0x111b8）；vote helper 日志 `Vote npu freq to %d Mhz`，把 `MHz*0xf4240` 作为 4B LE u32 `write(fd,&val,4)`（0x112a4…）。`libVDSPRuntime.so` 类似。谁在进程里：`vendor.xring.camera.provider-service`（PID 1711, uid 1047, `hal_camera_default`，映射 `libNPURuntime.so`/`libxnumd.so`/`libxnnl.so`）。
- `vendor.xring.hardware.perfflinger.service`（root，常驻，持有 `l3/npu/min_freq`、`gpufreq_*`、`xr_npu_freq_t` 等 sysfs fd + `/dev/xr_perf_actuator`，是常规升频 daemon；**不打开** `/dev/npu_freq_qos_*`）。普通 app 不持有该节点。
- `/system/bin/...` 其他 NPU 使用者（如 `com.antutu.benchmark.full`、相机等）未发现直接写 QoS 节点。

### 1.5 普通 app 可行性
- 第三方 app（untrusted_app）：
  - 无法访问 `/dev/npu_freq_qos_*`（SELinux `npu_device` 无 allow）；
  - 无法 dlopen `/vendor/lib64/libxnumd.so`/`libxnnl.so`（vendor_file 不在 public.libraries，且 app namespace 禁止）；
  - 因此 mida/xnnl API 对普通 app **不可用**；即便通过平台签名/特权进程，`libxnumd` 也不直接写 QoS 节点（见 §2，无 npu_freq/freq_qos 字符串、无 /dev/npu_freq_qos 路径）。
- root（ksu）或特权 runtime（本项目 adb shell 探针路径）：可直接 `open("/dev/npu_freq_qos_min", O_RDWR)` + 写 4B Hz；或写 sysfs `min_freq/max_freq/governor`（注意 sysfs 写的是字符串 MHz 或按 devfreq 约定；之前实测 `echo performance > governor` 会走 devfreq performance governor 直接取 max_freq=1530；`npu_freq_qos` governor 下需通过 QoS 或 min/max 节点）。
- **重要**：`/dev/npu_freq_qos_*` 存在性依赖 governor；切到 performance 后节点消失（libNPURuntime 的 open 会失败），恢复 `npu_freq_qos` 后重现。想保留用户态 boost 能力应保持 governor=npu_freq_qos 并写 min 节点/或 sysfs `min_freq` 提升。

## 2. libxnumd 性能/执行相关 API：地址、精确签名、行为

以下签名取自 libxnumd.so 内 assert 字符串（编译器保留的 C 原型断言）与 PLT 反汇编交叉确认；地址为 `rom/vendor_root/lib64/libxnumd.so` 导出地址（设备同 sha）。

| API | 地址 | 精确签名（assert 原文） | 语义/备注 |
|---|---|---|---|
| `midaDeviceGetTimeStampMs` | 0x58f80 | `midaStatus midaDeviceGetTimeStampMs(double *out, midaDevice_t dev)`（反汇编确认） | 包装先判 `out!=NULL`；调 `DeviceImpl::GetTimeStampMs(double*)`（0x5bb44）：懒初始化后走 platform 驱动 `ioctl(fd,0x80086b01,&u64 ns)`（`SysInfoDriver::GetTimeStampMs` 0x5f100），返回 ns/1e6 为 double ms；失败 log `Timestamp get count failed: %s` 返回 3。**无调频副作用**，可做 app 计时。 |
| `midaDeviceSetDefaultPerformance` | 0x58f9c | `midaStatus midaDeviceSetDefaultPerformance(PerformanceMode, midaDevice_t)` | `DeviceImpl::SetDefaultPerformance` 0x5b9a8：`mode>=6` 直接 log `performance level is out of range` 返回 1；锁 `dev+8` mutex；`dev+0x174=mode`；通过 platform 驱动 vtable+0x18 发 cmd 0x10、payload 0x18B（含 dev+0x168 与 mode 两个 u32），随后 vtable+0x20 收 cmd 0x10、payload 0x14B；失败 log `set npu performance mode failed`。**这是发给 NPU 固件/平台的 performance mode（0..5），非直接时钟投票**；是否间接影响 DVFS 未在设备上验证（见 §5 探针）。 |
| `midaDeviceSetLimit` | 0x59300 | `midaStatus midaDeviceSetLimit(midaDeviceLimit, uint32_t, midaDevice_t)` | `DeviceImpl::SetLimit` 0x5bb98：仅 `limit==0` 生效，把 value 向上取整 16B 对齐存入 `dev+0x1b4`；其他 limit 值直接返回 0（no-op）。**与频率无关**（字段用途未命名，枚举仅 0）。 |
| `midaDeviceGetLimit` | 0x591d4 | `midaStatus midaDeviceGetLimit(uint32_t *, midaDeviceLimit, midaDevice_t)` | 仅 `limit==0` 返回 `dev+0x1b4`；其他返回 0 且不写 out。 |
| `midaStreamLaunchSubgraph` | 0x98500 | `midaStatus midaStreamLaunchSubgraph(midaSubgraphExec_t, midaLaunchConfig *, midaStream_t)` | 校验 exec/stream 非空 → `StreamImpl::LaunchSubgraph`：**要求 synced stream**（`stream+0x24==0`），否则 log `async stream don't support sync launch` 返回 6；同步 SendTask+WaitTask，返回时已完成。 |
| `midaStreamLaunchSubgraphAsync` | 0x98634 | `midaStatus midaStreamLaunchSubgraphAsync(midaSubgraphExec_t, midaLaunchConfig *, midaStream_t)` | `StreamImpl::LaunchSubgraphAsync`：**要求 async stream**（`stream+0x24!=0`），否则 `sync stream don't support async launch` 返回 6；入队 async 线程后返回，需 `midaStreamSynchronize`/`midaStreamWaitEvent` 等待。另有 `...AsyncWithCallback` 导出（0x5c? 见 nm；assert 带 `midaStreamCallback_t, void *`）。 |
| `midaStreamLaunchSubgraphs` | 0x988b8 | `midaStatus midaStreamLaunchSubgraphs(midaSubgraphExec_t *, uint32_t, midaLaunchConfig *, midaStream_t)` | 包装检查 count!=0、stream!=NULL、指向 exec 数组；`StreamImpl::LaunchSubgraphs` 将 N 个 subgraph 组成一个 group 一次 launch（仍要求 sync stream）。**运行期 fg3 已是单 subgraph/帧，仅 1 次 launch，此项不直接减少 launch 数**。 |
| `midaStreamLaunchSubgraphsAsync` | 0x989f4 | `midaStatus midaStreamLaunchSubgraphsAsync(midaSubgraphExec_t *, uint32_t, midaLaunchConfig *, midaStream_t)` | `StreamImpl::LaunchSubgraphsAsync`：async stream only；一次异步提交 N 个 exec 数组。另有 `midaStreamLaunchSubgraphsAsyncWithCallback`（0x98b30，带 callback/void*）。 |
| `midaStreamLaunchGraph` | 0x98c88 | `midaStatus midaStreamLaunchGraph(midaGraphExec_t, midaLaunchConfig *, midaStream_t)` | sync stream only；`StreamImpl::LaunchGraph` 遍历 graphExec 的 subgraph group 列表（`graphExec+0x90/+0x98`，group 在 entry+0x18）逐个 `LaunchSubgraphGroup(..., groupId=4, cfg)`；要求 graphExec+0xa8 bit0（纯 subgraph 图），否则 `sync stream only support subgraph graph` rc=6。Graph 支持多 subgraph+host/event 节点 DAG。 |
| `midaStreamLaunchGraphAsync` | 0x98dbc | `midaStatus midaStreamLaunchGraphAsync(midaGraphExec_t, midaLaunchConfig *, midaStream_t)` | async stream only；另有 WithCallback 版本（assert 0x29e2b）。 |
| `midaStreamLaunchStaticGraph` / Async | (nm) | `midaStatus midaStreamLaunchStaticGraph(midaStaticGraphExec_t, midaLaunchConfig *, midaStream_t)` / `...Async` | static graph 执行路径。 |
| `midaStreamSynchronize` | 0x9b79c | `midaStatus midaStreamSynchronize(midaStream_t)` | 仅 async stream；内部 `AsyncThread::queue_push` 提交同步任务 + `Wait`（0xed970），耗时统计 `XNUMD_stream_synchronize`；sync stream 调它会 `sync stream don't support Synchronize` rc。fg3 runtime 就是 1 次 LaunchSubgraphAsync + 1 次 Synchronize/帧。 |
| `midaSubgraphSetDMASplitMode` | 0x5f1f8 | `midaError_t midaSubgraphSetDMASplitMode(midaSubgraph_t, uint32_t)` | `SubgraphImpl::SetDMASplitMode` 0x68bb8：mode 0→`sub+0x368=0x20000`(128KB)、1→0x10000(64KB)、2→0x8000(32KB)、其他 log subgraph_impl.cpp:0x712 返回 1。**先前真机已测：无收益，mode=3 rc=1**（见 notes/xnnl-fg3-status.md）。 |
| `midaSubgraphAddBarrierNode` | 0x5f94c | `midaStatus midaSubgraphAddBarrierNode(midaNode_t *, midaSubgraph_t, uint32_t, midaBarrierNodeParams *)`（公开签名 assert `midaSubgraphAddBarrierNode(out**, sub, uint32, params*)`；`midaSubgraphBarrierNodeSetParams(node, params*)`） | 节点类型 8，节点池 `sub+0x298` 元素 0x30；params `u32 mode`，`ParamsCheck` 要求 mode<2；Prepare（IB 0x96bd8）产出 8B word `0xa | ((mode&1)<<25)`。**xnnl 的普通 conv 图会追加 1 个 barrier(mode=0) 节点**（见 §4）。 |
| `midaSubgraphAddTimeStampNode` | 0x5f864 | `midaStatus midaSubgraphAddTimeStampNode(out**, sub, uint32, midaTimeStampNodeParams*)` | 节点类型 6，池 `sub+0x288` 元素 0x38；params 16B 整块拷贝到 node+0x28；`ParamsCheck`（0xec9c0）：`u64@0 < 2`，byte@8 对齐/低 3 位为 0（另检查）等；Prepare 0x96d08 输出 8B IB word（`w9<<24` + bfi 低字节）。 |
| `midaSubgraphAddL2bAllocNode` | 0x5f620 | `midaStatus midaSubgraphAddL2bAllocNode(out**, sub, uint32, midaAllocFreeL2BNodeParams*)` | 节点类型 1，池 `sub+0x260` 元素 0x30；params 前 8B 存入 node+0x28；ParamsCheck（0x6a3f8）要求 `params.u32[0]` 与 `u32[4]` 的低 16 位为 0（64KB 对齐，错误串 `l2b_va 0x%x and size %d needs aligned to 64KByte`）；配对 `AddL2bFreeNode`（0x5f694，类型 2，同参数）。 |
| `midaSubgraphAddL2bReadNode` | 0x5f708 | `midaStatus midaSubgraphAddL2bReadNode(out**, sub, uint32, midaRWL2BNodeParams*)` | 节点类型 3，池 `sub+0x270` 元素 0x48；params 32B（node+0x28/+0x38）；ParamsCheck（0x6aa88）：stride_cnt@+0x14!=0、`u32@+0x1c < 0x800000`、`byte@+0x18`、对齐 mask 等；`AddL2bWriteNode`（0x5f77c，类型 4）类似。用途：显式 L2B scratchpad 搬运（用于替代 TMA 管理或手工多 tile）。 |
| `midaSubgraphAddPerfNode` | 0x5fb7c | `midaStatus midaSubgraphAddPerfNode(out**, sub, uint32, midaPerfNodeParams*)` | 节点类型 0xd，池 `sub+0x290`?（Perf 节点池，元素 0x38）；params 16B（u64 + u32）；`midaSubgraphPerfNodeSetParams`。 |
| `midaStaticGraphExecSerialize` | 0x8b0d0 | `midaStatus midaStaticGraphExecSerialize(midaModule_t *, uint64_t, midaGraphExec_t, void **, uint64_t *, midaStaticGraphExecUpdateInfo *)` | assert 原文；C++ 实现 `StaticGraphExecImpl::Serialize(ModuleImpl**, unsigned long, GraphExecImpl*, void**, unsigned long*, midaStaticGraphExecUpdateInfo*)`（PLT 0xed4d0）。包装检查 x0(模块指针数组)/x2(graphExec)/x3(outBuf)/x4(outLen) 非空（x1=size/flag，x5=info 可空）→ 序列化已实例化的静态图到用户缓冲（格式为私有，含固件/设备上下文相关数据；适合做启动缓存，非调频）。 |
| `midaStaticGraphExecDeserialize` | 0x8b22c | `midaStatus midaStaticGraphExecDeserialize(midaStaticGraphExec_t *, midaStaticGraphExecInfo *, midaDevice_t, void *, uint64_t)` | 包装检查 5 参非空；`new(0x58)` 对象，`[obj]=device`，调 `StaticGraphExecImpl::Deserialize(obj, data, size, info)`；成功 `*out=obj` 并 `DeviceImpl::AddStaticGraphExec(dev, obj)`（PLT 0xebfc0），失败 `*out=NULL` 并 log。 |

补充：
- 全部 mida 函数导出（`nm -D` 选摘）还含：`midaGraphAddKernelNode/AddHostNode/AddChildGraphNode/AddEventRecordNode/AddEventWaitNode/AddDependencies/Instantiate/GetRootNodes/GetEdges/Clone`，`midaGraphExecUpdate/GetSubgraphExec`，`midaSubgraphAddCacheFlushNode`、`AddQueueWaitNode`、`AddFenceWrite/WaitNode`、`AddRouterNode`、`AddNopNode`、`AddLayerDumpNode`、`SbiConfig/SbiWaitEvent/SbiWriteEvent`、`IspEmu`、`SubgraphTimestampNodeSetParams`/`BarrierNodeSetParams`/`PerfNodeSetParams`/`L2B*NodeSetParams` 等（很多在 o3 的 `mida_api.h` 中未列出）。
- `midaLaunchConfig`（32 位 ARM 上大小 0xb8，见 `o3-experiments/tools/npu/vendor/mida_configs.h` 注释与 `CheckLaunchConfig`）：`+0 cu_num`（必须 1..4）、`+4 performance_level`（必须 0..5）、`+8 ddr_ratio`（float ≥0）、`+0xc fw_timeout`、`+0x10 name`（char*）、`+0x18 stripe_names[5][32]`。`CheckLaunchConfig` 日志 `launch task config: cu_num=%d, performance_level=%d, ddr_ratio=%f, fw_timeout=%d, name=%s`（若 cfg 为空则填默认 ddr_ratio 与 name="none"）。**`performance_level` 与 `cu_num` 是每次 launch 的官方性能旋钮（0..5 与 1..4 CU）**；先前 fg3 使用 cu_num=2/4、performance_level=2。
- `libxnumd` 的 DeviceImpl::Init 打开的设备节点只有 `/dev/hpc-cdev`、`/dev/dma_heap/*`、`/dev/timestamp`、`/dev/xr_dmabuf_helper` 等；**全部字符串无 `npu_freq`/`freq_qos`/`devfreq`**（仅 `ddr_ratio`、`performance_level`）。因此 midaDeviceGet/Init 不会隐式投票 NPU 频率；mida API 无法直接写 QoS 节点。
- 可行性小结：普通 app 无权限且不能链接 vendor 库；root/runtime 进程中 `midaDeviceSetDefaultPerformance`、`midaLaunchConfig.performance_level` 是最接近“性能档位”的公开 API，但是否改变实际时钟仍待真机验证；真正拉频的确定性路径是写 `/dev/npu_freq_qos_min`（4B LE Hz）或 sysfs（需权限）。

## 3. 设备上安全探针建议（未执行，留给 runtime 侧）
1. 在现有 fg3 runtime 中读当前 `cur_freq`（adb root 可在外部 `cat`），逐步把 `midaLaunchConfig.performance_level` 从 2 调到 0..5、`cu_num` 调 1..4，记录耗时与 `cur_freq`/`npufreq_usage`。
2. 新建小进程（root/LD_LIBRARY_PATH）调用 `midaDeviceGet` + `midaDeviceSetDefaultPerformance(mode, dev)` 0..5，记录 `cur_freq` 与耗时；失败看 logcat 是否出现 `set npu performance mode failed` / `send cmd 7 failed`。该命令走 platform 驱动（SwInfo/SBI），需先确认 platform 已初始化。
3. 用 `midaSubgraphAddTimeStampNode/PerfNode/BarrierNode` 做最小 raw mida 图对比 xnnl conv 图（验证 barrier 节点开销、时间戳节点粒度）。
4. 写 `/dev/npu_freq_qos_min`：`printf '\x80\xf2\x31\x5b' > /dev/npu_freq_qos_min`（1530000000=0x5b31f280，LE bytes 80 f2 31 5b）— 建议用 `python`/C 写 4B 并读回验证 + 观察 `cur_freq`。风险：与 perfflinger/libNPURuntime 的 QoS 请求叠加（它们各自持有请求对象，写 min 节点是独立请求，release 时移除）。

## 4. xnnlConvCreateGraph 内部 mida 节点数量/顺序（静态）

- `xnnlConvCreateGraph` @0x58ba2c（size 0x61c）12 参；两条路径：
  - **通用卷积（group==1，或 group<2）**：进入 `0x58bcb0` → 初始化 ctx（`sp+0x48`）：`+0` vtable `0x844ee0`、`+8`（xnnlHandle/module 容器）、`+0x10` subgraph、`+0x18` l2bMax、`+0x20` convDesc、`+0x28` inDesc、`+0x30` inData、`+0x38` wDesc、`+0x40` wData、`+0x48` eplDesc、`+0x50` eplData、`+0x58` outDesc、`+0x60` outData、`+0x68..` 内嵌 epilogue 描述符。
  - 调用校验 `sub_587bf4`（conv 参数/形状校验）、`sub_588950`（TMA/参数表生成，内部调 `sub_576df0` 两次 = MIBox*ArgsInit 辅助）、`sub_588fc8`（生成 kernel 节点并提交 + barrier）。
  - `sub_588fc8` 成功路径：`sub_5765d8`（取 function 句柄，name=ctx+0xa0 的 `"convSplitHW"`，module=ctx+8）→ `sub_5755d8`（`midaSubgraphAddKernelNode` 桩，out**=sp+0x40, sub=ctx+0x10, w3=0, params=sp+0x70）→ 成功后 `sub_5762b8`（`midaSubgraphAddBarrierNode` 桩，out**=sp+0x38, sub=ctx+0x10, w3=0, params=&sp+0x34，其中 u32=0）。
  - 每个调用点各有一份重复的错误重试/日志分支（如 0x589de0/0x589e14、0x58a108/0x58a13c），**成功时各 1 次**。
  - 结论：**每个 group==1 的 xnnl conv 生成 2 个 mida 节点：1 个 kernel 节点 + 1 个 Barrier 节点（mode=0），顺序 kernel→barrier**。20 层 conv 即 20 kernel + 20 barrier；barrier 节点是否被固件当作停等屏障、是否增加 0.6–0.9ms/节点开销的候选因素，需真机对比。
  - 深度卷积（group>=2 且 group==inC）：路径 `0x58baf0` → `sub_58caa0`（选 dwconv 变体）→ `sub_58d13c`（选核名，`dwConvOptiK1x1C128/256/Stride2`）→ `sub_58e4b8`（dwconv createGraphOptimal）：取 function（`sub_5765d8`@0x58e560）后**循环 subgridInfos 逐个 `sub_5755d8` AddKernelNode @0x58ef40**；该路径**无 AddBarrierNode 调用**。
- `"convSplitHW"` 名称设置：函数 `0x586580` 把 rodata 0x3b0e8 的 `"convSplitHW"` 赋给 `ctx+0xa0`；该函数没有直接 bl/b 调用者，但地址出现在 `.data.rel.ro` 0x844110/0x844158（策略/虚表函数指针），由 `sub_587bf4` 调用的 `sub_5865d4` 间接使用。
- wrapper 槽位证据（libxnnl 的 `xnnlUmdWrapper` 初始化顺序，dlsym 名与 slot 写入地址）：
  - `0x577f44` 写 `[wrapper+0x20]` ← `"midaSubgraphAddKernelNode"`（0x34917）
  - `0x578d1c` 写 `[wrapper+0x88]` ← `"midaSubgraphAddBarrierNode"`（0x20b38）
  - `0x578c10` 写 `[wrapper+0x80]` ← `"midaSubgraphAddQueueWaitNode"`；`0x578d74…` +0x90 ← `"midaSubgraphAddPerfNode"`；+0x98 起 TimeStampNode 等
  - `0x57a0b4` 写 `[wrapper+0x120]` ← `"midaModuleGetFunction"`（0x194b7）；`+0x128`←MIBoxTmaLsArgsInit、`+0x130`←MIBoxConvArgsInit、`+0x138` MIBoxMatmulArgsInit、`+0x140` TmaLsArgsUpdate
  - `0x57bbc8` +0x1f8 ← `midaStreamLaunchSubgraph`、+0x200 ← `midaStreamLaunchSubgraphAsync`、+0x208 ← `midaStreamSynchronize`
  - 桩函数 `0x5755d8` 是 slot +0x20 的 4 参转发（x1,x2,w3,x4）；`0x5762b8` 是 slot +0x88；`0x5765d8` 取 function；`0x576df0` 为 MIBox 参数 init（8 参，slot+0x130/138）。
- **xnnl 不 launch 也不 sync**：libxnnl 导出表只有 graph 构建 API（188 个 xnnl*）；wrapper 虽然解析了 LaunchSubgraph/Async/Synchronize 槽，但整个 `.text` 中除初始化块外**没有对这些槽（+0x1f8/+0x200/+0x208）的任何读取/调用**（已用 capstone 全量扫描）。执行完全由调用方/运行时完成：`tools/npu/src/xnnl_fg3_rt.cpp` 每帧 1 次 `midaStreamLaunchSubgraphAsync` + 1 次 `midaStreamSynchronize`。因此 0.6–0.9ms/节点的固定开销不是每节点 host sync；更可能来自 subgraph 内逐节点调度的固件/任务包开销、以及 conv 每次额外挂的 barrier 节点（20 个）。具体需要真机对照（raw 单 kernel 节点 vs +barrier 节点 vs xnnl conv）。

## 5. 待验证/未解
- `midaDeviceSetDefaultPerformance` 与 `midaLaunchConfig.performance_level` 是否影响真实 NPU 时钟/带宽/吞吐（静态看只走 platform cmd 0x10 与 launch 参数，未直接写 devfreq/QoS）——需真机记录 `cur_freq`。
- `midaDeviceLimit` 枚举 0 的正式名称/含义（`dev+0x1b4`，16B 对齐，可能为 log/stack/调度限制；非频率）。
- 普通 app 侧没有任何已发现的合规调频入口（SELinux + vendor 库限制）；若目标机型允许 `platform_app`/`system_app` 签名则 `/dev/npu_freq_qos_min/max` 可用。
- 各 xnnl 图 API 是否都带 barrier（如 pad/quantize/gridsample 等看到多个 AddBarrier/AddKernel 调用点，但需逐个控制流确认）；本文仅对 conv 作了完整控制流确认。
