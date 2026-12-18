# 玄戒 O3 NPU × GPU 零拷贝（dmabuf import）可行性与 pre/post GPU 分量实测

日期：2026-12-16 晚（23:20–23:47 真机实测）
设备：小米平板 9 Pro Max（yingtian，XRing O3 / 玄戒 O3），Mali-G2-Ultra-NX MC16（api=1.4.345，driver=0xe000000）
设备连接：`adb -s 192.168.233.158:5555`（root/KernelSU），所有测量走 `.devlock` 设备锁：
`adb shell '({ flock -x 0; cd /data/local/tmp/fsr4_npu; ...; } 0< /data/local/tmp/fsr4_npu/.devlock)'`
NPU 频点：440 MHz（`npu_freq_qos`，min 440 / max 1530）；GPU：`gpufreq_top`（userspace，默认 238.74 MHz，可写 `userspace/set_freq` 到 1593.6 MHz）、`gpufreq_core` 仅 `dynamic`（本次实测期间在 119.37/238.74/576 MHz 间变动，不能直接锁）。
测量结束已把 `gpufreq_top/userspace/set_freq` 恢复为 238740000，`gpufreq_top/cur_freq=238740000`，`npu_freq/cur_freq=440000000`。

相关前序笔记：`notes/o3-npu-e2e-opt.md`（frameloop_fg4 端到端基线、GPU 频点影响）、`notes/o3-npu-perf-v4.md`（NPU 全图/per-node）、`notes/o3-npu-v4-knobs.md`（CU/performance_level 旋钮）、`notes/gpu-nx-analysis.md`（Mali 驱动/扩展）。
相关源码/产物：`tools/npu/src/zerocopy_probe.cpp`、`zerocopy_probe2.cpp`、`zerocopy_npu_test.cpp`、`zc_gpu_prof_gen.py`、`zc_fl_prof.cpp`（生成物）、`tools/npu/out/zerocopy_probe{,2}`、`zerocopy_npu_test`、`zc_fl_prof`、`zc_prof_def.txt`、`zc_prof_gpu.txt`、`zerocopy_npu_test_out.txt`。

---

## 1. 零拷贝前提：mida 内存可导出 dmabuf 且 Vulkan 可 import

### 1.1 mida 侧
- `midaMemoryGetFd` 在 libxnumd 导出（VA `0x8fe90`，实现 `cbz x0; ldr w0,[x0,#0x38]`）：返回 `MemoryImpl` 内部保存的 dma-buf fd（struct 偏移 +0x38），无效返回 0。
- `midaMemoryAlloc(void **out, midaDevice_t dev, uint64_t size, uint32_t flags, uint32_t align, const char *name)`（`0x8f734`）分配 `MemoryImpl`（size 0x78），字段：ptr @+0x10、devVa @+0x18、size @+0x28、fd @+0x38。`flags=5`（与 xnnl_fg4_rt / 现有探针一致）分配出的缓冲区可导出 dmabuf，`midaMemoryGetFd` 返回有效 fd。
- fg4 arena：`buf1`（`midaMemoryAlloc` 58,093,568 B），`x0` 输入在 buf1 内 off=49,766,400 size=8,294,400，`out` 输出 off=16,588,800 size=8,294,400（`xfg4/fg4_540x960.xfg4`）。

### 1.2 Vulkan 侧（`tools/npu/src/zerocopy_probe.cpp`，已编 `tools/npu/out/zerocopy_probe`）
- 设备扩展确认支持：`VK_KHR_external_memory`、`VK_KHR_external_memory_fd`、`VK_EXT_external_memory_dma_buf`、`VK_EXT_external_memory_host`、`VK_ANDROID_external_memory_android_hardware_buffer`、`VK_KHR_buffer_device_address`、`VK_KHR_synchronization2`、`VK_KHR_timeline_semaphore`。
- 导出属性 `VkExternalMemoryBufferCreateInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT` 下：`VkPhysicalDeviceExternalBufferInfo` 对 DMA_BUF 返回 `compatibleHandles=0x200`、`features=0x4`（IMPORTABLE=1，EXPORTABLE=0，DEDICATED_ONLY=0）；`vkGetMemoryFdPropertiesKHR` 正常返回 typeBits（4KB: 0x7e02；64KB: 0x7e02）。
- 实测 `midaMemoryGetFd` 的导出 fd：
  - 4096 B：`fstat` mode=0600，st_size=4096；`readlink /proc/self/fd/N` → `/dmabuf:zc_probe`（dmabuf 匿名 inode）。
  - 8,294,400 B：st_size=8,294,400；8,342,464 B（padded）：st_size=8,343,552（页对齐）。
- 用 `vkAllocateMemory`（不传 dedicated 也 OK；带 dedicated 时 `VkMemoryDedicatedAllocateInfo` + `VK_IMAGE/USAGE` 对应 buffer）import 成功；`VkMemoryRequirements` / `vkGetImageMemoryRequirements` 的 typeBits 与 `VkMemoryFdPropertiesKHR.memoryTypeBits` 有交集，选 type 14。
- import 后的 `VkBuffer` 可直接做 transfer src/dst 及 storage buffer（SSBO）compute 读写；`vkBindBufferMemory` 可绑定同一 VkDeviceMemory 内子区间（用 `VkMemoryDedicatedAllocateInfo` 建议 1:1，验证过 import 两次同一 fd 也成功且内容别名一致）。
- 结论：**midaMemoryAlloc 的 arena 可通过 `midaMemoryGetFd` 导出 dmabuf，在 Vulkan 中作为 VkBuffer import，并从 GPU copy/compute 直接读写**。对齐满足（`minStorageBufferOffsetAlignment=64`，x0/out 偏移均 64 对齐；`minMemoryMapAlignment=64`、`nonCoherentAtomSize=64`）。

---

## 2. GPU↔NPU 零拷贝互操作验证（`tools/npu/src/zerocopy_npu_test.cpp`，产物 `tools/npu/out/zerocopy_npu_test`）

测试程序：`#define XNNLFG2_NO_MAIN` + `#include "xnnl_fg4_rt.cpp"` + 内嵌 `zerocopy_npu_id_spv.h`（GPU compute identity shader，SPIR-V 由 zero-copy 探针测试生成）。
在真机 `/data/local/tmp/fsr4_npu/xfg4/` 下用 `--plan fg4_540x960.xfg4 --input lite_in_540x960.bin --golden lite_out_540x960.bin` 运行；完整输出见 `tools/npu/out/zerocopy_npu_test_out.txt`。

基线（xnnl_fg4_rt 系统路径）：`fg2_setup` init=55.6 ms，alloc=11.0 ms，re=4.5 ms，sub=0.9 ms；buf=2，tensors=48，convs=20，ops=31；baseline NPU launch=21.80 ms，输出与 golden MATCH；CPU 侧 cache in cs/ce=0.34/0.55 ms，out cs/ce=0.36/0.37 ms。
导入 arena：`midaMemoryGetFd` fd=78，**dmabuf st_size=58,093,568**；VkBuffer import OK（dedicated=1，buf_size=req=alloc=58,093,568，memory type 14），**整个 58 MB arena 一次 import 即用**。

| 用例 | 操作 | GPU copy/compute 计时 | NPU launch | 结果 |
|---|---|---|---|---|
| T1 | GPU vkCmdCopyBuffer 写 x0 → NPU → GPU copy 读 out | copy in 4.117 ms（首次 touch 偏冷；probe2 稳态 8.3 MB copy 0.539 ms）、copy out 4.248 ms、compute read out 3.088 ms | rc=0, 20.11 ms | **GPU copy/compute 读均 MATCH**（golden 8,294,400 B） |
| T2 | GPU compute（identity SSBO）写 x0 → NPU → GPU copy 读 out | compute in 5.256 ms（首次）、copy out 5.526 ms | rc=0, 21.37 ms | **MATCH** |
| T3 | **CPU dirty cache 危害**：先 flush 0x11 到 DDR，再 CPU memset(0x55)（不回写/不 flush）造脏 cache 行，GPU copy 写正确 input → NPU | copy in 3.949 ms | rc=0, 21.99 ms | **MISMATCH 2,388,456 B，first=224** |
| T4 | CPU cache 预热后 NPU 写 out，再 CPU 直读（无 cache 操作） | NPU 21.06 ms | rc=0 | 本次顺序 MATCH；但 probe2 证明通用情况必须 `CacheStart/CacheEnd` |

额外验证：
- **T1**：GPU copy 写 input → NPU 读 input → GPU copy 读 output：全 MATCH；GPU compute 读 output：MATCH；CPU 无 cache op 直读 output 也 MATCH（本次 CPU cache 未保留旧 out 行）；`cache_begin` 后 CPU 读也 MATCH（0.162/0.519 ms）。
- **T2**：GPU compute 写 input（SSBO store）同样可被 NPU 正确读到：MATCH。
- **T3 根因**：`memset` 8.3 MB 后部分 CPU 脏 cache 行在后续 GPU/DMA 活动时被回写覆盖 GPU 写入的 input（或 NPU 读到脏/混合数据）；说明 **CPU 不能在被 GPU/NPU 使用的区间留下未 flush 的脏 cache 行**；零拷贝方案必须让 CPU 完全不触碰 arena 的 x0/out 区域（只通过 GPU/NPU 访问），若必须 CPU 读写，则需 `midaMemoryCacheStart/End` 或显式 cache 维护（cache_end 回写脏行）。
- **probe2（`zerocopy_probe2.cpp`）cache 语义实测**（两块 buffer A/B 通过 dmabuf import）：
  - A（CPU 脏 DMABUF 写）→GPU 读：需 `CacheStart`/`CacheEnd` 才一致（无 sync 514,496 错；CacheStart+End、CacheEnd-only、CacheStart-only 均 0 错）。
  - GPU 写后 CPU 预热 cache：无 sync 错 575,104；`CacheStart` 后 0 错。
  - CPU 预热后 GPU write+copy：无 sync 错 1,281,568；`CacheStart` 后 0 错。
  - GPU 写后 CPU 未触碰（cache clean）：无 sync 0 错。
  - 结果可归纳为：**GPU/NPU 写后 CPU 读必须失效（CacheStart 或 CacheEnd），CPU 写后 GPU/NPU 读必须回写（CacheEnd 或 CacheStart+End）**；只要 CPU 不碰，GPU↔NPU 之间无需 cache 操作（T1/T2 证明）。
- 时间：probe2 稳态 GPU copy 0.539 ms/8.3 MB（15.4 GB/s）、GPU compute 1.096 ms（15.1 GB/s）；zerocopy_npu_test 里首次 GPU copy 4.1–5.5 ms 明显是冷启动/首次缺页效应，集成后应先跑 warmup 帧再测。

### 2.1 结论（零拷贝互操作）
1. **可行**：GPU（copy engine 或 compute shader SSBO）写 arena `x0` → NPU 运行（`xnnl_fg4_rt` 同一 plan）→ NPU 写 arena `out` → GPU copy/compute 读，逐位 MATCH。
2. 不需要任何 CPU 参与数据搬运；但 CPU **绝不能**在 x0/out 区间留下 dirty cache 行（T3）；若 CPU 需要读 out（调试/校验）必须 `CacheStart`/`CacheEnd`；若无 CPU 访问则无需 cache op。
3. 需要严格的顺序同步：GPU 写 x0 后等 GPU fence 再 `midaStreamLaunchSubgraphAsync`/`xfg2_run`；NPU `midaStreamSynchronize` 完成后再提交 GPU post（或通过等待事件同步）；不要并行写同一 arena 区间。
4. 风险点：arena 被 `xnnl_fg4_rt` 内部以 `midaMemoryPartCacheStart/End` 操作 L2B？我们的 T1/T2 直接使用已 setup 好的 arena 并成功；集成时需确认 `xgf4` runtime 的 cache start/end 调用不会 flush/invalidate 掉 GPU 写入的脏数据（当前 T1/T2 说明无问题）。

---

## 3. pre/post GPU 时间拆分（Vulkan timestamp + host 计时）

### 3.1 方法
- `tools/npu/src/zc_gpu_prof_gen.py` 从 `tools/npu/src/fsr412_lite_frameloop.cpp` 生成带插桩副本 `/tmp/zc_fl_prof.cpp`（已存档 `tools/npu/src/zc_fl_prof.cpp`，72 KB）：增加 `VkQueryPool`（8 个 TIMESTAMP，`timestampValidBits=64`、`timestampPeriod=1.000 ns`），在 pre/post 命令缓冲插入 `vkCmdWriteTimestamp`，并累计 host 分段。
- pre query：q0=条令开始（begin CB），q1=upload/clear/barrier 后（dispatch 前），q2=pre dispatch 后，q3=scratch→stg_scr 读回 copy 后；post query：q4=开始，q5=upload+clear 后，q6=K1 后，q7=K2 后。
- 编译（NDK r27c）：
  ```
  NDK=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++
  python3 tools/npu/src/zc_gpu_prof_gen.py tools/npu/src/fsr412_lite_frameloop.cpp /tmp/zc_fl_prof.cpp
  $NDK -std=c++17 -O3 -fopenmp -static-openmp -fPIE -pie -DXNNLFG2_NO_MAIN \
    -I nx/third_party/Vulkan-Headers/include \
    -Wl,--dynamic-linker=/system/bin/linker64 -Wl,-rpath,/vendor/lib64:/system/lib64 -Wl,--allow-shlib-undefined \
    /tmp/zc_fl_prof.cpp tools/npu/src/xnnl_fg4_rt.cpp -ldl -lvulkan -o tools/npu/out/zc_fl_prof
  ```
- 运行（`/data/local/tmp/fsr4_npu` 下，锁内）：
  ```
  ./zc_fl_prof --data ./lite_data --weights ./lite_weights.bin --in ./lite_in_960x540.rgba16f \
     --out ./fo_zc1 --frames 8 --fg-plan ./xfg4/fg4_540x960.xfg4
  ```
  QPRE/QPOST 每个 query 只打印 f0、f1 和最后一帧；PROF/SUMMARY 打印全帧平均。日志：`tools/npu/out/zc_prof_def.txt`（默认 top=238.74MHz）、`tools/npu/out/zc_prof_gpu.txt`（写 `gpufreq_top/userspace/set_freq=1593600000` 后运行，运行完恢复）。

### 3.2 结果（8 帧；稳态为帧 1–6，f0 含首帧初始化/冷启动，f7 含末帧额外 copy）
注意：本次测量期间 `gpufreq_top` 默认 238.74 MHz、`gpufreq_core` dynamic 在 119–576 MHz 间波动；`gpufreq_top` 锁 1593.6 MHz 两次运行的 shader 时间段几乎一致（见下表），说明此时 pre/post 已非单纯 top 频点受限（或 core/带宽成为瓶颈）；与之前 lead 记录的 57.2 ms 默认（core 低态）相比，本次默认已测得 ~45 ms 总时延（稳态 ~42 ms），频率状态变量需在对比中标注。

**默认 top=238.74 MHz（`zc_prof_def.txt`）8 帧平均**（PROF 段含 f0/f7 拉高 host_rec/npup，稳态看 QPRE/QPOST 与 frame 行）：
- frame 1–6 稳态：`pre≈9.8–10.6 ms`，`npu≈20.6–21.9 ms（run 18.5–18.8）`，`post≈10.4–10.6 ms`，`total≈41.5–43.1 ms`。
- **GPU pre（QPRE 稳态）**：`prep+copy=2.73/1.78 ms（平均 2.08）`、`dispatch=7.21–7.24 ms（平均 6.73）`、`readback(copy)=0.19–0.73 ms（平均 0.29–0.32）` → **GPU pre 合计 ≈9.1 ms**。
  - prep+copy = 上传纹理（stg_vcol 8.29MB + stg_vmv 2.07MB + stg_vdep 2.07MB）+ 清 hist/reproj/recur/outimg/exposure（~99 MB 写，1920×1080）及 barrier；
  - dispatch = 纯 pre shader（0000.spv，dispatch 120×68×1，约 522k threads）；
  - readback = scratch→stg_scr 8.34 MB copy。
- **GPU post（QPOST 稳态）**：`upload+clear=1.30–1.33 ms（平均 1.42–1.44）`、`k1=2.71–2.72 ms`、`k2=2.42–2.55 ms（平均 2.55–2.58）` → **GPU post 合计 ≈6.7 ms**。
  - upload+clear = stg_npu→scratch 8.34 MB copy + 清 hist/reproj/recur/outimg/exposure (~99 MB)；
  - k1/k2 = 两个 post compute shader（0009.spv / 0013.spv，60×34×1 各）。
- **Host 分段（PROF 8 帧平均，含首末帧）**：pre `rec=1.27`（稳态 f1/f6 的 rec≈0.04 ms，f0=7.12、f7=2.69 拉高平均）、`wait=9.83`（稳态 ~9–10 ms，≈GPU pre 9.1 + fence/提交开销 ~0.7–0.9）、`inv=0.40`、`extract=0.75–0.98`；post `npup=2.39`（稳态 2.1–2.4；CPU 逐行拷 N.out→padded npup 8.34 MB + memcpy 8.34 MB）、`rec=0.05`、`wait=8.84`（GPU post 6.7 + 1.8–2.2 ms 提交/栅栏/队列等待）。
- **frame 总计**：8 帧 avg total=45.2 ms（min=41.5 stable，max=61.2 首帧），pre=11.5、npu=21.7、post=11.3（含 f0/f7）；稳态 total≈42.5 ms。

**锁 GPU top=1593.6 MHz（`zc_prof_gpu.txt`）8 帧平均**：
- QPRE/QPOST 与默认几乎相同：`prep+copy=2.09`、`dispatch=6.78`、`readback=0.32`、`upload+clear=1.42`、`k1=2.72`、`k2=2.58`；frame 1–6 `pre=10.1–10.2`、`npu=20.9–22.0`、`post=10.4–10.5`、`total=42.1–44.3`；SUMMARY avg=45.5（min 42.1/max 61.7），PROF host: pre rec=1.28 wait=9.92 inv=0.44 ext=0.98；post npup=2.11 rec=0.05 wait=8.88。运行后 `gpufreq_core` 回到 119.37 MHz，恢复 top=238.74 MHz。
- 说明：在本次状态，top 锁 1593 与 238.74 的结果无可分辨差异（shader 时间相同），GPU 分量主要由 core/dynamic 频点、DDR 带宽或提交开销决定；之前 57.2→44.5 ms 的收益来自低 core 状态被拉起，后续对比实验需同时记录 `gpufreq_core/cur_freq`（并用 dynamic 的 policy/负载条件控制）。

### 3.3 汇总表（每帧，稳态，当前设备状态）
| 阶段 | 子项 | 时间 (ms) | 说明 |
|---|---|---:|---|
| pre | GPU upload+clear+barrier | 2.08 | 3 个纹理 upload + 5 个 image clear（~99 MB） |
| pre | **GPU pre shader dispatch** | **6.73** | 纯 shader（0000.spv，120×68×1） |
| pre | GPU scratch→stg readback copy | 0.29 | 8.34 MB copy |
| pre | Host extract x0（OpenMP） | 0.75–0.98 | 8.29 MB compact 提取 |
| pre | Host invalidate + record | 0.4 + ~0.04（稳态） | 含 fence/队列开销 |
| pre | **pre 总计** | **≈10.1** | 其中 GPU 9.1 |
| NPU | xnnl_fg4_rt launch+run+sync | 21.5–21.8 | run≈18.6–18.8；与 pre/post 串行 |
| post | CPU npup 组装（N.out→padded） | 2.1–2.4 | 16.6 MB CPU 拷贝 |
| post | GPU upload+clear（stg_npu→scratch + 5 clears） | 1.42 | 8.34 MB copy + ~99 MB clears |
| post | **GPU K1 shader** | **2.72** | 0009.spv |
| post | **GPU K2 shader** | **2.55–2.58** | 0013.spv |
| post | Host submit/fence wait | 8.5–8.9（含 GPU 6.7 + ~1.8–2.2 开销） | |
| post | **post 总计** | **≈10.4–10.5** | |
| 其他 | frame 记录/收尾 | 0.4 | |
| 合计 | **稳态 total** | **≈42.5**（8帧含首末 avg 45.2） | 与 1593 锁频 run 一致 |

**纯 shader dispatch 合计 = 6.73 + 2.72 + 2.55 ≈ 12.0 ms/帧**；copy/clear/readback = 2.08 + 0.29 + 1.42 ≈ 3.8 ms/帧；GPU 总执行 ≈ 15.8 ms/帧（pre 9.1 + post 6.7）；CPU 显式搬运（extract 0.8 + npup 2.2）≈ 3.0 ms/帧，其余为 fence/提交/队列等待开销与 cache invalidate。

---

## 4. 零拷贝集成后的 GPU 占用与端到端预估

当前流程中 CPU 参与：
1. pre：GPU 写 scratch padded x0 → readback copy 到 stg_scr（GPU 0.29 ms）→ CPU extract 紧凑 x0（0.8–1.0 ms）→ CPU 拷入 NPU input（另计） → mida cache 操作。
2. post：CPU 把 NPU out 紧凑数据扩成 padded npup（2.1–2.4 ms）→ CPU 拷入 stg_npu → GPU copy 到 scratch（含在 1.42 ms upload+clear 里）→ post shader。

零拷贝改造（理想：pre 直接写 compact x0 到 arena；post 直接读 compact N.out）：
- **GPU**：
  - pre 保留 upload/clear/barrier 2.08 ms + 若 pre shader 改成直接写 compact x0 则 dispatch 仍 ~6.7 ms（甚至可能略降，因为不写 padded 行尾）；**去掉 readback copy 0.29 ms** → GPU pre ≈8.8 ms。
  - post 保留 clears ~1.2–1.3 ms（去 stg_npu→scratch upload copy ~0.2 ms）+ K1 2.72 + K2 2.55 → **GPU post ≈6.5 ms**；若 post shader 不改而加一个 GPU pack kernel（compact→padded），再加约 0.2–0.5 ms。
  - **纯 shader 时间（12.0 ms）不变**，零拷贝对 GPU 执行时间的直接节省只有 ~0.5–0.8 ms（readback+upload copy）；GPU 占用不会因此大降，若要降 GPU 占用需优化 pre/post shader 或把 pre/post 部分移到 NPU/CPU。
- **CPU/胶水节省**：
  - 去掉 pre extract 0.8–1.0 ms + invalidate 0.4 ms + post npup 2.1–2.4 ms + record/额外拷贝 ≈ **3.5–4.5 ms/帧** 的 CPU 侧/等待开销；
  - 若去掉 readback copy 0.29 + upload copy ~0.2 及部分 fence 等待，端到端总时延预计从稳态 ~42.5 ms 降至 **~38–39 ms**（-4~-5 ms，-10~12%）；其中 NPU 21.5 ms 成为最大单项，pre 8.8 ms、post 6.5 ms。
- **GPU 每帧占用预计**（零拷贝后，稳态、当前频点状态）：**pre ≈8.8 ms + post ≈6.5 ms ≈15.3 ms**（不含 fence/显示合成），恢复/抢占前后基本不变；相比当前 GPU 纯执行 15.8 ms 仅省 ~0.5 ms，说明**零拷贝主要收益在 CPU 搬运/失效/等待，不在 GPU 算力**。

### 4.1 集成还需完成的工作（缺失项）
1. **布局打通（必须）**：
   - pre shader 当前输出 padded（PAD_STRIDE=15,392 B/行，1920 列背景；x0 区 8,342,464 B），NPU 需要紧凑 540×960×16（8,294,400 B，行 stride 15,360 B）。集成方式：改 pre shader 的输出寻址/参数直接按紧凑 stride 写 arena x0 偏移 49,766,400；或加 GPU pack kernel（把 padded 区域压紧写到 x0，GPU copy ~0.2–0.5 ms，仍替代 CPU extract + readback）。
   - NPU 输出紧凑 N.out（8,294,400 B），post shader 当前读 padded（8,342,464 B，每行多 32 B）。集成方式：改 post shader 从紧凑 stride 读 arena out 偏移 16,588,800；或加 GPU unpack/pack kernel（约 8.3 MB copy）；不要再用 CPU npup 组装。
2. **Vulkan 资源绑定**：import 整个 58 MB arena 为一个 `VkBuffer`（已在 `zerocopy_npu_test.cpp` 验证），x0/out 作为 buffer offset（49,766,400 / 16,588,800）传给 pre/post compute 的 SSBO 或 copy；若某些 shader 用 texture/sampled image，需用 `VkBufferImageCopy` 或 linear image（当前 pre/post 是 SSBO/纹理混合，需按实际 shader 改 descriptor）。必须保证 `minStorageBufferOffsetAlignment=64` 对齐（已满足）。
3. **同步与 cache**：
   - 每帧顺序：GPU pre 提交并等 fence → NPU launch（`midaStreamSynchronize` 返回后）→ GPU post 提交并等 fence；若做帧间流水，需依赖事件/semaphore 保证同一 arena 区域无读写竞争。
   - **禁止 CPU 映射/写入 arena 的 x0/out 区间**（T3 脏 cache 回写会破坏数据）；若 CPU 调试读 out，先 `midaMemoryCacheStart`/`CacheEnd`（probe2 已验证）。集成后在真实 frameloop 中先跑 warmup 帧（首次 GPU 访存 4–5 ms，稳态 0.5–1.1 ms）。
4. **runtime 内部 cache 操作检查**：`xnnl_fg4_rt` 每次 launch 前后的 `midaMemoryCacheStart/End`（或 `PartCache`）会影响 L2B/缓存一致性，需确认它不会把 GPU 写入的 x0 丢弃/或与 GPU 缓存行冲突；建议集成时保留 `midaStreamSynchronize` 作为顺序点，并在驱动层观察（本次直接调用验证无问题）。
5. **输入/输出偏移要保持 plan 一致**：若用 padded 布局走 pre shader 原样输出，则需要 GPU pack kernel 后再交给 NPU（不要改 plan 里的 tensor bytes 除非重排 shape/stride）。`x0` 与 `out` 在 buf1 内偏移来自 plan JSON（49,766,400 / 16,588,800），不要把整个 buf1 的起始当 x0。

### 4.2 复现命令与日志
- 零拷贝互操作（已跑）：push `tools/npu/out/zerocopy_npu_test` 到 `/data/local/tmp/fsr4_npu/`，锁内运行（`--plan` 不传则默认 `tools/npu/out/xfg4/fg4_540x960.xfg4`；设备上用 `-p ./xfg4/fg4_540x960.xfg4 -i ./xfg4/lite_in_540x960.bin -g ./xfg4/lite_out_540x960.bin` 的相对路径）。
- 仪器化 frameloop：见 §3.1；日志 `tools/npu/out/zc_prof_def.txt`、`zc_prof_gpu.txt`。GPU 锁频（实验用）：`echo 1593600000 > /sys/class/devfreq/gpufreq_top/userspace/set_freq`，结束恢复 `echo 238740000 > ...`；当前已恢复 top=238740000、NPU=440000000。

## 5. 待确认/后续
- 当前 GPU 分量测量在 top=238.74/core=dynamic 下完成，与 lead 记录的 1593 锁频 44.5 ms 处于同一水平（稳态 ~42 ms）；若要给最终产品数据，需固定 core 频点策略（dynamic 不可锁，仅能通过 workload/温度维持）或重复标注 `gpufreq_core/cur_freq`。
- 零拷贝对端到端预计收益约 4–5 ms（主要来自 CPU extract/npup/invalidate/readback 等胶水）；GPU 纯 shader 12.0 ms（pre 6.7 + post 5.3）仍是余下最大 GPU 开销，需与 pre/post 优化任务协同（改变 shader 布局时一并优化）。
- 尚未实现真实 frameloop 的零拷贝版本（只验证互操作与算出收益上限）；集成需要改 pre/post shader 的输入输出寻址（或加 GPU pack/unpack kernel），属于下一步开发工作。
