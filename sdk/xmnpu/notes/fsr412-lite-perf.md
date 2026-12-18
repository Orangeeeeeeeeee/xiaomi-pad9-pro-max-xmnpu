# FSR 4.1.2 Lite O3 NPU 通路性能优化（fsr412_lite_npu_opt）

日期：2026-12-16 12:30–12:40（目标树 `npu/fsr412-perf`）
设备：小米平板 9 Pro Max（yingtian，玄戒 O3 / Mali-G2-Ultra-NX），adb `192.168.233.158:5555`，uid=0 `u:r:ksu:s0`。
输入：`lite_in_540x960.bin`（540×960×16 int8），权重 `lite_weights.bin`（LITEW1，15 层 conv），输出 `540×960×16` int8（=8,294,400 B）。

## 1. 优化前后（真机，单次进程）

| 项目 | 原版 `fsr412_lite_npu.cpp` | 优化版 `fsr412_lite_npu_opt.cpp` |
|---|---|---|
| 初始化（逐层 stride 扫描/desc/reorder/alloc/instantiate） | ~342 ms（含在每帧里） | **~2.6–4.4 ms**（仅在 init 做一次） |
| NPU 执行 TOTAL | **278.8–327.2 ms** | **52.6–65.9 ms**（12 次，均值 ~57.7 ms，CU=2/PERF=2） |
| 其中 launch+sync（15 次） | ~37 ms | **22.0–28.0 ms** |
| 其中 CPU 胶水 + 传输 + cache 同步 | ~242 ms | **29.7–37.9 ms** |
| 输出校验（md5） | 98eb12b1c07c7a5e3be17553a3882127 | 同左（12/12 次一致） |
| 输出统计 | n=8294400 sum=-76764755 min=-128 max=127 nonzero=8229392 | 同左 |

帧内“other”=0.0 ms（输出缓冲在计时外预分配）；整进程墙钟 ~104–138 ms（含读输入、写输出、统计循环）。

## 2. 改动要点（`tools/npu/src/fsr412_lite_npu_opt.cpp`，~770 行）

1. **初始化与帧解耦**：每层只做一次 `(H+dh, W+dxp)`/`conv_reorder_size` 探测（k3s3 在 270×480 需 pad 到 272×480，底 2 行 0）、descriptor/epl/ep 创建、`xnnlConvDataReorder` 权重+SDP 重排并上传 device-mapped `w_buf/sdp_buf`、`sub_create`+`conv_create`+`sub_instantiate`。帧内不再创建/销毁任何 desc/sub/alloc/reorder。
2. **设备缓冲常驻 + VA 直连**：15 个输出缓冲常驻；无胶水的相邻层直接以前一层输出 VA 作 `in_va`（conv1←O0，conv2←O1，conv7/8←O6，conv11/12←O10，conv3/4←r_buf）；需要胶水的层有自己的 `in_buf`（0,5,6,9,10,13,14）；额外 `r_buf`、`e0lo_buf`、`e0hi_buf`。k3s3 的 padding 行在 init 清零后不再重写。
3. **CPU 直接在 device-mapped 缓冲上做胶水**：`mem_cache_start/end` 成对接入（读 NPU 输出前 invalidate；写 CPU 数据后 flush）。**修复关键 bug**：`P[5].out`（h2）与 `P[9].out`（h3）在 concat 前漏调 `gl(5)/gl(9)`（cache_start），导致偶发读到脏 cache 输出不一致；补上后 CU=2/PERF=2 连续 12 次 md5 完全一致。
4. **NEON 化胶水算子**（`#include <arm_neon.h>`，保留标量 fallback）：
   - `relu_p`：`vmaxq_s8(x,0)` 16B/次（O1 16.6 MB、O6/O10 各 8.3 MB 原地）。
   - `add_2a_b_p`：`r=RNE((2*f1+x0)/2)`、`e0lo/e0hi=RNE((2*f2+d0)/2)`，用 `vaddl_s8`→`vshrq_n_s16` 实现 `(x+((x>>1)&1))>>1`，`vqmovn_s16` 饱和。
   - `add_clamp_p` / `add_a2b_clamp_p`：z3lo=`clamp(f3lo+e0lo)`、z3hi=`clamp(f3hi+2*e0hi)`。
   - `concat_nhwc_p`：16B+16B 的 NEON 加载/存储；pad copy 用 `memcpy`。
   - **融合最终阶段**：d2s(clamp(up_lo+up_hi)) + r 一趟完成（NEON 读 64B ul/uh，写 4×16B 到 2×2 输出像素，最后 `add_clamp_p(out, r)` 线性一遍），省掉 8.3 MB 中间 upv。
5. **launch 参数**：`midaLaunchConfig{cu_num=O3NPU_CU(默认2), performance_level=O3NPU_PERF(默认2), ddr_ratio=1.0, fw_timeout=10000, name="fsr412_lite"}`。

## 3. CU/PERF 档位实测（md5 均对拍默认输出 98eb12b1…）

- 默认 CU=2 PERF=2：55.9–65.9 ms（12/12 正确，均值 ~57.7）。
- CU=2 PERF=1 / 0：~63 ms / ~64 ms。
- CU=4 PERF=1：48.6–66.2 ms（3/3 正确）；CU=4 PERF=2：59–62 ms（2/2 正确）。
- CU=1 PERF=0：72.4 ms；CU=1 PERF=2：~65 ms（其中一次在 CU=6/8 进程挂起被杀后首跑得到错误 md5 846ae…，二跑恢复；**不建议在异常退出后直接复用设备状态**）。
- CU=3/4/6/8：曾出现输出不全或进程卡在 init（推测 cu_num 超过 NPU 可用调度数时 instantiate/launch 挂起；CU≥6 直接挂起，应避免）。保持默认 2/2。

## 4. 复现

```bash
# 主机编译（NDK r27c）
NDK=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin
$NDK/aarch64-linux-android35-clang++ -O3 -std=c++17 -fPIE -pie \
  -Wl,--dynamic-linker=/system/bin/linker64 -Wl,-rpath,/vendor/lib64:/system/lib64 \
  tools/npu/src/fsr412_lite_npu_opt.cpp -o tools/npu/fsr412_lite_npu_opt
adb -s 192.168.233.158:5555 push tools/npu/fsr412_lite_npu_opt /data/local/tmp/fsr4_npu/
adb -s 192.168.233.158:5555 shell 'cd /data/local/tmp/fsr4_npu && \
  LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 \
  ./fsr412_lite_npu_opt --h 540 --w 960 --weights lite_weights.bin \
  --input lite_in_540x960.bin --output out_opt.bin'
# -> init: ~3 ms (15 convs precompiled)
# -> out: n=8294400 sum=-76764755 min=-128 max=127 mean=-9.255 nonzero=8229392
# -> frame: total=~58 ms (launch+sync=~25, glue=~33, other=0.0)
```

## 5. 结论与剩余优化方向

- NPU 15 层网络：**~279 ms → ~58 ms（约 4.8×）**，输出与参考/原版逐位一致（md5 98eb12b1…，12/12 次稳定）。
- 结合 GPU pre (~14 ms) + post (~14 ms)，核心帧时长从 ~0.9–1.0 s 墙钟降到 ~0.2 s 级（含进程/IO 墙钟 ~0.12–0.14 s 的单步开销仍待一个进程内合并）。
- 进一步可做（未做）：
  1. 子图合并减少 launch 次数：conv0+conv1（无胶水）、conv3+conv4、conv7+conv8、conv11+conv12、conv13+conv14 可各合成一个多节点 subgraph，launch+sync 15→10 次，预计再省 ~8–10 ms。
  2. 把 pre/K1/K2 的 Vulkan 与 NPU 放进同一进程并尝试 GPU 引擎与 NPU 并发（pre 与部分 CPU 准备重叠）。
  3. 胶水 30 ms 里约一半是 cache 同步/拷贝（约 80 MB 内存流量），可尝试进一步合并 pass 与 8 位向量化；或把 conv6/conv10 的 concat 改用 NPU-side concat kernel（已知 float32-only，不适用 int8，故保留 CPU）。
- 约束遵守：仅写 `/data/local/tmp/fsr4_npu`，未触碰任何系统分区；所有 root 操作都有依据（m02349）。
