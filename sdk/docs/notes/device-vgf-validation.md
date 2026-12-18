# 真机验证：FSR4 VGF 在小米平板 9 Pro Max（Mali-G2-Ultra-NX）上执行（2026-12-16）

> 结论：**FSR4 4.0.2 INT8 balanced 的整链 VGF（14 pass）已在平板 GPU（Arm Mali-G2-Ultra-NX MC16）上通过 `VK_ARM_data_graph` 执行成功**，320×240 与 1080p 的输出与 host 端 Arm ML 仿真层（Lavapipe）**逐位一致**（float16 数组 `np.array_equal=True`），并与 NumPy/HLSL 参考在预期误差范围内（SNR ≈ 29 dB，与 host 仿真结果完全一致）。这证明 TOSA→VGF 的 `pro_int` 降级（含 p0 f32 卷积/乘法、p13 f32 转换/乘法/转换）被 Android 17 设备上的 Mali 驱动接受并正确执行。

## 1. 设备与权限

- 设备：小米平板 9 Pro Max（`yingtian`，型号 M367FC），Android 17 / API 37，系统 `OS4.0.21.0.XBMCNXM`；bootloader 仍锁定（`flash.locked=1`），**所有操作只写 `/data/local/tmp`，未改动任何系统分区**（用户约束 m02349）。
- 连接：USB 调试接在 Mac 上（`adb devices` 可见 `038BA07247444540 yingtian`）；在 Mac 上执行 `adb tcpip 5555` 后，host 可直接通过 `adb connect 192.168.233.158:5555` 操作（host adb 为 `/usr/lib/android-sdk/platform-tools/adb`）。本机环境标 `-s 192.168.233.158:5555`（曾出现 "more than one device/emulator"，需显式 `-s`）。
- root：KernelSU 已加载（`kernelsu 192512 Live`），用户在 08:25 给 shell 授 root 后，`adb -s 192.168.233.158:5555 shell id` → `uid=0(root) context=u:r:ksu:s0`，`/system/bin/su` 可用。su 指令使用有明确目的：查看 logcat/dmesg、运行 `/data/local/tmp` 下自编程序；未写入系统分区。
- 设备 GPU：`Mali-G2-Ultra-NX MC16`（scenario-runner 识别 `IntegratedGpu, Vendor: 0x13b5`），`/dev/mali0` 存在且 crw-rw-rw-。
- 驱动告警（scenario-runner）：`VK_ARM_data_graph_neural_accelerator_statistics extension is present, but dataGraphNeuralAcceleratorStatistics feature is not supported. Disabling Neural Accelerator statistics support.`——仅统计特性不可用，图正常执行。linker 对 `$/vendor/lib64/hw/../egl` 的 normalize_path 告警来自厂商环境，无影响。

## 2. 方法

工具全部来自 SDK：
- 运行器：`sdk/nx/build-android/scenario-runner`（aarch64 ELF，186 MB，API 35，NEEDED 仅 libdl/liblog/libm/libc；`libscenario_runner_jni.so` 一并推送但本流程未依赖）。
- 图：`out/fsr4_yingtian/fsr4_320x240.vgf`（175,024 B）、`fsr4_1080p.vgf`（175,008 B）；场景里 `src` 相对路径指向 `model.vgf`。
- 输入：NPZ `input`（(H,W,7) fp16）补第 8 通道 0 → `NHWC_inputs.npy`（(1,H,W,8) fp16）。320×240 用 `tools/fsr4/tests/fsr4_ref_320x240_seed7.npz`；1080p 用 `/tmp/fsr4_ref_1080p_seed0.npz`（host 由 `fsr4_ref.py` 生成）。
- 场景 JSON（与 `sdk/device/make_scenario.py` 相同结构）：graph 资源 `model.vgf`；tensor `NHWC_inputs` dims [1,H,W,8] `VK_FORMAT_R16_SFLOAT` readonly src npy；`__out` dims [1,H,W,8] `VK_FORMAT_R16_SFLOAT` writeonly dst `__out.npy`；command `dispatch_graph` 绑定 set 0 id 0/1。
- 设备端执行：
  ```sh
  adb -s 192.168.233.158:5555 shell 'mkdir -p /data/local/tmp/fsr4_vgf/out'
  adb -s ... push scenario-runner libscenario_runner_jni.so scenario.json NHWC_inputs.npy fsr4_320x240.vgf /data/local/tmp/fsr4_vgf/
  adb -s ... shell 'cd /data/local/tmp/fsr4_vgf && mv fsr4_320x240.vgf model.vgf && chmod +x scenario-runner && \
    export LD_LIBRARY_PATH=/data/local/tmp/fsr4_vgf:/vendor/lib64:/system/lib64 && \
    ./scenario-runner --scenario scenario.json --output out'
  adb -s ... pull /data/local/tmp/fsr4_vgf/out/__out.npy out/fsr4_yingtian/device_run/device_out_320x240.npy
  ```
- host 对拍：`tools/mlvenv/bin/python tools/fsr4/run_full.py --ref <npz> --workdir /tmp/host... --report ...`（host 输出在 `<workdir>/run/out/__out.npy`）。

## 3. 结果

### 3.1 320×240（seed7）

| 项 | 设备 | host 仿真（Lavapipe + Arm ML 0.10.0） | NumPy/HLSL 参考 |
|---|---|---|---|
| 输出 shape/dtype | (1,240,320,8) float16 | 同 | 参考 (240,320,8) fp16 |
| 与参考 ndiff | 592,874 / 614,400 = 96.4964% | 592,874 / 614,400 = 96.4964% | — |
| maxdiff | 1.2236328125 | 1.2236328125 | — |
| mean abs diff | 0.03949535 | 0.03949535 | — |
| 与 host 仿真输出 | **逐位一致（np.array_equal=True）** | — | — |
| 运行耗时 | 场景 setup 约 0.98 s（管线会话内存 4,915,200 B）；dispatch→结果写回约 8 ms 级（见 3.3） | 3.72 s | — |

### 3.2 1920×1080（seed0）

| 项 | 设备 | host 仿真 | 参考 |
|---|---|---|---|
| 输出 shape/dtype | (1,1080,1920,8) float16 | 同 | (1080,1920,8) fp16 |
| 与参考 ndiff | 16,024,204 / 16,588,800 = 96.5965% | 16,024,204 / 16,588,800 = 96.5965% | — |
| maxdiff | 1.63427734375 | 1.63427734375 | — |
| mean abs diff | 0.0395430364 | 0.039543… | — |
| MSE / SNR | 0.0042681377 / 28.96 dB | 0.0042681377 / 28.96 dB | — |
| 与 host 仿真输出 | **逐位一致（np.array_equal=True）** | — | — |
| 运行耗时 | setup（资源+会话，管线会话内存 132,710,400 B）约 2.97 s（设备空闲时）；单次 dispatch→结果写回 171 ms；10 次排队 dispatch 共 446–459 ms（≈45 ms/帧，≈22 fps） | 14.42 s | — |

- 会话内存需求由 scenario-runner 打印：320×240 为 4,915,200 B；1080p 为 132,710,400 B（约 126.6 MiB）。
- 设备输出与 host 仿真逐位一致，同时说明 host 仿真层就是设备驱动的等价语义，之前 40×64 逐 pass 结论与 320×240/1080p 整链误差归因（舍入边界而非图错误）在真机上得到确认。

### 3.3 时延说明与注意

- 1080p 首次运行（09:04:02.723 dispatch → 02.894 Results stored）171 ms 包含等待 fence 与 33 MB 结果写回；`setup resources` → 会话创建 2.97 s（管线/着色器编译一次性开销）。
- 10 条 `dispatch_graph` 命令排队执行：10 条 dispatch 时间戳 09:05:17.913–.916，`Wait for fence` 17.916 → `Results stored` 18.372 = 456 ms → **约 45.6 ms/帧（≈21.9 fps）** 的图执行吞吐（队列方式；含写回一次）。第二次重复 09:09:45.645→46.455 为 810 ms（设备有其他负载/热状态时变慢），但同轮单帧 44.6–81 ms 量级。
- 后续两次运行 setup 变成约 36 s（09:08/09:09），当时设备 loadavg≈4、后台浏览器/WebView 进程活跃、可用内存 3.9 GB；判断是设备被用户使用/CPU 争用导致 shader 编译变慢，非程序错误。**不要一次排队 >10 次 dispatch**：50 次排队的尝试使进程 RSS 涨到约 4.8 GB 并卡在 futex_wait，已 kill；单次/10 次排队正常。
- 复测时建议 `--profiling-dump-path` 或单次/10 次模式，并关闭设备上无关应用。

## 4. 产物与复现

- 设备输出文件：`out/fsr4_yingtian/device_run/device_out_320x240.npy`、`device_out_1080p.npy`；`device_validation_1080p.json`（320×240 对比数据见本文件 §3.1）。
- host 对拍输出（可重建）：`/tmp/host320/run/out/__out.npy`、`/tmp/host1080/run/out/__out.npy`（`run_full.py` 生成，非持久，重建命令见 §2）。
- 设备目录 `/data/local/tmp/fsr4_vgf/`：`scenario-runner`、`model.vgf`（当前为 1080p 副本）、`scenario.json`/`scenario1080.json`/`scenario1080x10.json`、`NHWC_inputs.npy`、`NHWC_inputs_1080p.npy`、`out/__out.npy`。全部为用户空间临时目录内容，可随时删除。
- 可执行脚本：`sdk/device/run_on_device.sh`（需 `adb`；建议显式 `-s <serial>`，见 sdk/device/README.md）。

## 5. 未做 / 下一步

- 未做 4.1.x 模型、pre/post（ZN 输入准备与显示后处理）接入、整机 UI 集成演示；未做帧间隔/热稳定性长时间压测、未测 GPU 频率/功耗。
- 真机输出与 HLSL/GLSL 参考（WebGPU/GLSL 直接参考）逐位对比未做；当前只与 TOSA host 仿真逐位一致（设备驱动下语义 = 仿真层语义），与 HLSL 参考的差异仍是 §8.3 讨论的 int8 舍入边界差。
- NPU NBG 无法在 O3 上经 libNPURuntime 执行（内核 ABI 为 O1 时代 sft 命令，见 `notes/npu-fsr4-nbg.md` 新增 §8）；O3 NPU 实际栈为 xnnl/mida（预编译 kernel），FSR4 走 xnnl 需要后续逆向/映射（未开始）。
- VGF 验证已使 `fsr4-device` 任务完成；SDK 摘要中“真机执行尚未进行”的旧描述已更新（sdk/README.md、docs/final-report.md）。
