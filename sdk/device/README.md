# 设备端运行说明（Xiaomi Pad 9 Pro Max / 玄戒 O3 / 已在真机验证 2026-12-16）

本流程已在真机上实测通过：320×240 与 1080p 的整链 VGF 经 `VK_ARM_data_graph` 在 Mali-G2-Ultra-NX 上运行成功，设备输出与 host 端 Arm ML 仿真输出**逐位一致**（详见 `../docs/notes/device-vgf-validation.md` 与 `../docs/final-report.md` §8.4）。

## 前置条件
- 平板可通过 adb 连接：USB 接本机，或平板接在别的机器（如 Mac）上时，在 Mac 执行 `adb tcpip 5555`，本机 `adb connect <平板IP>:5555`。多设备时向脚本传 `SERIAL`。
- 平板系统 Android 17（API 37，16 KB 页），GPU Mali-G2-Ultra NX（DDK r56p0-15bet0）；`adb devices` 中设备状态为 `device`。
- `nx/build-android/scenario-runner` 为本 SDK 用 NDK r27c 构建的 aarch64 可执行文件（API 35，16 KB 页兼容已实测）；`libscenario_runner_jni.so` 同目录推送。
- 仅写入 `/data/local/tmp/fsr4/`，不需要 root，不触碰系统分区。

## 1. host 侧准备
```bash
SDK=<sdk 根目录>
mkdir -p /tmp/fsr4dev
# 合成输入（备选：真实 7 通道 fp16 输入，需自备 (H,W,7) npz 的 input 字段或 (1,H,W,8) fp16 npy）
$SDK/tools/mlvenv/bin/python $SDK/device/make_input.py --h 1080 --w 1920 --seed 0 --out /tmp/fsr4dev/NHWC_inputs.npy
cp $SDK/nx/build-android/scenario-runner $SDK/nx/build-android/libscenario_runner_jni.so \
   $SDK/out/fsr4_yingtian/fsr4_1080p.vgf /tmp/fsr4dev/
python3 $SDK/device/make_scenario.py --vgf /tmp/fsr4dev/fsr4_1080p.vgf \
   --input /tmp/fsr4dev/NHWC_inputs.npy --h 1080 --w 1920 --out /tmp/fsr4dev/scenario.json
```
320×240 复测：把 VGF 换成 `out/fsr4_yingtian/fsr4_320x240.vgf`，`make_input.py --h 240 --w 320 --seed 7`，场景 `--h 240 --w 320`。
`scenario.json` 里 `src` 是相对路径（VGF 文件名、`NHWC_inputs.npy`）；`run_on_device.sh` 会把 VGF 源统一改写成 `model.vgf` 后推送。

## 2. 推送到设备并运行
```bash
$SDK/device/run_on_device.sh /tmp/fsr4dev                 # 自动选唯一 adb 设备
$SDK/device/run_on_device.sh /tmp/fsr4dev - /tmp/fsr4dev/fsr4_320x240.vgf   # 指定 VGF
$SDK/device/run_on_device.sh /tmp/fsr4dev 192.168.233.158:5555              # 指定序列号（"-"=默认设备，自动选唯一）
```
脚本等价于：
```bash
adb -s <serial> shell "mkdir -p /data/local/tmp/fsr4/out"
adb -s <serial> push scenario-runner libscenario_runner_jni.so model.vgf NHWC_inputs.npy scenario.json /data/local/tmp/fsr4/
adb -s <serial> shell "cd /data/local/tmp/fsr4 && chmod +x scenario-runner && \
  LD_LIBRARY_PATH=/data/local/tmp/fsr4:/vendor/lib64:/system/lib64 ./scenario-runner --scenario scenario.json --output out"
adb -s <serial> pull /data/local/tmp/fsr4/out/__out.npy /tmp/fsr4dev/device_out.npy
```
- 预期：`scenario-runner` 调用系统 Vulkan loader → `/vendor/lib64/hw/vulkan.mali.so` → `VK_ARM_data_graph` + `VK_ARM_tensors`，驱动内完成 TOSA→NX 编译与执行。日志会打印 `Device: Mali-G2-Ultra-NX MC16`、每阶段耗时与 `Results stored`；`VK_ARM_data_graph_neural_accelerator_statistics` 未启用的提示无影响（仅统计）。
- 若失败：`adb logcat` 与 `VK_LOADER_DEBUG=all` 查看加载器是否选中 mali ICD；确认 `libscenario_runner_jni.so` 与 runner 同目录；确认 `/data/local/tmp` 允许执行。多设备时确认 `-s <serial>` 正确。

## 3. 实测结果（2026-12-16）
| 项 | 320×240 | 1080p（seed0） |
|---|---|---|
| 输出 | (1,240,320,8) fp16 | (1,1080,1920,8) fp16 |
| 与 host 仿真（Lavapipe + Arm ML 0.10.0） | `np.array_equal=True`（逐位一致） | `np.array_equal=True`（逐位一致） |
| 与 NumPy/HLSL 参考 | ndiff 592,874/614,400=96.4964%、maxdiff 1.2236、SNR 29.22 dB | ndiff 16,024,204/16,588,800=96.5965%、maxdiff 1.6343、MSE 0.004268、SNR 28.96 dB |
| 管线会话内存 | 4,915,200 B | 132,710,400 B |
| setup（资源+会话，含着色器编译） | 约 1 s 量级（设备空闲） | 首次约 2.97 s |
| 单次 dispatch→结果写回 | — | 171 ms（含 fence 与 33 MB 写回） |
| 10 条排队 `dispatch_graph` | — | 共 446–459 ms（≈45.6 ms/帧，≈22 fps） |

- 设备被占用（loadavg≈4、后台浏览器/WebView 活跃）时 1080p setup 可增至约 36 s，属设备争用。
- **一次不要排队超过 10 条 dispatch**：50 条 `dispatch_graph` 的尝试使进程 RSS 涨到约 4.8 GB 并卡在 futex_wait（已 kill，无持久影响）；需要压测时分小批。
- 复测文件位于 `/data/local/tmp/fsr4_vgf/`（scenario-runner、model.vgf、scenario*.json、NHWC_inputs*.npy、out/__out.npy），均为用户空间临时文件，可删除。

## 4. 对比与记录
```bash
# 与 host 运行结果（由 run_full.py 生成的 run/out/__out.npy）比较
$SDK/tools/mlvenv/bin/python -c 'import numpy as np,sys; a=np.load(sys.argv[1]); b=np.load(sys.argv[2]); d=np.abs(a.astype("f4")-b.astype("f4")); print("shape",a.shape,b.shape,"equal",np.array_equal(a,b),"max",d.max(),"mean",d.mean())' /tmp/fsr4dev/device_out.npy /tmp/host1080/run/out/__out.npy
```
记录：运行总时间、是否命中 NX（可用 `neural_allowed_mask` / 驱动日志 / 性能计数器对比 16 核 vs 禁用 NX）、输出与参考/仿真的差异。

## 5. 已知说明
1. **TOSA profile**：驱动实测接受 `pro_int` 路径下的 f32 算子（本图 p0 的 f32 conv/mul、p13 的 f32 cast/mul/cast 均正确执行），无需纯整数回退。
2. 脚本和二进制已按本机上机步骤核对；`run_on_device.sh` 支持自动选设备与任意 VGF 文件。
3. 未包含 `pre.hlsl`/`post.hlsl`：设备端输入需要是 8 通道（7 有效 + 1 零）fp16；输出需要由调用方按 post 阶段消费。
4. NPU 不在本脚本范围：NBG 编译可在设备复现（见 `../npu/README.md`），但 O3 无 NBG 执行路径（`libNPURuntime` O1 sft ABI 不匹配），见 `../docs/notes/npu-fsr4-nbg.md` §8。


## 6. FSR 4.1.2 Lite 端到端流水线（Vulkan pre + O3 NPU 15 conv + Vulkan K1/K2）

- 交付文件位于 `../npu/fsr412_lite/`：`fsr412_lite_pipeline`（两槽流水线，源 `fsr412_lite_pipeline.cpp`）、`fsr412_lite_frameloop`（串行版）、`fsr412_lite_npu`/`fsr412_lite_npu_opt`（纯 NPU 网络）、`data/{0000,0009,0013}.spv` + `data/weights.bin`、`lite_weights.bin`、`lite_in_960x540.rgba16f`、`lite_ref.py`、`compare_lite.py`、`export_lite_weights.py`、`fsr412-lite-frameloop.md`。
- 一键安装+验证（需平板已连 adb 且已 root，本机默认 serial `192.168.233.158:5555`）：
```bash
ADB=adb sh sdk/device/install_fsr412_lite.sh 192.168.233.158:5555 2
```
脚本把运行文件推送到 `/data/local/tmp/fsr4_npu/`，创建 `out_install/`，运行 2 帧并打印 `out.rgba16f` md5；期望 `ed6a2ac66fb35b3319f172ad29075ec3`（新；2026-12-17 00:38 修正 NPU_OUT_BASE 16684928→16687104 后的 golden，旧错位值 `e3a34a50…` 已废弃）。实测（修正后新 binary）：同步 frameloop 10 帧 avg 52.6 ms，异步 12 帧 avg 32.4 ms，md5 一致。
- 手动压测：
```bash
cd /data/local/tmp/fsr4_npu
export LD_LIBRARY_PATH=.:/vendor/lib64:/system/lib64
./fsr412_lite_pipeline --data data --weights lite_weights.bin --in lite_in_960x540.rgba16f --out fo_pipe --frames 2400
```
- 图像演示（在 host 上）：`ADB=adb LITE_PYTHON=python3 bash sdk/device/run_lite_on_image.sh input.png out_lite.png 1`（内部：PNG→960×540 RGBA16F→推设备→`fsr412_lite_pipeline --frames 1`→回读→1920×1080 PNG；依赖 `sdk/npu/fsr412_lite/lite_rgba16f.py` 与 numpy+pillow；演示素材/输出在 `../npu/fsr412_lite/demo/`，说明见 `notes/fsr412-lite-demo.md`）。
- 实时查看器演示（14:42）：`ADB=adb LITE_PYTHON=python3 bash sdk/device/run_lite_viewer.sh input.png 300`（安装 `../npu/fsr412_lite/viewer/fsr4lite-viewer.apk` 全屏 NativeActivity，root 运行 `fsr412_lite_pipeline --in-dir frames --live .../files/live/frame.rgba8`，App 实时上屏；真机 30 帧 avg 28.8 ms、33.5 fps，logcat `fsr4lite: displayed frame N`，截图 `demo/tablet_viewer_shot.png`；说明见 `notes/fsr412-lite-viewer.md`）。
- 说明：`fsr412_lite_pipeline` 以 root shell（`u:r:ksu:s0`）运行，内部 `dlopen("/vendor/lib64/libxnumd.so")` + `dlopen("/vendor/lib64/libxnnl.so")` 并访问 `/dev/hpc-cdev`；普通 shell（uid 2000）无权限。输出目录需预先存在。
