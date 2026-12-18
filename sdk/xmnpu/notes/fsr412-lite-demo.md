> **更正（2026-12-17 00:38）：** `NPU_OUT_BASE=16684928` 为错误偏移（K1 读取基址应为 **16687104**，差 2176B=136px）；本文中的旧 golden `e3a34a50…` 与 `1a10067d…` 分别是错位输出，新 golden 为 `ed6a2ac6…` 与 `81cca8ab…`。详见 `notes/o3-npu-k1-offset-fix.md`。

# FSR 4.1.2 Lite 真机图像演示（截图 → 1080p 输出）

日期：2026-12-16 14:31–14:32（Asia/Shanghai）

## 目的
用真实图像验证 `fsr412_lite_pipeline`（Vulkan prepass 0000 → O3 NPU 15 conv → Vulkan K1 0009 + K2 0013）的端到端输出，确认颜色顺序/归一化/分辨率与可重复性。

## 文件
- 工具：`tools/npu/lite_rgba16f.py`（PNG ↔ RGBA16F，960×540 输入 / 1920×1080 输出；`to-f16 in.png out.rgba16f [w h]`、`to-png in.rgba16f out.png [w h] [--tone]`，需要 numpy + pillow，可用 `tools/mlvenv/bin/python3`）
- 主机脚本：`sdk/device/run_lite_on_image.sh <input.png> [output.png] [frames] [serial]`（需 `ADB`/`LITE_PYTHON` 环境变量可覆盖；设备已用 `install_fsr412_lite.sh` 部署）
- 设备输入素材：`sdk/npu/fsr412_lite/demo/tablet_screenshot_1920x1080.png`（平板桌面截图，`adb exec-out screencap -p`）
- 演示输出：`sdk/npu/fsr412_lite/demo/tablet_screenshot_lite_out_1920x1080.png`；工作区原始：`out/lite_screenshot.png`、`out/lite_screenshot_out_1080p.png`、`out/lite_screenshot_out_v2.png`

## 流程与结果
1. 截图原图 1920×1080（6,216,292 B），LANCZOS 缩到 960×540，RGBA float32/255、alpha=1，转 float16 小端 → 4,147,200 B。
2. 推送 `/data/local/tmp/fsr4_npu/lite_screenshot_960x540.rgba16f`，root shell（`u:r:ksu:s0`）运行：
   `./fsr412_lite_pipeline --data data --weights lite_weights.bin --in lite_screenshot_960x540.rgba16f --out fo_shot --frames 1`
   - 输出：`frame 0: total=48.0 ms (wait_pre=12.2 xtr=4.4 npu=26.9 [launch=14.9 glue=12.1] postsub=3.8) x0sum=4103640 outsum=-25887503`。
3. 回读 `out.rgba16f` → PNG：1920×1080，min 0.0 / max 1.0 / mean 0.3182；`read_image` 目视确认画面是清晰正常的平板桌面（无通道交换、无黑边/错位）。
4. 用 `sdk/device/run_lite_on_image.sh` 复跑 1 帧：`total=51.9 ms`（`wait_pre=18.5 npu=25.2 post=3.9`，`x0sum=4103640 outsum=-25887503`），生成 PNG md5 与首次完全一致（`81cca8abee226c46e32648a94319f6e1`），说明该单帧路径可重复。

## 说明 / 限制
- 输入按显示空间（sRGB 8-bit）归一化直接送入管线，未做线性化；FSR 4.1.2 Lite 预通道/网络在该输入下输出目视正常。
- `--in` 对应的管线参数名沿用旧名 `--in`（工作区脚本里是 `--in` 还是 `--input` 见 `fsr412_lite_pipeline --help`/源码；本轮实际使用 `--in`）。
- 设备侧 NPU 以 root shell 运行（`u:r:ksu:s0`）；SELinux 策略 `vendor_sepolicy.cil` 中 `/dev/hpc-cdev`（`npu_device`）仅允许 platform_app/priv_app/system_server/minetd 等域，**untrusted_app 与 shell 域不可用** → 普通 App 进程内无法直接调用 O3 NPU；DroidDeck 层 `fsr412_lite.c` 的 NPU 路径为 QNN/FastRPC（`fsr4_qnn.h`）专有实现，改为 xnnl 需重写其 NPU 后端。
- 本演示不修改系统分区；只通过 adb 推送文件到 `/data/local/tmp/fsr4_npu` 并在 root shell 运行。
