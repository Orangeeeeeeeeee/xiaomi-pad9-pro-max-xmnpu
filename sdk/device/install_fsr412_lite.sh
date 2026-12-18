#!/bin/sh
# 安装并验证 FSR 4.1.2 Lite 端到端流水线（Vulkan pre -> O3 NPU 15 conv -> Vulkan K1/K2）。
# 用法: install_fsr412_lite.sh [adb serial] [frames]
# 前置：平板已开启 USB/无线调试（本机默认 serial 192.168.233.158:5555），并已授予 shell root（KernelSU）。
set -e
ADB=${ADB:-adb}
SERIAL=${1:-192.168.233.158:5555}
FRAMES=${2:-2}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(cd "$HERE/../npu/fsr412_lite" && pwd)
DEV=/data/local/tmp/fsr4_npu
echo "[*] pushing Lite runtime to $SERIAL:$DEV"
$ADB -s "$SERIAL" shell "mkdir -p $DEV/data"
$ADB -s "$SERIAL" push "$SRC/fsr412_lite_pipeline" "$SRC/fsr412_lite_frameloop" "$SRC/fsr412_lite_npu_opt" "$SRC/lite_weights.bin" "$SRC/lite_in_960x540.rgba16f" "$DEV/" >/dev/null
$ADB -s "$SERIAL" push "$SRC/data/0000.spv" "$SRC/data/0009.spv" "$SRC/data/0013.spv" "$SRC/data/weights.bin" "$DEV/data/" >/dev/null
$ADB -s "$SERIAL" shell "cd $DEV && chmod 755 fsr412_lite_pipeline fsr412_lite_frameloop fsr412_lite_npu_opt && mkdir -p out_install && export LD_LIBRARY_PATH=.:/vendor/lib64:/system/lib64 && ./fsr412_lite_pipeline --data data --weights lite_weights.bin --in lite_in_960x540.rgba16f --out out_install --frames $FRAMES 2>&1 | tail -4 && echo -n 'out.rgba16f md5=' && md5sum out_install/out.rgba16f | cut -c1-32"
echo "[OK] 期望 md5 ed6a2ac66fb35b3319f172ad29075ec3"
