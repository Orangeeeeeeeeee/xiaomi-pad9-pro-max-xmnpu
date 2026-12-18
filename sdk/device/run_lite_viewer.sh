#!/usr/bin/env bash
# Live viewer demo for FSR 4.1.2 Lite on O3 NPU (fullscreen on the tablet display).
# Flow: PNG -> 960x540 RGBA16F -> fsr412_lite_pipeline (Vulkan pre + O3 NPU + Vulkan K1/K2)
#       -> /data/user/0/com.dsh.fsr4lite/files/live/frame.rgba8 -> viewer APK (NativeActivity).
# Root is required on the device for /dev/hpc-cdev (NPU); no system partition is modified.
# Usage: run_lite_viewer.sh <input.png> [frames] [adb_serial]
# Env: ADB (default adb), LITE_PYTHON (default python3, needs numpy + pillow).
set -euo pipefail
IN_PNG="${1:?usage: run_lite_viewer.sh <input.png> [frames] [adb_serial]}"
FRAMES="${2:-300}"
SERIAL="${3:-192.168.233.158:5555}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${LITE_PYTHON:-python3}"
ADB="${ADB:-adb}"
DEV=/data/local/tmp/fsr4_npu
APK="$HERE/../npu/fsr412_lite/viewer/fsr4lite-viewer.apk"
APP=com.dsh.fsr4lite
FILES=/data/user/0/$APP/files/live
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

"$PY" "$HERE/../npu/fsr412_lite/lite_rgba16f.py" to-f16 "$IN_PNG" "$TMP/in.rgba16f" 960 540
"$ADB" -s "$SERIAL" shell "mkdir -p $DEV/frames && rm -f $DEV/frames/*.rgba16f"
"$ADB" -s "$SERIAL" push "$TMP/in.rgba16f" "$DEV/frames/f00000.rgba16f" >/dev/null
"$ADB" -s "$SERIAL" install -r "$APK" 2>&1 | tail -1
"$ADB" -s "$SERIAL" shell "input keyevent 224 >/dev/null 2>&1 || true; am start -n $APP/android.app.NativeActivity >/dev/null; sleep 1; mkdir -p $FILES; chmod 777 $FILES"
"$ADB" -s "$SERIAL" shell "cd $DEV && (env LD_LIBRARY_PATH=.:/vendor/lib64:/system/lib64 nohup ./fsr412_lite_pipeline --data data --weights lite_weights.bin --in-dir frames --out fo_live --frames $FRAMES --live $FILES/frame.rgba8 > /data/local/tmp/pl_viewer.log 2>&1 &); echo pipeline_started"
sleep 2
"$ADB" -s "$SERIAL" shell "logcat -d -s fsr4lite | tail -3; tail -2 /data/local/tmp/pl_viewer.log"
