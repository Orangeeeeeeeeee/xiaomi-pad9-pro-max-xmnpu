#!/usr/bin/env bash
# Host-side one-shot image upscale demo for FSR 4.1.2 Lite
# (Vulkan pre 0000 -> O3 NPU 15 conv -> Vulkan K1/K2 in fsr412_lite_pipeline).
# Requires: python3 + numpy + pillow (LITE_PYTHON), adb; device already provisioned
# with `sdk/device/install_fsr412_lite.sh`.
# Usage: run_lite_on_image.sh <input.png> [output.png] [frames] [adb_serial]
set -euo pipefail
IN_PNG="$1"
OUT_PNG="${2:-out_lite.png}"
FRAMES="${3:-1}"
SERIAL="${4:-192.168.233.158:5555}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${LITE_PYTHON:-python3}"
ADB="${ADB:-adb}"
DEV=/data/local/tmp/fsr4_npu
CONV="$HERE/../npu/fsr412_lite/lite_rgba16f.py"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
"$PY" "$CONV" to-f16 "$IN_PNG" "$TMP/in.rgba16f" 960 540
"$ADB" -s "$SERIAL" push "$TMP/in.rgba16f" "$DEV/in_image.rgba16f" >/dev/null
"$ADB" -s "$SERIAL" shell "cd $DEV && export LD_LIBRARY_PATH=.:/vendor/lib64:/system/lib64 && mkdir -p fo_image && ./fsr412_lite_pipeline --data data --weights lite_weights.bin --in in_image.rgba16f --out fo_image --frames $FRAMES 2>&1 | tail -2"
"$ADB" -s "$SERIAL" pull "$DEV/fo_image/out.rgba16f" "$TMP/out.rgba16f" >/dev/null
"$PY" "$CONV" to-png "$TMP/out.rgba16f" "$OUT_PNG" 1920 1080
echo "written $OUT_PNG"
