#!/bin/bash
# Push and run the FSR4 FSR4 graph on a connected Xiaomi Pad 9 Pro Max (玄戒 O3 / Mali-G2-Ultra NX).
#
# Verified on hardware 2026-12-16 (Android 17/API 37, 16 KB page, root shell; 320x240 and 1080p
# device outputs were bit-identical to host Arm-ML emulation outputs).
#
# Prerequisites:
#   * adb access to the tablet: either USB (device listed in `adb devices`) or, if the tablet is
#     plugged into another machine (e.g. a Mac), run `adb tcpip 5555` there and
#     `adb connect <tablet-ip>:5555` here. If multiple devices are listed, pass SERIAL.
#   * SRC directory containing:
#       scenario-runner         (sdk/nx/build-android/scenario-runner)
#       libscenario_runner_jni.so (sdk/nx/build-android/libscenario_runner_jni.so)
#       NHWC_inputs.npy         (device/make_input.py output, or a real (1,H,W,8) fp16 input)
#       scenario.json           (device/make_scenario.py output)
#       fsr4_1080p.vgf or fsr4_320x240.vgf (default; or pass VGF as 3rd argument)
#
# Usage: run_on_device.sh <SRC_DIR> [SERIAL] [VGF_FILE]
#   SERIAL may be "-" to use adb's default device selection.
set -euo pipefail
SRC="${1:?usage: run_on_device.sh <SRC_DIR> [SERIAL] [VGF_FILE]}"
SERIAL="${2:--}"
VGF="${3:-$SRC/fsr4_1080p.vgf}"
if [ ! -f "$VGF" ] && [ -f "$SRC/fsr4_320x240.vgf" ]; then VGF="$SRC/fsr4_320x240.vgf"; fi
[ -f "$VGF" ] || { echo "VGF not found (pass it as 3rd arg): $VGF" >&2; exit 1; }
bash -c 'command -v adb >/dev/null' || { echo "adb not found in PATH" >&2; exit 1; }

ADB=(adb)
if [ "$SERIAL" = "-" ]; then
  mapfile -t _serials < <(adb devices | awk 'NR>1 && $2=="device"{print $1}')
  if [ "${#_serials[@]}" -eq 1 ]; then
    SERIAL="${_serials[0]}"
  elif [ "${#_serials[@]}" -eq 0 ]; then
    echo "no adb devices found (check USB debugging or adb connect <ip>:5555)" >&2; exit 1
  else
    echo "multiple adb devices, pass SERIAL (one of: ${_serials[*]})" >&2; exit 1
  fi
fi
[ "$SERIAL" = "-" ] || ADB=(adb -s "$SERIAL")
echo "device: $SERIAL"
DEV=/data/local/tmp/fsr4

"${ADB[@]}" shell "mkdir -p $DEV/out"
"${ADB[@]}" push "$SRC/scenario-runner" "$DEV/scenario-runner"
"${ADB[@]}" push "$SRC/libscenario_runner_jni.so" "$DEV/libscenario_runner_jni.so" || true
"${ADB[@]}" push "$VGF" "$DEV/model.vgf"
"${ADB[@]}" push "$SRC/NHWC_inputs.npy" "$DEV/NHWC_inputs.npy"
# scenario.json "src" paths are resolved relative to the scenario file: rewrite graph src to model.vgf
# and the input tensor src to NHWC_inputs.npy (works for both absolute and relative paths in scenario.json)
python3 - "$SRC/scenario.json" /tmp/fsr4_scenario_device.json <<'PY'
import json, sys
scen = json.load(open(sys.argv[1]))
for r in scen.get("resources", []):
    if "graph" in r:
        r["graph"]["src"] = "model.vgf"
    if "tensor" in r and r["tensor"].get("uid") == "NHWC_inputs":
        r["tensor"]["src"] = "NHWC_inputs.npy"
json.dump(scen, open(sys.argv[2], "w"), indent=1)
PY
"${ADB[@]}" push /tmp/fsr4_scenario_device.json "$DEV/scenario.json"

echo "== running on device (Vulkan data graph via vendor Mali driver / VK_ARM_data_graph)"
"${ADB[@]}" shell "cd $DEV && chmod +x scenario-runner && \
  LD_LIBRARY_PATH=$DEV:/vendor/lib64:/system/lib64 ./scenario-runner --scenario scenario.json --output out"

"${ADB[@]}" pull "$DEV/out/__out.npy" "$SRC/device_out.npy"
echo "pulled __out.npy -> $SRC/device_out.npy"
echo "Compare with host/ref:  <sdk>/tools/mlvenv/bin/python -c \\"
echo "  'import numpy as np; a=np.load(\"$SRC/device_out.npy\"); b=np.load(\"<host_out>.npy\"); print(a.shape, b.shape, np.array_equal(a,b), np.abs(a.astype(np.float32)-b.astype(np.float32)).max())'"
