#!/bin/bash
# Build fsr4_timvx_run (aarch64 bionic, NDK r27c): loads a precompiled FSR4
# VPMN NBG through TIM-VX's NBG op and executes it on the VIP9000 NPU.
# Workspace layout required: tools/npu/build/timvx-install, tools/npu/vivsdk,
# tools/npu/src/{fsr4_timvx_run.cc,prop_shim.cc}; NDK r27c under tools/android-ndk-r27c.
set -euo pipefail
cd "$(dirname "$0")/../.."
CXX=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++
$CXX -std=c++17 -O2 -rdynamic \
  -I tools/npu/build/timvx-install/include \
  tools/npu/src/fsr4_timvx_run.cc tools/npu/src/prop_shim.cc \
  -L tools/npu/build/timvx-install/lib -ltim-vx \
  -L tools/npu/vivsdk/lib -lGAL \
  -Wl,-rpath,/vendor/lib64:/system/lib64 \
  -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined \
  -o tools/npu/build/fsr4_timvx_run
ls -la tools/npu/build/fsr4_timvx_run
