#!/bin/sh
# Run a command while holding the O3 NPU at 1530 MHz (max), then let it fall back.
# Usage: tools/npu/run_npu_1530.sh <command...>
# The frequency is held only while fd 9 to /dev/npu_freq_qos_min stays open.
# (4-byte little-endian 1530000000 = 0x5B31F280.)
if [ "$#" -eq 0 ]; then echo "usage: $0 <command...>" >&2; exit 2; fi
exec 9>/dev/npu_freq_qos_min
printf '\x80\xf2\x31\x5b' >&9
"$@"
rc=$?
exec 9>&-
exit $rc
