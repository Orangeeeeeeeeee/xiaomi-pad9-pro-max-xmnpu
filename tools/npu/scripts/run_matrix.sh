#!/bin/sh
# host side: push matrix script + run under device lock, then pull results
ADB="/usr/bin/adb -s 192.168.233.158:5555"
DEV=/data/local/tmp/fsr4_npu/xmnpu
$ADB push tools/npu/scripts/conv_matrix.sh $DEV/conv_matrix.sh >/dev/null
$ADB shell 'su -c "chmod 755 /data/local/tmp/fsr4_npu/xmnpu/conv_matrix.sh; ({ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu; sh conv_matrix.sh /data/local/tmp/fsr4_npu/xmnpu/dump_matrix; } 0< /data/local/tmp/fsr4_npu/.devlock)"'
$ADB shell 'su -c "tar -C /data/local/tmp/fsr4_npu/xmnpu -cf - dump_matrix" ' | tar -C artifacts/xmnpu/conv_raw -xf -
