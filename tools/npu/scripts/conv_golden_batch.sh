#!/system/bin/sh
cd /data/local/tmp/fsr4_npu/xmnpu
export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64
I8E="PROBE_EPL_ARGS=2,1,0,0,1,1,1,0,1,1 PROBE_EP_XS_MODE=2 PROBE_REORDER=1 PROBE_EPLPARAMS=1 PROBE_EP_SET=1 PROBE_DUMP=1 PROBE_EP_CS=32"
I8T="PROBE_EPL_ARGS=1,1,0,0,1,1,1,0,1,1 PROBE_EP_XS_MODE=0 PROBE_REORDER=1 PROBE_EPLPARAMS=1 PROBE_EP_SET=1 PROBE_DUMP=1 PROBE_EP_CS=32"
run() {
  name=$1; envs=$2; args=$3
  rm -f /data/local/tmp/fsr4_npu/wdst.bin /data/local/tmp/fsr4_npu/sdp.bin
  echo "=== $name"
  env $envs timeout 30 ./xnnl_conv_probe $args --iters 1 --out gold_$name.bin > /tmp/p_$name.out 2>&1
  echo "rc=$?"
  grep -E 'xnnlConvGetDataReorderSize|xnnlConvDataReorder|compare vs|cpu-ref|RESULT|wrote gold' /tmp/p_$name.out
  if [ -f /data/local/tmp/fsr4_npu/wdst.bin ]; then cp /data/local/tmp/fsr4_npu/wdst.bin wdst_$name.bin; cp /data/local/tmp/fsr4_npu/sdp.bin sdp_$name.bin; fi
}
run f16_1x1_p0 "" "--h 16 --w 16 --c 16 --oc 16 --kh 1 --kw 1 --pad 0 --dtype f16"
run f16_1x1_p1 "" "--h 16 --w 16 --c 16 --oc 16 --kh 1 --kw 1 --pad 1 --dtype f16"
run f16_3x3_p1_h8w16 "" "--h 8 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --pad 1 --dtype f16"
run f16_3x3_p1_oc8 "" "--h 16 --w 16 --c 16 --oc 8 --kh 3 --kw 3 --pad 1 --dtype f16"
run i8_1x1_p0 "$I8E" "--h 16 --w 16 --c 16 --oc 16 --kh 1 --kw 1 --pad 0 --dtype i8"
run i8_3x3_p1_h8w16 "$I8E" "--h 8 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --pad 1 --dtype i8"
run i8_3x3_p1_oc32 "$I8E" "--h 16 --w 16 --c 16 --oc 32 --kh 3 --kw 3 --pad 1 --dtype i8"
run i8_3x3_p1_pertensor "$I8T" "--h 16 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --pad 1 --dtype i8"
