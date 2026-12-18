#!/system/bin/sh
# Run xnnl_conv_probe under conv_dump_shim for a matrix of configs.
# Usage: conv_matrix.sh <outdir>   (run on device, cwd /data/local/tmp/fsr4_npu/xmnpu)
OUT=${1:-/data/local/tmp/fsr4_npu/xmnpu/dump_matrix}
mkdir -p "$OUT"
export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64
export LD_PRELOAD=/data/local/tmp/fsr4_npu/xmnpu/libconvdump.so
I8E="PROBE_EPL_ARGS=2,1,0,0,1,1,1,0,1,1 PROBE_EP_XS_MODE=2 PROBE_REORDER=1 PROBE_EPLPARAMS=1 PROBE_EP_SET=1 PROBE_DUMP=1 PROBE_EP_CS=32"
I8T="PROBE_EPL_ARGS=1,1,0,0,1,1,1,0,1,1 PROBE_EP_XS_MODE=0 PROBE_REORDER=1 PROBE_EPLPARAMS=1 PROBE_EP_SET=1 PROBE_DUMP=1 PROBE_EP_CS=32"
F16E="PROBE_EPL_ARGS=2,1,0,0,1,1,1,0,1,1 PROBE_EPLPARAMS=1 PROBE_EP_SET=1 PROBE_EP_XS_MODE=2"
run() {
  name=$1; shift; e="$1"; shift; args="$1"
  echo "=== $name : $args" > "$OUT/$name.log"
  eval "env $e timeout 30 ./xnnl_conv_probe $args --iters 1" >> "$OUT/$name.log" 2>&1
  echo "RC=$?" >> "$OUT/$name.log"
}
B="--h 16 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --stride 1 --pad 1 --group 1"
run f16_3x3_p1 "" "$B --dtype f16"
run f16_3x3_p0 "" "--h 16 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --pad 0 --dtype f16"
run f16_3x3_p2 "" "--h 16 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --pad 2 --dtype f16"
run f16_3x3_s2_p1 "" "--h 16 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --stride 2 --pad 1 --dtype f16"
run f16_5x5_p2 "" "--h 16 --w 16 --c 16 --oc 16 --kh 5 --kw 5 --pad 2 --dtype f16"
run f16_2x2_p0 "" "--h 16 --w 16 --c 16 --oc 16 --kh 2 --kw 2 --pad 0 --dtype f16"
run f16_1x1_p1 "" "--h 16 --w 16 --c 16 --oc 16 --kh 1 --kw 1 --pad 1 --dtype f16"
run f16_1x1_p0 "" "--h 16 --w 16 --c 16 --oc 16 --kh 1 --kw 1 --pad 0 --dtype f16"
run f16_3x3_p1_h8w16 "" "--h 8 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --pad 1 --dtype f16"
run f16_3x3_p1_h16w8 "" "--h 16 --w 8 --c 16 --oc 16 --kh 3 --kw 3 --pad 1 --dtype f16"
run f16_3x3_p1_oc8 "" "--h 16 --w 16 --c 16 --oc 8 --kh 3 --kw 3 --pad 1 --dtype f16"
run f16_1x1_p0_oc8 "" "--h 16 --w 16 --c 16 --oc 8 --kh 1 --kw 1 --pad 0 --dtype f16"
run f16_3x3_p1_d2p2 "" "--h 16 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --pad 2 --dilation 2 --dtype f16"
run f16_3x3_p1_padval3 "" "--h 16 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --pad 1 --padval 3 --dtype f16"
run f16_3x3_p1_group2 "" "--h 16 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --pad 1 --group 2 --dtype f16"
run i8_3x3_p1 "$I8E" "$B --dtype i8"
run i8_3x3_p1_oc32 "$I8E" "--h 16 --w 16 --c 16 --oc 32 --kh 3 --kw 3 --pad 1 --dtype i8"
run i8_1x1_p0 "$I8E" "--h 16 --w 16 --c 16 --oc 16 --kh 1 --kw 1 --pad 0 --dtype i8"
run i8_3x3_p1_h8w16 "$I8E" "--h 8 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --pad 1 --dtype i8"
run i8_3x3_p1_pertensor "$I8T" "$B --dtype i8"
run f16_3x3_p1_epl "$F16E" "$B --dtype f16"
