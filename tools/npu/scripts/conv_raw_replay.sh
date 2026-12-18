#!/system/bin/sh
cd /data/local/tmp/fsr4_npu/xmnpu
export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64
run() {
  name=$1; shift
  echo "=== raw_$name"
  timeout 30 ./xmnpu_conv_raw "$@" --out raw_$name.bin > /tmp/r_$name.out 2>&1
  echo "rc=$?"
  grep -E 'patched VA|AddKernelNode|Instantiate|LaunchGraph|RESULT|error' /tmp/r_$name.out
}
ELF=conv_16x16_c16_oc16_3x3_f16.elf
run f16_1x1_p0 --elf $ELF --tpl tpl_f16_1x1_p0.tpl --gen-probe1 16,16,16,16,1,1,0,1,f16
run f16_1x1_p1 --elf $ELF --tpl tpl_f16_1x1_p1.tpl --gen-probe1 16,16,16,16,1,1,1,1,f16
run f16_3x3_p1_h8w16 --elf $ELF --tpl tpl_f16_3x3_p1_h8w16.tpl --gen-probe1 8,16,16,16,3,3,1,1,f16
run f16_3x3_p1_oc8 --elf $ELF --tpl tpl_f16_3x3_p1_oc8.tpl --gen-probe1 16,16,16,8,3,3,1,1,f16
run i8_1x1_p0 --elf $ELF --tpl tpl_i8_1x1_p0.tpl --gen-probe1 16,16,16,16,1,1,0,1,i8 --w-file wdst_i8_1x1_p0.bin --sdp-file sdp_i8_1x1_p0.bin
run i8_3x3_p1_h8w16 --elf $ELF --tpl tpl_i8_3x3_p1_h8w16.tpl --gen-probe1 8,16,16,16,3,3,1,1,i8 --w-file wdst_i8_3x3_p1_h8w16.bin --sdp-file sdp_i8_3x3_p1_h8w16.bin
run i8_3x3_p1_oc32 --elf $ELF --tpl tpl_i8_3x3_p1_oc32.tpl --gen-probe1 16,16,16,32,3,3,1,1,i8 --w-file wdst_i8_3x3_p1_oc32.bin --sdp-file sdp_i8_3x3_p1_oc32.bin
run i8_3x3_p1_pertensor --elf $ELF --tpl tpl_i8_3x3_p1_pertensor.tpl --gen-probe1 16,16,16,16,3,3,1,1,i8 --w-file wdst_i8_3x3_p1_pertensor.bin --sdp-file sdp_i8_3x3_p1_pertensor.bin
