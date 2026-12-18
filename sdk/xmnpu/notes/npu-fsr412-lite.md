# FSR 4.1.2 Lite 神经网络在玄戒 O3 NPU 上的实现（xnnl conv 路线）

更新时间：2026-12-16 12:12（真机 192.168.233.158:5555，Android 17 / OS4.0.21.0，uid=0 context u:r:ksu:s0）

## 结论

FSR 4.1.2 Lite 的 15 个量化卷积（3 个 block / 960×540×16 int8 输入）已经**全部在玄戒 O3 NPU 上执行**，
并且**全分辨率 960×540 端到端输出与逐位 RNE 参考 `tools/npu/lite_ref.py` 逐位一致**（8,294,400 元素 ndiff=0，sum=-76,764,755）。
本次验证只覆盖神经网络部分（DroidDeck `fsr412_lite` 的 NPU 图），Lite 的 GPU 侧 pre/post（prepass 0000.spv 生成输入、
K1 0009.spv / K2 0013.spv 后处理）尚未迁移到 NPU/CPU。

## 真机验证数据

| 尺寸 (H×W) | 输入 | NPU 总耗时 | 与参考比较 |
|---|---|---|---|
| 8×12 seed1 | 1,536 B | 24.6 ms | 22 个中间/最终量全 ndiff=0 |
| 16×16 seed2 | 4,096 B | 25.1–26 ms | ndiff=0 / 4096 |
| 64×40 seed0 | 40,960 B | 26.0 ms | ndiff=0 / 40960，sum=-545002 |
| 540×960 seed0 amp=24 | 8,294,400 B | 342.3 ms | ndiff=0 / 8,294,400，sum=-76764755 |

540×960 逐层耗时（ms）：l1_c3 4.14、l1_e 3.85、l1_f 3.20、l1_d_lo 2.49、l1_d_hi 2.26、l2_c3 1.56、l2_e 2.52、
l2_f_lo 2.47、l2_f_hi 2.08、l3_c3 1.64、l3_e 1.96、l3_f_lo 2.17、l3_f_hi 2.68、l3_up_lo 2.03、l3_up_hi 1.91。
卷积合计约 38 ms；其余约 300 ms 是每层 host 侧 memcpy（33 MB 级缓冲的 in 上传 / out 回读）与 CPU 胶水（relu/add/concat/d2s），待优化。

## 关键发现：xnnl conv 形状约束与补零 padding

O3 的 xnnl conv kernel（`convSplitHW`）对某些 H/W 组合在校验阶段报
`E/[XNNL]: [conv.cpp:242]:currently dont support handle residue! oupBlkResidueH_:N` 并返回 status=2。
实测 H=270（270×480 的 3×3 conv，C=16/OC=16）失败，H=272 通过；1×1 conv 在 270×480 对 OC≥32 或 IC=32/64 通过，
16→16/16→32 在 270 时失败但 540 时通过。规律未完全解出（与分块 tiling 的 output-block 高度 residue 有关，推测）。

**通用 workaround（已实现于 `run_conv`）**：在 reorder_size 校验前对输入底部/右侧补零（Hp = H+dh, Wp = W+dw，dh,dw=0..16 递增搜索），
取第一个校验通过（status=0）的尺寸；输入底部补零行、右侧补零列；卷积后再裁剪回原尺寸。
因其 pad=1 零填充、补的也是零，裁剪后的输出与原始尺寸卷积数学一致。实测 `l2_c3`/`l3_c3` 由 270×480 补到 272×480 后执行，
全分辨率结果与参考逐位一致（验证了 padding 的正确性）。
注意事项：`xnnlSetTensorDescriptor` 不复制 dims 数组（只存指针），dim 数组必须活到图创建之后；补形状试探时必须每次销毁再建描述符。

## 实现清单

- `tools/npu/lite_ref.py`：FSR 4.1.2 Lite 的严格整数参考（15 conv + relu/add/concat + depth_to_space2），
  depth_to_space2 按权重打包脚本 `0007.comp` 的 `(dy*2+dx)*16+oc` 规则（`reshape(H,W,2,2,16)`）修正。CLI `--h --w --seed --amp --in --out`。
- `tools/npu/export_lite_weights.py`：从 `artifacts/mac/fsr412_layer/scripts/pack_fsr412_lite_weights.py` 的 `load_all_weights` 导出
  `out/lite_weights.bin`（22655 B，magic `LITEW1` + 15 条：name/oc/ic/kh/kw/shift/stride/pad + 权重 OIHW + int32 bias）。
- `tools/npu/src/fsr412_lite_npu.cpp`（~580 行，NDK r27c 编译）：dlopen libxnumd/libxnnl；每层 `xnnlConvCreateGraph`：
  `set_conv_desc(cd,4,{KH,KW},{P,P,P,P},{S,S},{1,1},1,0,0,0)`、tensor NHWC(2)/INT8(4)/DDR(0)（in `{1,H,W,IC}`、w `{OC,KH,KW,IC}`、out `{1,OH,OW,OC}`）、
  in per-tensor scale=1、w per-channel scale=2^-shift、out per-tensor scale=1、epilogue `ea={2,2,0,0,1,1,1,0,1,1}`、
  `xs[oc]=2^-shift, xb[oc]=bias*2^-shift, ews=1, ewb=0, acts=1, cs=1, cb=0`；`conv_reorder_size`/`conv_reorder` 生成权重与 SDP 数据后上传；
  `midaSubgraphCreate` → `conv_create(handle,sub,l2b=0x100000,cd,di,in_va,dw,w_va,epl,sdp_va,dout,out_va)` → `sub_instantiate` → launch/sync。
  CPU 胶水：relu、add（RNE 缩放相加）、concat、depth_to_space2。
- 运行（真机 root）：`adb -s 192.168.233.158:5555 shell` 后
  `cd /data/local/tmp/fsr4_npu && LD_LIBRARY_PATH=.:/vendor/lib64:/system/lib64 ./fsr412_lite_npu --h 540 --w 960 --input lite_in_540x960.bin --weights lite_weights.bin --output out.bin`
- 参考对比：`tools/mlvenv/bin/python3 tools/npu/compare_lite.py --h H --w W`（需要 dump 目录）。

## 待办（下一步）

1. **pre/post**：读 `artifacts/mac/fsr412_layer/fsr412_lite.c` 的 GPU-only 路径和 `0000.spv`/`0009.spv`/`0013.spv` 语义，
   以及 `lite_npu_pack/unpack`，确定 NPU 图的输入 x0 如何由当前帧+历史+运动矢量生成、NPU 输出如何变成最终 RGB；
   评估 pre/post 放 CPU、NPU 或 Mali 计算着色器（用户：能用 NPU 的尽量 NPU，特殊部分 CPU/GPU 选高效）。
2. 性能：去掉每层 host memcpy（在 cpu-mapped 设备缓冲上直接读写 + cache 同步），预期 342 ms 可降到 ~60 ms 内。
3. 打包到 `sdk/npu/` 与文档/时间线更新。

## 运行环境关键点（复现用）

- 设备：`adb -s 192.168.233.158:5555`（adb over TCP，Shell 需 root: `su -c` 或已授权 adb root → uid=0 u:r:ksu:s0）。
- 设备库路径：`/vendor/lib64`（libxnumd.so、libxnnl.so、libGAL.so 等）+ 从 `/vendor/lib64` 拷到 `/data/local/tmp/fsr4_npu` 的
  `libNNVXCBinary.so`（94.7 MB）、`libOvx12VXCBinary.so`（12 MB）（原为 0600 root-only，adb shell 读不到）与 `libtim-vx.so`、NDK `libc++_shared.so`。
- 约束：绝不动系统分区（m02349），所有 su 命令须有依据。
