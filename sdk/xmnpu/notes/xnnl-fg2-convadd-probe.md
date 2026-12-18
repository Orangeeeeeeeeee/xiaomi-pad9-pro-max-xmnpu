# 1x1 int8 conv as ADD_SHIFT — 真机对拍、VA 偏移视图与 crop/pad 评估

日期：2026-12-16
探针：`tools/npu/src/xnnl_fg2_convadd_probe.cpp`（输出可执行 `tools/npu/out/xnnl_fg2_convadd_probe`）
设备运行路径：`/data/local/tmp/fsr4_npu/fg2/`
编译：
```
tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
  -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
  -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
  tools/npu/src/xnnl_fg2_convadd_probe.cpp -o tools/npu/out/xnnl_fg2_convadd_probe
adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_fg2_convadd_probe /data/local/tmp/fsr4_npu/fg2/
adb shell 'cd /data/local/tmp/fsr4_npu/fg2 && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 timeout 30 ./xnnl_fg2_convadd_probe <correct|timing|offset|all>'
```

## 1. 结论摘要

1. **1x1 int8 conv-add 逐位正确**：输入 `[1,H,W,32]`（`[..., :16]=a`，`[...,16:]=b`）NHWC int8，权重 OIHW `[OC=16][1][1][IC=32]` 块对角 `W[oc,oc]=wA, W[oc,16+oc]=wB`，bias=0，epilogue `xs=2^-eo`。输出 `[1,H,W,16]` NHWC int8 与 CPU `clamp_i8(RNE((a*wA+b*wB)/2^eo))` **完全逐字节一致（12/12 组 mismatches=0）**，含 ties（acc 奇数）、`-128/-127/127` 极端值、溢出饱和。已确认 `xnnlConvDataReorder` 接受逻辑 OIHW `[oc][1][1][ic]`，ic 0..15 对应 a 通道、16..31 对应 b 通道。
2. **H=270 直接失败，存储须补 2 行到 272**：`xnnlConvGetDataReorderSize` 对 H=270 返回 rc=2，logcat：`[conv.cpp:242]:currently dont support handle residue! oupBlkResidueH_:2 oupBlkResidueW_:0`。用 `Hp=272, Wp=480`（底部 2 行输入补 0，W=480、8x12、64x40 无需补）后输出前 270 行与 CPU 参考逐字节一致（kinds c0..c3 全 0 mismatch）。这比“仅 3×3 需要 pad”更严格：**1×1 conv 在 H=270 也需要 272 存储**（W=480 无 residue）。
3. **VA 偏移视图可用（16B 粒度起）**：输入指针 `buffer_va+off`（off=0,16,32,64,128,256,512,4096）、输出指针 `outbuf_va+off`（同前 + 40960(整块 stride，即 3-half 布局中间块) + 45056）全部 0 mismatch，且输出前后 sentinel（0x5A/0xA5）未被踩。未测试 1..8B 非 16B 对齐（硬件 TMA 一般要求 16B 对齐）。
4. **耗时**（1×1 ic32→oc16，launch+sync wall ms，iters=20，warmup=3，CU/PERF 两档）：

| shape (stored) | CU=2 PERF=2 avg / min | CU=1 PERF=0 avg / min |
|---|---|---|
| 8×12 | 0.454 / 0.438 | 0.492 / 0.448 |
| 64×40 | 0.533 / 0.471 | 0.596 / 0.488 |
| 270×480 (272×480) | 0.731 / 0.714 | 0.723 / 0.697 |

   计时含 `midaStreamLaunchSubgraphAsync` + `midaStreamSynchronize` 往返（单 op 子图，20 次均值）。
5. **int8 pad/crop 替代**：**int8 pad 不可行**（`xnnlPadCreateGraph` 校验器只允许 dtype ∈ {FLOAT,HALF}，int8 直接 rc=1，见 `notes/xnnl-ops-probe2.md` §5；pad.mida 也只含 padFloat/padHalf）。**int8 crop 未证实**：导出仅 `xnnlCropCreateKernel`(0x6155b4, 3376B, 15 参) + `xnnlGetCropKernelInfo`(0x615348, 620B)，`crop.mida` 有 `cropKernelInt8/-Folded`（13 raw 参：4×u64 + 9×u32），但 `xnnlCropCreateKernel` 需要 crop 参数结构体（校验日志 `crop == nullptr`、`queueId<16`、TMA tensor args），其结构/TMA 打包未解；库内无调用者 xref；30 分钟内未做真机尝试（避免挂死风险）。当前结论按“不可行/未证实”处理，不阻塞主方案。
   - 反汇编证据：`artifacts/xnnl/disasm/kn_crop_getinfo.txt`、`artifacts/xnnl/disasm/kn_crop_create.txt`；`0x6162e4` 校验字符串含 `crop == nullptr`、`(queueId < 0) || (queueId > 15)`、`handle->discreteModules.empty()`；crop 参数结构未解，待后续专门逆向。

## 2. 关键实现细节（已踩坑）

- **xnnl descriptor 只保存指针，不拷贝数组/标量**：`xnnlSetConvDescriptor`/`xnnlSetTensorDescriptor`/`xnnlSetEpilogueParams` 传的 dims/ksize/pad/stride/dilation/wscale/xs/xb/ews/ewb/acts/cs/cb 必须在 descriptor/node/subgraph 整个生命周期有效。探针最初用栈局部变量 → `xnnlConvCreateGraph` 返回 1；移入 `conv_ctx` 成员后修复。
- 固定配置（i8 epilogue）：
  `ea={2,2,0,0,1,1,1,0,1,1}`（xScaleMode=2 per-chn, xBiasMode=2 per-chn, ewScale=1, ewBias=1, actScale=1, cScale=1, cBias=1）；`di` perTensor scale=1.0f, `dw` perChn scale=2^-shift, `dout` perTensor scale=1.0f；`xs[16]=2^-shift, xb[16]=0, ews=1, ewb=0, acts=1, cs=1, cb=0`。
  `xnnlConvGetDataReorderSize` → weightSize=512, sdpSize=320（`sdp[0..7]=0`）；`wdst[0..7]`：c0 `0200000000000000`，c1/c2 `0100000000000000`，c3 `0000000100000000`（对应权重首元素排布）。
- 270x480 自动 padding 搜索：先试精确 HxW，失败则 H+dh（dh=1..16, W 不变）、再 W+dw、再两者；生成输入时 pad 行/列置 0，只比对有效 H×W 区域输出（有效区在 padded 输出中行 stride=Wp*16，逐行拷出）。
- 内存分配后 `midaMemoryCacheStart/End` 刷新（缓存修复）；读写 buffer 前后均 cache start/end。
- 设备并发：运行前 `ps -A | grep xnnl_fg2_rt` 检查；ops-graph 的 `xnnl_fg2_rt` 间歇运行，本轮 correctness/timing/offset 在无并发时完成。

## 3. 正确性结果（`correct` 模式，`CORRECTNESS TOTAL mismatches=0`，EXIT=0）

数据：xorshift 随机全范围 [-128,127]；像素 0 覆盖 16 组极端对（-128/-127/127 组合）、像素 1 覆盖 tie/边界对、像素 2 饱和角、像素 3 极值；参考函数 `ref_out` 用整数 RNE-half-even 除法 + clamp[-128,127]。

kinds：c0 = W[2,1], shift=1, xs=0.5（r/e0_lo/e0_hi）；c1 = W[1,1], shift=0（up_sum/out，a+b 饱和）；c2 = W[1,2], shift=1（RNE((a+2b)/2)）；c3 = 通道置换 W[oc,(oc+3)%16]=1, W[oc,16+(oc+5)%16]=1, shift=0（验证通道/OIHW 映射）。

| case | stored | n | mismatches | mismatches_px0_3 (extreme) | md5_out == md5_ref |
|---|---|---|---|---|---|
| c0_8x12 | 8×12 | 1536 | 0 | 0 | cc999fabb4a7352f6d184bcd5ed12523 |
| c0_64x40 | 64×40 | 40960 | 0 | 0 | 6a862ef6bf9f5eb5c4be535e9e819d7e |
| c0_270x480 | 272×480 (padded) | 2073600 | 0 | 0 | 93ef0c58d548df075ea7871484f06d2d |
| c1_8x12 | 8×12 | 1536 | 0 | 0 | 2ad22a1071661112bdaf0fb9abdf1319 |
| c1_64x40 | 64×40 | 40960 | 0 | 0 | 00ff13bf60962a7315945d368141fcfc |
| c1_270x480 | 272×480 (padded) | 2073600 | 0 | 0 | f2e3cdd102d25f88514ad7d0cbcc0023 |
| c2_8x12 | 8×12 | 1536 | 0 | 0 | 282a7294e83d06de1da124b2f2f38a30 |
| c2_64x40 | 64×40 | 40960 | 0 | 0 | be124b61158bb37f8e171f970d1f9c55 |
| c2_270x480 | 272×480 (padded) | 2073600 | 0 | 0 | 1a277ab67aaa8fb9022d3582e8fa4d4c |
| c3_8x12 | 8×12 | 1536 | 0 | 0 | 69b229a297a0cabe34faf2b2c29959e4 |
| c3_64x40 | 64×40 | 40960 | 0 | 0 | 8745080bd11b768a813f5fcd37d4c053 |
| c3_270x480 | 272×480 (padded) | 2073600 | 0 | 0 | 7278311dfa6452a9287ff0091fa21cdf |

（md5 对应有效 H×W 输出字节；完整输出保存于设备 `/data/local/tmp/fsr4_npu/fg2/correct.log`。）

## 4. VA 偏移结果（`offset` 模式，H=64 W=40 kind=0 i8，EXIT=0）

- 输入：单个大 buffer 写入 a|b 于 offset，conv 输入 VA=base+off；输出独立 buffer。
  `IN_OFFSET 0/16/32/64/128/256/512/4096 : mismatches=0 ok=1`（全部）。
- 输出：3 块 stride=40960B 的大 buffer；conv 输出 VA=base+off；检查有效区与前后 sentinel 0xA5。
  `OUT_OFFSET 0,16,32,64,128,256,512,4096,40960(stride 中间块),45056 : mismatches=0 pre_sentinel_ok=1 post_sentinel_ok=1`（全部）。

结论：xnnl conv 输入/输出均可用 VA+offset 做视图；偏移 16B 倍数全部正常，输出不会踩到区域外 sentinel。若需要更小对齐（<16B）需另测。

## 5. 复现命令与耗时日志

```
adb -s 192.168.233.158:5555 shell 'cd /data/local/tmp/fsr4_npu/fg2 && \
  LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64 \
  timeout 30 ./xnnl_fg2_convadd_probe correct'
# -> CORRECTNESS TOTAL mismatches=0 (EXIT=0)
adb ... timing   # 见上表 TIMING 行，mismatches=0
adb ... offset   # IN_OFFSET/OUT_OFFSET 全部 ok=1 / mismatches=0
```

## 6. 备注

- xnnl 日志走 logcat tag `[XNNL]`，不在 stdout；错误排查用 `adb logcat -d | grep XNNL`。
- H=270 的 1×1 也被拒的原因在 conv.cpp:242（输出 block residue 机制），存储 pad 到 Hp=272 是当前可行且逐位无损的办法；padded 行值在送下一层前需保持/置零（Gather+conv-add 链路中若相邻 tensor 一直用 padded 存储则只需在边界处理）。
- crop/pad 进一步工作：需要解码 `xnnlCropCreateKernel` 的 crop 参数结构体（或直接用 raw mida kernel-node 调 `cropKernelInt8` 13 个参数），本次未完成；int8 pad 确认无 xnnl 入口。
