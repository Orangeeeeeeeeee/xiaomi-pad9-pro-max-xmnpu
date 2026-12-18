# xnnl fg2 真机语义/基准结果（Gather 大规模 / Gather HALF / Pad HALF / Quantize HALF→INT8 / Quantize·Activation 大尺寸与重复 launch）

日期：2026-12-16；设备 `adb -s 192.168.233.158:5555`（小米 Pad / 玄戒 O3，Android，adb root）；
探针源码 `tools/npu/src/xnnl_fg_semantics_probe.cpp`，二进制 `tools/npu/out/xnnl_fg_semantics_probe`
（设备 `/data/local/tmp/fsr4_npu/fg/xnnl_fg_semantics_probe`）。
运行环境：`LD_LIBRARY_PATH=/vendor/lib64:/system/lib64`（库直接取 `/vendor/lib64/libxnumd.so` + `libxnnl.so`；
`/data/local/tmp/fsr4_npu/lib` 已不存在）。运行前确认无其它 NPU 进程（`ps -A | grep -iE "mida|xnnl|probe"` 为空），
MemAvailable ~4.4GB。全部命令外层 `timeout 30`。

编译（复用 fg-semantics 探针，新增子命令）：

```
tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
  -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
  -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
  -o tools/npu/out/xnnl_fg_semantics_probe tools/npu/src/xnnl_fg_semantics_probe.cpp
adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_fg_semantics_probe /data/local/tmp/fsr4_npu/fg/
```

时间口径：`launch+sync ms` = `midaStreamLaunchAsync` 后立即 `midaStreamSync`（一次 subgraph launch，含固定开销；
每次 warm 后循环 iters 次，报告 avg/min）。`CU/PERF` = `midaLaunchConfig{cu_num,performance_level}`，
其余固定 `ddr_ratio=1.0f, fw_timeout=10000ms`。`instantiate` 是 `midaSubgraphInstantiate` 耗时（0.15–0.28ms）。
`run_sub`/`qbig`/`chainq`/`padhalf` 的单次 run 用默认 `CU=1 PERF=0`。

本探针新增/相关子命令（`xnnl_fg_semantics_probe <cmd>`）：
`ac1 ac2 ac3 ac4 bchunk`（分块 Gather 基准/校验）、`gchunk gdiag gbscan3 gb1 gb0 gb64 gboff ghalf`（Gather 诊断/阈值）、
`padhalf qbig chainq`（C/D/fg2）、`qa qb1 qb2 qb3 qb4`（Quantize 大尺寸）、
`legacy act2_4x4 act2_512 act2_loop act2_buf1st act2_both actseq1..5 actseqbig repeat act512 act4x4 act16k act64k act128 act136 act272_240 act272_480`
（Activation 行为/重复 launch 诊断）。

---

## A. Gather（int8 大规模，axis=0）

调用：`xnnlGatherCreateGraph(h, sub, axis=0, inDesc, inPtr, indicesDesc, indicesPtr, outDesc, outPtr)`（9 参，in/out first）。
rank2 `LAYOUT_LINEAR`：data `{rows, cols}` int8、indices `{K}` int32 `LAYOUT_LINEAR`、out `{K, cols}` int8，axis=0；
行宽 `rowbytes=cols`。逐行验证 = `out[r] == data[idx[r]]`，外加输出尾部 512B canary(0xCD) 检查与整块 MD5。

### A0. **内核缺陷：单节点 Gather 当 `K > 65536` 时输出行号按 65536 回绕覆盖**

- 单节点 indices 数 `K > 65536`：第 i 个结果被写到 `out[i mod 65536]`（输出行号 16 位回绕），
  `out` 第 65536 行及之后**永远不写**（保持原字节/0xCD）。等价结果：最终 `out[r] = data[idx[last block]]`，
  且最后一个 65536 块之前的块被覆盖。实测（唯一可区分行编码确认）：
  - `K=65538, rows=65538, cols=16`（iota）：`out[0..1]=data[65536..65537]`，`out[2..65535]` 正确，`out[65536..]=未写`；
  - `K=100000, cols=16`：`out[0..34463]=data[65536..99999]`，`out[34464..65535]` 正确，`out[65536..]=未写`（match_rows=31072→`65536+34464-?` 实测 match_rows=31072=65536-34464）；
  - `K=200000`：match_rows=0/200000（65536 行全被最后块覆盖）；`cols=4, K=100000` 同样：match_rows=32768=65536-32768；
  - 与行宽/类型无关：int8 cols=4/16/64、half cols=16 都有同样阈值。
- `K ≤ 65536` 时正确性不受影响：data 行数 >65536 正常（`rows=131072, K=65536`；`rows=130560 half, K=65536`；
  索引值可用到 131071），也正确支持 `rows=65537, K=65536` 等。
- 解释：kernel 内层把输出行号/计数值按 `65536`（2^16）回绕（同一 out 基址环形写），不是 indices 数量容量，
  也不是数据元素总数限制（cols=64 rows=K=16400 正常）。
- K=65537 且 `idx[65536]=65536 ≥ rows(65536)` 越界时，row0 呈现未写（越界索引行为未定义，勿依赖）。

### A1. Workaround（已验证）：同一 subgraph 拆多个 `K_c ≤ 65536` 的 Gather 节点

- 每个 chunk 一个 Gather 节点：同 dataDesc/data；`indicesDesc_c` 指向 `ind_va + 累计*4`、dims `{K_c}`（rank1 int32 LINEAR）；
  `outDesc_c` dims `{K_c, cols}`、out 指针 `out_va + 累计行 * rowbytes`。同 subgraph 内节点按序累加写出整个 out。
- **输出指针偏移对齐**（行宽 16B）：偏移 `16/32/48/64/128` 字节（行偏移 1/2/3/4/8，含非 64B 对齐）全部可用：
  rc=0 launch_rc=0，写入值正确，其余字节 canary 未被碰（`[chunk_align] off=16/32/48/64/128 aligned=1 vals_ok=1 rest_canary=1`）。
  ⇒ 按行累计偏移即可（无需 64B 对齐 padding）。
- 最小验证：131072×16B 用 2 个 `K=65536` 节点（第二个 out 偏移 1MB）→ match=131072/131072、md5 与 data 一致、
  ins=0.145ms、launch(CU2/P2)=2.148ms。
- 索引 buffer 偏移 `65536*4=262144B` 也正常；不同 chunk 的 indices 可以任意（交错/乱序均可）。

### A2. Lead 的 A①–④ 分块版实测（每项结果 100% 逐位一致，canary_ok=1；两个配置各测）

格式：`CU/PERF 配置：warm / avg / min (iters)`，单位 ms（launch+sync）。instantiate 均 ≤0.21ms。

| 用例 | 规模 | 节点数/chunk | CU=2,PERF=2 | CU=1,PERF=0 | match | md5_out = md5_exp |
|---|---|---|---|---|---|---|
| A① level0 concat | rows=1,044,480 (2×522240), cols=16B, K=1,044,480, idx交错 `[0,N,1,N+1,…]` N=522240, data/out **15.94MiB**（16.7MB 十进制） | 16（15×65536 + 61440） | warm 11.658 / avg 11.286 / min 10.841 (it=3) | warm 28.059 / avg 28.436 / min 27.758 (it=3) | 1,044,480/1,044,480 | `b6ce92ae13a434e78b021937d82c8df0`（md5_data `c58f4654431aacc06f339408f1bbe2ec`） |
| A② level1 | rows=261,120, cols=16B, K=261,120, idx交错 N=130560, data/out 3.98MiB | 4（3×65536 + 64512） | warm 3.720 / avg 3.477 / min 3.220 (it=5) | warm 7.727 / avg 7.622 / min 7.385 (it=5) | 261,120/261,120 | `7a973d96dc1dc7f9a82596c541ee6d61`（md5_data `69866b3944651fe2676fabf541653958`） |
| A③ 64B 行宽 | rows=261,120, cols=64B, K=261,120, idx交错 N=130560, data/out 15.94MiB | 4 | warm 4.995 / avg 4.870 / min 4.645 (it=3) | warm 12.932 / avg 13.521 / min 13.251 (it=3) | 261,120/261,120 | `f9c74febcc9faf8f66a946c07012e6be`（md5_data `45db06538373910ccdd2e200d9429884`） |
| A④ data 偏移 | 同 A①，data VA = `base_va + 2,088,960`（64B 对齐），分配 18.8MB；out 16.7MB（15.94MiB） | 16 | warm 11.287 / avg 11.018 / min 10.705 (it=3) | warm 28.278 / avg 28.061 / min 27.842 (it=3) | 1,044,480/1,044,480 | `b6ce92ae13a434e78b021937d82c8df0`（与 A① 相同 ✓） |

- 说明：A①–④ 单节点原版因 K>65536 必然错误（A0），上表为分块 workaround 后的正确结果与基准。
- A④ md5 与 A① 相同是因为 probe 的 md5_data 对基准数组计算；偏移下逐行对拍 match=1044480/1044480，
  证明 `inPtr = base_va + 2,088,960` 这种 64B 对齐偏移读取 OFFSET 正常（无需额外限制）。
- 分块节点都位于**同一个 subgraph**（一次 instantiate、一次 launch+sync）。

---

## B. Gather HALF（大规模 + 形状/内容）

- `dtype=HALF`、cols=16（32B/行）：data rows=130,560 × 32B = 3.98MiB（half C16 行视图 `{130560,16}`），
  indices `{129600}` int32 LINEAR = iota（0..129599），out `{129600,16}` HALF = 3.96MiB，axis=0，rank2 LINEAR。
- 单节点 K=129600 因 K>65536 失败（回绕；match_rows=1472/129600，输出与预期不符）。
- 分块 2 节点（65536 + 64064）：
  - gather_create rc=0；instantiate rc=0 0.208ms；
  - CU=2,PERF=2：warm 2.108 / avg 1.811 / min 1.706 ms（it=5）；
  - CU=1,PERF=0：warm 3.919 / avg 4.184 / min 3.864 ms（it=5）；
  - `match_rows=129600/129600 canary_ok=1`；
  - `md5_out=dc055c93b612a0db6f3837608d11ef3e`，`md5_data=e2dabec87e56f1b32e81d31279d4df96`。
- 内容验证：逐元素（half 位模式）与 `data[idx[i]]` 全量对拍 129600 行 ×16 half = 4,147,200 个 half 全部一致
  （即整个 3.96MiB 输出逐字节等于 data 前 129600 行）。HALF gather 内核正常、输出 rank2 `{K,16}`。

---

## C. Pad HALF rank4 NHWC 底部补 0 —— 实测为 **WRAP 循环拷贝**，常量无效（不能用来清零）

调用：`padDesc=xnnlCreatePadDescriptor()`，`xnnlSetPadDescriptor(pd, pads, padsLen, axes, axesLen, constPtr, useConst, mode)`
（`pads`/`axes` 都是 **int64 数组**；`pads=[low(axes[0]), high(axes[0])]`，`padsLen=2`，`axes={1}`，`axesLen=1`，
`mode=3` = `XNNL_PAD_MODE_WRAP`（validator 强制为 3）；`useConst=1` 时 constPtr 按输入 dtype 读，half 2B / float 4B）；
`xnnlPadCreateGraph(h, sub, padDesc, inDesc, inPtr, outDesc, outPtr)`（7 参）。

- C2a `{1,4,5,16}→{1,8,5,16}`，low=0, high=4, useConst=1 const=0（8B 全零）：
  `create_pad_desc=0 set_pad_desc=0 pad_create rc=0`，`launch_rc=0`，run≈0.70–0.85ms（CU1/P0 默认）；
  `valid_eq=1 canary_ok=1`，但 `wrap_rows=4/4 rows=4`：底部 4 行 = 输入第 0..3 行的**循环拷贝**
  （采样 row h=4 的 half：-250(0xdbd0), -249.75(0xdbce), -249.5(0xdbcc), -249.25(0xdbca) 即 input[0][0..3]）；
  `md5_in=ee4a2838f14a4ecae4746d7d01c8f66e`，`md5_out=666f512ff4ec8428b19fcb06216dd3ee`。
- C2b 同 C2a 但 const=1.5（half 0x3E00）/useConst=1：输出 `md5_out` **完全相同**（const 值被忽略）。
- C2c 同 C2a 但 `useConst=0`：输出 `md5_out` 同样 **完全相同**。
  ⇒ `XNNL_PAD_MODE_WRAP` 语义就是环形(wrap)填充；validator 只接受 mode=3，所以当前库无法用 Pad 做常量 0 填充。
- C1 `{1,270,480,16}→{1,272,480,16}`，low=0, high=2：
  `pad_create rc=0 launch_rc=0 run=5.812ms(CU1/P0)`，`valid_eq=1 canary_ok=1`，`wrap_rows=2/2 rows=2`：
  底部 2 行 = 输入第 0,1 行的拷贝（采样 row h=270 的 half 为 -250,-249.75,-249.5,-249.25）；
  `pad_zero_bytes=570/30720` 只是输入里恰为 0 的字节；`md5_in=939d6c2666088c2503203b1dc5063de9`，
  `md5_out=3fd27900bf1a552d93f7ddcc3df01018`。
- 结论/建议：**不要用 Pad 清零 padding 行**。替代方案：
  (a) 输出缓冲预先清零一次，之后只写有效行（如用 Quantize 输出 desc 为 `{1,270,480,16}` 写入 272 行缓冲的前 270 行，
      底部 2 行保持 0——D2 实测整链可行）；
  (b) 或在 cast conv 路径保证进入 conv 的 padding 行本身为 0（例如输入 int8 缓冲 padding 行一次性清零且不写）。
  另：先前 `xnnl-ops-probe2.md` 已知 Pad 在 `high/low > inDim` 时还有单次回绕 bug；正常范围内也仍非零填。

---

## D. Quantize HALF→INT8（HALF scale、INT8 zp、axis=3、group=1、precision=0）

调用（13 参）：
`xnnlQuantizeCreateGraph(h, sub, axis=3, group=1, precision=0, inDesc, inPtr, scaleDesc, scalePtr, zpDesc, zpPtr, outDesc, outPtr)`；
`scaleDesc` dtype=HALF、dims `{1}`（HALF 1.0 = `0x3C00`），`zpDesc` dtype=INT8、dims `{1}`（值 0）。
语义（已由 qtest 验证）：`q = clamp(round_half_away(x / s) + zp)`；本组 s=1、zp=0 ⇒ `clamp(round_half_away(x))`。

- **D1 standalone**：`{1,272,480,16}` HALF→INT8，n=2,088,960；输入 256/512 值含 half 精确值/小数，底部 2 行 0：
  `quantize_create rc=0`，`launch_rc=0 ins=0.320ms run=4.483ms`（CU1/P0）；
  `match=2,088,960/2,088,960 canary_ok=1`；
  `md5_out=5e991fd1767c50f0538a8faa4908668a`，`md5_exp=5e991fd1767c50f0538a8faa4908668a`，`md5_in=4d9e8c38afc09566702cac8fb6556e6c`；
  `pad_rows zero=15,360/15,360`（底部 2 行 640×24? 实际 480×16×2=15360 字节全 0）。
- **D2 链（conv int8→HALF → Quantize HALF→INT8，同 subgraph，2 节点）**：
  conv 1×1 identity 16→16，H=272 W=480 C=16，weights I16，bias=0，shift=0，`ea` per-chn，out dtype HALF；
  Quantize {1,272,480,16} HALF→INT8 scale=HALF 1.0 zp=0 axis3 group1 precision0。
  `conv_create rc=0`、`quantize_create rc=0`；`launch_rc=0 ins=0.247ms run=4.664ms`（CU1/P0）；
  `half_match=2,088,960/2,088,960 canary_h=1`；
  `out_match=2,088,960/2,088,960 canary_d=1`；
  `md5_out=a43e3ca2ef11f528cb4a441b8edba756`、`md5_in=a43e3ca2ef11f528cb4a441b8edba756`（逐字节闭环回到原 int8 ✓）；
  `valid_rows_match=2,073,600/2,073,600`（270×480×16），`pad_rows_zero=15,360/15,360`（272-270=2 行全 0）。
  ⇒ **int8 conv→HALF→Quantize(int8) 数值闭环 100% 逐位一致**，有效区与原 int8 相同、底部 pad 行 0。

### D3. Quantize 大尺寸/重复 launch（QA/QB）

`quant_big_case` 参数：HALF 输入、out `INT8` 或 `UINT8`、axis=3、group=1、precision=0、scale=HALF 1.0、zp=0；
`mode=0`: int 值 -128..127；`mode=1`: `x = ((e*13 + (e>>11)*7) % 512) - 256 + (e&1 ? 0.5 : 0)`（小数/ties 覆盖）；
预期 = RHA+clamp（INT8 [-128,127] / UINT8 [0,255]）。每配置 warm 一次再 iters=2 次，读回全量对拍。

| 用例 | 尺寸 (H×W×C, n) | 输出 | match | md5_out = md5_exp | CU2/P2 warm/avg/min | CU1/P0 warm/avg/min | instantiate |
|---|---|---|---|---|---|---|---|
| QA_half_to_uint8_relu | 272×480×16, 2,088,960 | UINT8 | 2,088,960/2,088,960 | `b17309cd0d4948bcb7226d1a59d527e3` | 1.861 / 1.591 / 1.515 ms | 4.112 / 4.184 / 4.124 ms | 0.219ms |
| QB1_272x480x32_i8 | 272×480×32, 4,177,920 | INT8 | 4,177,920/4,177,920 | `4a80499958efc5cff5f97c7d0e7ed5a7` | 2.935 / 2.763 / 2.754 ms | 7.691 / 7.735 / 7.735 ms | 0.235ms |
| QB2_272x480x32_u8 | 272×480×32, 4,177,920 | UINT8 | 4,177,920/4,177,920 | `799ff2b26271edd9fc0c03c36c4f3d62` | 2.958 / 2.743 / 2.731 ms | 8.065 / 8.234 / 8.228 ms | 0.182ms |
| QB3_136x240x64_i8 | 136×240×64, 2,088,960 | INT8 | 2,088,960/2,088,960 | `5e659fb4a34c44860ed81dc0ddac2479` | 1.968 / 1.745 / 1.683 ms | 4.294 / 4.189 / 4.156 ms | 0.242ms |
| QB4_136x240x64_u8 | 136×240×64, 2,088,960 | UINT8 | 2,088,960/2,088,960 | `44202cf3e16c04fb8e1afaa2f094218a` | 1.955 / 1.598 / 1.514 ms | 4.145 / 4.204 / 4.173 ms | 0.201ms |

- QA 的 `relu_max_match=2,088,960/2,088,960`（UINT8 输出+clamp 可替代 RELU Activation）。
- Quantize 无 65536 类容量回绕；4.18M 元素规模 2.75ms（CU2/P2）、7.7ms（CU1/P0）。
- Quantize 重复 launch 稳定：`REP_QUANT` 小尺寸同一 exec 连续 3 次 launch 均 `match=256/256`。

---

## E. Activation 大尺寸 / 重复 launch 行为（重要）

### E1. **同一 exec 上 Activation 仅第 1 次 launch 正确；第 2 次起变成 unary=NONE 的恒等拷贝**

- 单次 launch 的 Activation（in-first 9 参 `(h,sub,l2b,inDesc,inPtr,outDesc,outPtr,unary,last)`，unary=4 RELU，last=0）：
  `legacy_act` 512 half 256?（{1,1,1,512}）→ `match=512/512`（512 个元素全对，i=0 负值→0）；`act2_4x4` 256/256；
  `act2_512` 512/512；`actseq5` 小尺寸首次 256/256。说明内核本身/调用方式正确。
- 同一 exec 多次 launch（`actseq1..5`，每次 launch 后立即读回检查）：
  - `SEQ_1_8x`（CU1/P0 ×8）：#0 `match=256/256` ✓；#1..#7 全部 `eq_in=256/256`（**输出==输入，identity**）；
  - `SEQ_2_8x`（CU2/P2 ×8）：#0 ✓，之后全部 identity；
  - `SEQ_2to1` / `SEQ_1to2`（中途切 CU/PERF）：只有第一次 ✓，之后 identity；
  - `SEQ_neg`（unary=15 NEG）：#0 输出 +250（`got0=0x5bd0`，NEG(-250)=+250 ✓）；#1+ 全部 identity（输出=输入）。
  - 对照 `REP_ACT`（`repeat` 子命令，含 2 个 exec）：e1 launch#0 relu 256/256；e1 #1/#2 变 identity 256/256；
    e2（同 subgraph 预先 instantiate）launch#0 正确 256/256，e2 #1 变 identity；e3 重新 instantiate 后 #0 正确，#1 identity。
  - ⇒ 这是**每个 exec 实例**的一次性状态：exec 第 2 次 launch 起 unary 失效。新 instantiate 恢复。CU/PERF 无关，缓冲/描述符顺序无关。
- 对照（重复 launch 稳定，无此问题）：
  - `REP_QUANT`：连续 3 次 launch `match=256/256`（3/3）。
  - `REP_CONV`（1×1 16→16 int8 非 identity 权重）：连续 3 次 launch `diff_vs_first=0`、`eq_in=0`（稳定）。
- 结论：若要复用 Activation 节点，每次 launch 前必须重新 `midaSubgraphInstantiate`（新 exec），或仅用一次；
  更稳妥是用 Quantize(HALF→UINT8/INT8, scale=1, zp 0/128) 替代 RELU（D3/QA 已证大尺寸+重复 launch 稳定）。

### E2. 大尺寸 Activation 首次 launch 超时（与重复 launch 问题独立）

- `actseqbig`：单节点 Activation RELU，`{1,272,480,32}` HALF，n=4,177,920，8.36MB，CU=2/P2，**首次 launch**：
  `act rc=0`，`instantiate ir=0`，`cfg(2,2)#0 lr=10 10002.216ms match=1049054/4177920 eq_in=2097152/4177920 got0=0xdbd0`
  （lr=10 超时，fw_timeout=10000ms；输出未完整/部分等于输入）。
- 对照 Quantize 同规模 HALF→INT8 4,177,920 元素：2.76ms（CU2/P2）且 100% 正确。
- 其他尺寸首次 launch 正常（`act64` 64×40×32、`act128` 128×128×16、`act136` 136×240×32 均只有首 launch 正确，
  后续 identity，见 E1；单次 launch 时结果正确）。
- 结论：Activation 大图不可依赖（会超时）且不能重复 launch；用 Quantize 代替 RELU 是正确路线。

### E3. 其他已确认事实（来自 xnnl-fg-semantics.md，供对照）

- Activation dtype：FLOAT/HALF in/out OK；本探针 Activation HALF 输入输出实测首次 launch 256/256，无 INT8。
- Quantize 支持：HALF→INT8/UINT8/INT16/UINT16；scale dtype FLOAT/HALF；RNE? — 实测为 RHA（round-half-away）+ clamp，`y = clamp(round_away(x / s) + zp)`；w4 precision 无效；w2=axis、w3=group；按 scale 元素数自动选 mode。
- 本文件仅记录 fg2 变更与新增数据；基础 API 签名/矩阵仍见 `notes/xnnl-ops-probe2.md`、`notes/xnnl-fg-semantics.md`。
