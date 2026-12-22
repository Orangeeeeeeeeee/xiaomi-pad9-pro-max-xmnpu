# 玄戒 O3 NPU：stock `convSplitHW` raw-node 真机参数探针（kc-conv-raw）

日期：2026-12-17。设备：小米平板 9 Pro Max（玄戒 O3），`adb -s 192.168.233.158:5555`，root（ksu）。
结论：**成功**。stock ELF `convSplitHW` 可以脱离 libxnnl，由自研 `xmnpu_conv_raw` 用 20 个 xparam 直接作为 raw kernel 节点加载、实例化、发射，并在 8 组配置上（f16/i8、1x1/3x3、不同 H/W/OC、per-tensor/per-channel 量化）与 `xnnl_conv_probe` golden **逐字节一致**。i8 权重重排 `wdst` 与 SDP 参数布局已逆向成公式，**无需调用 xnnl 的 DataReorder API** 也能自行构造任意权重/SDP 并通过 raw-node 得到正确结果（已用自造 `wdst`+`sdp` 与 golden 比对，per-channel/per-tensor 两组均 EXACT）。

> **2026-12-21 重要修正（super_resolution 真机故障，task-47）**：stock f16 `convSplitHW` 的 smem 约束是
> **`p5 + p6 + p7 < 0x80000`（严格小于 524,288 B）**，不只是 `p5+p6`。其中
> - `p5 = (H + pad_top + pad_bottom) * C_pad * align16(W + pad_left + pad_right) * Bpp`（f16 Bpp=2，C_pad=align16(C)），
> - `p6 = OH * align512(OW * OC_pad * Bpp)`，
> - `p7 = OC_pad * K' * K' * C_pad * Bpp`（`K'` 为 packed dense 权重核尺寸；f16 `kprime=KH*KW*C` 当 C%16==0 且 OC%16==0，否则 align32，`OC_pad=align16(OC)` 规则见 `xmnpu_conv_ops.kprime/conv_node_params`）。
>
> 超限时 kernel 不报错但只损坏输出前若干行（superres H=13 OC=64 5x5 pad2 的 sum3=554,496 时输出行 0..3 全坏，
> 行 4..12 正确）；最小 3 探针见 `notes/xmnpu-m1-report.md` §8.1 与 `notes/xmnpu-sr-fault-diag.md`。
> 本 note 早期 raw 探针（1x1/3x3/5x5 H≤16 等）p7 较小且 sum3<0x80000，结论仍有效；但下方
> “图编译器 conv 基准”里 H=128/256 3x3 pad1 C16→OC16 的计时（`--iters 30`）**只测耗时、未校验输出**，
> 其 `p5+p6+p7` 已远超 512 KiB，不能作为大形状通过证据。图编译器 / lowering / convgen 已统一加入 p7 守卫。

## 1. 新增工具与文件

| 文件 | 作用 |
|---|---|
| `tools/npu/src/xmnpu_conv_raw.cpp` | raw-node runner：读 `CRTP` 模板（20 xparam + 节点几何），加载 stock ELF，`midaModuleGetFunction("convSplitHW")`，`midaGraphAddKernelNode`，patch 4 个 TMA 描述符的设备 VA，`midaGraphInstantiate` + `midaStreamLaunchGraphAsync` + Sync，dump 输出。 |
| `tools/npu/shim/conv_dump_shim.c` | LD_PRELOAD shim：hook `midaMemoryAlloc` 记录 VA + hook `midaGraphAddKernelNode`（含 `AddKernelNode` 20 参数、结构体字节、u32 标量、节点几何）。C 编译（clang++ 会报函数指针 typedef 错误）。 |
| `tools/npu/scripts/parse_conv_dump.py` | 解析 `[convdump]` 日志为 struct0..4 + scalar5..19 + 几何；decode 成表。 |
| `tools/npu/scripts/conv_dump_to_tpl.py` | 把一条日志转成二进制 `CRTP` 模板（host 端，不依赖设备）。 |
| `tools/npu/scripts/conv_matrix.sh` | 在设备上用 shim + `xnnl_conv_probe` 跑 20 个配置矩阵，产出 `dump_matrix/*.log`。 |
| `tools/npu/scripts/run_matrix.sh` | host 端推送执行 `conv_matrix.sh` 并拉回日志。 |
| `tools/npu/scripts/conv_golden_batch.sh` | 设备端：对 8 个配置跑 `xnnl_conv_probe` 产 golden（并保存每配置 `wdst_*.bin`/`sdp_*.bin`）。 |
| `tools/npu/scripts/conv_raw_replay.sh` | 设备端：对 8 个模板跑 `xmnpu_conv_raw` 产 `raw_*.bin`。 |
| `artifacts/xmnpu/conv_raw/` | 数据：20 个有效 dump 日志 + 失败日志（`dump_matrix/`）、20 个 `tpl_*.tpl`、`gold_*.bin`、`wdst_*.bin`、`sdp_*.bin`、`raw_*.bin`、`wdst_mine.bin`/`sdp_mine_*.bin`、stock ELF `conv_16x16_c16_oc16_3x3_f16.elf`（5168B，与 `artifacts/mac-analysis/kernels/elf18_convSplitHW.elf` 同尺寸）。 |

## 2. 编译 / 推送 / 运行命令

```sh
NDK=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin
$NDK/aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie \
  -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined \
  tools/npu/src/xmnpu_conv_raw.cpp -ldl -o /tmp/xmnpu_conv_raw
$NDK/aarch64-linux-android35-clang -std=c11 -O2 -shared -fPIC \
  tools/npu/shim/conv_dump_shim.c -ldl -o /tmp/libconvdump.so
ADB="/usr/bin/adb -s 192.168.233.158:5555"
$ADB push /tmp/xmnpu_conv_raw /tmp/libconvdump.so /data/local/tmp/fsr4_npu/xmnpu/
$ADB push artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf artifacts/xmnpu/conv_raw/tpl_*.tpl artifacts/xmnpu/conv_raw/wdst_*.bin artifacts/xmnpu/conv_raw/sdp_*.bin /data/local/tmp/fsr4_npu/xmnpu/
```

设备运行（全部走设备锁，单个 NPU 程序 timeout 30）：

```sh
$ADB shell 'su -c "cd /data/local/tmp/fsr4_npu/xmnpu && export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 && { flock -x 0; timeout 30 ./xmnpu_conv_raw --elf conv_16x16_c16_oc16_3x3_f16.elf --tpl tpl_f16_3x3_p1.tpl --gen-probe1 16,16,16,16,3,3,1,1,f16 --out raw_f16.bin; } 0< /data/local/tmp/fsr4_npu/.devlock"'
# i8 需提供重排后的 wdst 与 sdp：
$ADB shell 'su -c "cd /data/local/tmp/fsr4_npu/xmnpu && export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 && { flock -x 0; timeout 30 ./xmnpu_conv_raw --elf conv_16x16_c16_oc16_3x3_f16.elf --tpl tpl_i8_3x3_p1.tpl --gen-probe1 16,16,16,16,3,3,1,1,i8 --w-file wdst.bin --sdp-file sdp.bin --out raw_i8.bin; } 0< /data/local/tmp/fsr4_npu/.devlock"'
```

采集 dump（LD_PRELOAD shim）示例：见 `tools/npu/scripts/conv_matrix.sh` / `run_matrix.sh`，输出 `dump_matrix/<name>.log`。
转模板：`python3 tools/npu/scripts/conv_dump_to_tpl.py artifacts/xmnpu/conv_raw/dump_matrix/f16_3x3_p1.log artifacts/xmnpu/conv_raw/tpl_f16_3x3_p1.tpl`。
`xmnpu_conv_raw` 选项：`--elf --tpl --kernel(默认 convSplitHW) --gen-probe1 H,W,C,OC,KH,KW,PAD,STRIDE,dtype(f16|i8) --in-file --w-file --sdp-file --out --in-size --w-size --out-size --sdp-size --iters --no-patch --lib`。`--gen-probe1` 生成与 `xnnl_conv_probe` 相同的输入/权重模式（f16 权重需给 `--w-file` 或由内置生成；i8 权重默认内部按 sin 生成，但通常应直接给 `--w-file wdst_*.bin`）。

## 3. 节点几何（20 个 dump 全部一致）

```
midaKernelNodeParams: dispatch={1,1,1} thdblk={32,1,1} grid={1,1,1} base={0,0,0}
shared=131072 (0x20000) subGridId=0 gridId=0 interleave=1 traversal=0
func=convSplitHW；20 xparam = p0..p4 (type=1, 64/64/64/56/64 B) + p5..p19 (type=0, u32)
```
即该 kernel 对任意 shape 都是单 block、32 线程（1 warp？）、shared 128KB，全部参数都在 20 个 xparam 里。模板 `CRTP` 头记录这些几何 + 20 参数。

## 4. 40 字节 TMA 描述符布局（struct0/1/2/4；实测字节，f16_3x3_p1）

`s0`（input，f16_3x3_p1）：
```
00: 1a 00 00 05 00 00 00 00 10 00 10 00 10 00 10 00
10: 10 00 10 00 01 00 60 45 00 00 10 00 12 00 12 00
20: 01 01 10 00 12 00 12 00 00...
```
（`0x15..0x19` = 5 字节小端设备 VA `00 60 45 00 00` = 0x456000，与 shim `MemoryAlloc` 记录的 in VA 完全对应。）

通用字段（20 个 dump、f16/i8 全部成立）：

| 偏移 | 含义 |
|---|---|
| `0x00` | `fmt/flags | gid<<5`：s0=f16 `0x1a` / i8 `0x19`；s1=`0x3a`(f16)/`0x39`(i8)；s2=`0x5a`/`0x59`；s4=`0x7b`。 |
| `0x01` | s0/s1/s2/s4 均为 `0x00`。 |
| `0x02` | s1 为 `0x20`；其余 `0x00`。 |
| `0x03` | s0/s1/s2=`0x05`；s4=`0x04`。 |
| `0x04` | s0：**pad value**（padval=0 为 0，padval=3 时为 3；其余 s0/s1/s2/s4 为 0）。 |
| `0x08..0x0d` | u16×3：dims[0..2]。s0=(C, W, H)；s1=(K', OC, 1)；s2=(OC, OW, OH)；s4=(N, 1, 1)，N=16（f16 或 i8 per-tensor）或 48（i8 per-channel，含 32 个通道槽位）。 |
| `0x0e..0x13` | dims 复制（与 0x08 相同）。 |
| `0x14` | `0x01`（标志/valid）。 |
| `0x15..0x19` | **5 字节小端设备 VA**（s0=输入，s1=权重，s2=输出，s4=SDP/EPL 参数；f16 无 EPL 时 s4 的 VA=0）。 |
| `0x1a..0x1f` | 第二组 dims：s0=(C, W+2pad, H+2pad)（padding 后的合法 TMA 范围）；s1/s2/s4 同 0x08。 |
| `0x20,0x21` | `0x01,0x01`。 |
| `0x22..0x27` | 与 `0x08` 相同的 dims 复制。 |
| 其余 | 0。 |

s0 与 s2 关系：s0 dims=(C,W,H)（未 pad），0x1a=(C,W+2pad,H+2pad)；s2=(OC,OW,OH)，OW=(W+2pad-KW)/stride+1，OH=同理，本 kernel 只支持 stride=1 路径（见 §10）。**重要**：`struct[0x14]=0x01` 是标志，不是 VA 的一部分；patch VA 写 `0x15..0x19` 这 5 字节即可（raw runner 已验证）。

## 5. struct3（56 B，conv 配置/形态）

f16_3x3_p1 原始字节：
```
00: 30 30 00 52 00 00 00 04 41 10 00 00 00 00 10 00
10: 12 00 12 00 10 00 10 00 10 00 01 01 10 00 10 00
20: 10 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
```
| 偏移 | 值/公式（20 个有效 dump 全部核对通过） |
|---|---|
| `0x00,0x01` | u8 各 = `16*KH`（本组测试 KH=KW；与 C 无关：C=8/16/32 都=48 for 3x3；1x1=16，2x2=32，5x5=80）。因 xnnl 拒绝非方核，无法区分是 KH 还是 KW 还是 K 的某个 tile 值，暂记 `16*KH`。 |
| `0x02` | 0。 |
| `0x03` | f16=`0x52`；i8=`0x20`（dtype/量化变体）。 |
| `0x04` | u32 `0x04000000`（所有 20 个 dump 常量）。 |
| `0x08` | u32 `0x00001041`（所有 20 个 dump 常量）。 |
| `0x0c` | 0。 |
| `0x0e..0x13` | u16×3 = (C, W+2pad, H+2pad)（与 s0 第二组 dims 相同；h8w16=(16,18,10)）。 |
| `0x14..0x19` | u16×3 = (OC, OW, OH)（h8w16=(16,16,8)）。 |
| `0x1a,0x1b` | `0x01,0x01`。 |
| `0x1c..0x21` | u16×3 = (OC, OW, OH) 复制。 |
| `0x22..0x37` | 0。 |

## 6. 15 个 u32 标量字段（p5..p19）

全部公式经 **20 个有效 dump 逐字段比对，0 不符**。记：
`Bpp` = f16→2 / i8→1；`Hp=H+2*pad`，`Wp=W+2*pad`；`OH=(Hp-KH)/stride+1`，`OW=(Wp-KW)/stride+1`（stride=1）；`align(x,n)` 向上取整；`K'` 见下。

| 参数 | 公式 / 取值 | 说明 |
|---|---|---|
| p5 | `Hp * C * align(Wp, A) * Bpp`，A = f16:16 / i8:32（即每个空间行按 32 字节对齐：align32bytes(Wp*Bpp)） | 输入缓冲估算大小；不依赖 OC。 |
| p6 | `OH * align(OW * OC * Bpp, 512)` | 输出缓冲估算：每个输出行按 512 字节对齐。 |
| p7 | `OC * K' * Bpp` | 权重缓冲大小（i8 为 reorder 后的 `OC*K'` 字节；f16 为 `OC*K'*2`）。 |
| p8 | `OH` | 输出高（h8w16 时=8，h16w8 时=16；与 W/H 区分核对过）。 |
| p9 | `OW` | 输出宽。 |
| p10 | `Hp = H + 2*pad` | h8w16=10，h16w8=18。 |
| p11 | `Wp = W + 2*pad` | 同上。 |
| p12 | `-pad`（u32 二进制补码：pad0→0，pad1→0xffffffff，pad2→0xfffffffe） | 顶/左 pad 偏移。 |
| p13 | `-pad`（与 p12 相同） | 底/右 pad（本 API 只支持对称 pad）。 |
| p14 | `stride`（本组全 =1） | 垂直 stride。 |
| p15 | `stride`（本组全 =1） | 水平 stride。 |
| p16 | dtype：f16=0，i8=1 | 内/外数据类型标志。 |
| p17 | f16=0（含 f16+EPL）；i8 per-channel=7；i8 per-tensor=5 | 量化标志位（bit1=2 与 per-channel 数组相关：7=5|2）。 |
| p18 | f16=0；i8=5 | 量化标志（i8 常量 5）。 |
| p19 | f16=1，i8=0 | 输出 dtype 标志。 |

`K'` 规则（权重 TMA dims 的 dim0；p7 依赖它）：
- **i8**：`K' = KH * align(KW*C, 32)`（即每 kh 行按 32 字节对齐：3x3 C16 → 3*64=192；1x1 C16 → 32）。
- **f16**：当 `C%16==0 && OC%16==0`：`K' = KH*KW*C`（1x1→16、2x2→64、3x3 C16→144、3x3 C32→288、5x5→400 实测）；否则 `K' = align(KH*KW*C, 32)`（oc8 3x3→160，oc8 1x1→32，C8 3x3→96 实测）。只有这几个数据点，通用性待补（见 §10）。

## 7. 权重布局与 reorder（i8 已解；f16 直传）

### 7.1 i8 权重 `wdst`（xnnlConvDataReorder 输出）布局

逻辑权重 `w[oc][kh][kw][ic]`（int8 线性，大小 `OC*KH*KW*C`）；`Krow = KW*C`；`Krow_pad = align32(Krow)`；`K' = KH*Krow_pad`。
```
wdst[((kh*(Krow_pad/32) + kb) * OC + oc) * 32 + j] = w[oc*KH*Krow + kh*Krow + kb*32 + j]   (kb*32+j < Krow)
                                                         0                                   (否则)
```
即：`[kh][kblock(32)][oc][32]`，每 kh 行 `KW*C` 按 32 字节对齐并补零；`wdst` 大小 `OC*K'` 字节。
验证：对 `wdst.bin`（i8 3x3 oc16）、`wdst_i8_3x3_p1_oc32.bin`、`wdst_i8_3x3_p1_h8w16.bin`、`wdst_i8_1x1_p0.bin`、`wdst_i8_3x3_p1_pertensor.bin` 5 个文件由公式重建，全部 **EXACT**（3072/3072、6144/6144、3072/3072、512/512、3072/3072）。**不依赖 xnnl 图创建**（xnnl probe 也是在 CreateGraph 前调 `xnnlConvGetDataReorderSize/xnnlConvDataReorder` 生成 `wdst.bin`，我们自算字节完全一致）。

### 7.2 i8 SDP（s4 指向的 TMA 数据）

> **更新（2026-12-18，task-4）**：本小节是早期 64B/192B（仅 xs 单数组 32 槽）历史模型，已被
> 文末「SDP 生产实现 + QLinearConv per-channel/bias（task-4）」的通用 chunk/模式布局取代/扩展；
> 1 数组、OC≤32 时字节完全兼容。新的 p17/p18、xs/xb/cs/cb 全部数组布局、256-float 上限见文末节。

- per-tensor：64 B = 16 个 float 头：`[xs, xb, ews, ewb, acts, cs, cb, 0×9]`，再按需填充。本组配置（I8T，xs=1、cs=32、ews=1、acts=1）字节为 `[1,0,1,0,1,32,0...0]`；实测与 xnnl 输出字节一致。
- per-channel：192 B = 48 个 float：头 16 float `[0,0,1,0,1,32,0...0]`（xs 标量置 0），然后 `idx16..47` 为 32 个通道槽位（OC=16 时前 16 个 = `1/2048`，其余 32-OC 个补 0；OC=32 时全部 32 个通道）。实测 OC=16 与 OC=32 的 s4 大小都 192 B / dims=(48,1,1)。
- 该布局对应 `xnnl_epl_probe` 的 EPL 参数：xs 标量/xs 数组、xb、ews=1、ewb=0、acts=1、cs=32。对纯 conv（无 EPL），这是量化 scale 的载体；`cs=32` 来自 `PROBE_EP_CS=32`（output scale 上界/量化参数，具体语义见 `xnnl_epl_probe` 笔记，此处不展开）。
- **自造验证**：用 Python 按上式生成 `sdp_mine_perchn.bin`（192B）与 `sdp_mine_pertensor.bin`（64B），与 xnnl 拉回的 `sdp.bin`/`sdp_i8_3x3_p1_pertensor.bin` **逐字节相同**；用自造 `wdst_mine.bin`+`sdp_mine_perchn.bin` 喂 raw kernel，输出与 `gold_i8_3x3_p1.bin` **EXACT 4096/4096**；per-tensor 同样 EXACT 4096/4096。→ 任意 i8 权重 + EPL 标量参数可完全脱离 xnnl 构造。

### 7.3 f16 权重

f16 不做软件 reorder，但 stock `convSplitHW` 读取权重缓冲的物理布局是 **16 通道分块**：
```
packed[cb][kh][kw][oc][j] = w[oc][kh][kw][cb*16+j]      (cb = 0..C/16-1, j = 0..15)
```
即 `[C/16][KH][KW][OC][16]`，大小 `OC*KH*KW*C*2`（C%16==0 时）。C=16 时退化为 `[KH][KW][OC][C]`，所以此前 C=16 的 6 组 EXACT 都是这个规律的特例。

证据（2026-12-17 真机单元素扫描，tools/_tmp_layout_scan.py：输入全 1 且 `x[ic]=ic+1`，权重缓冲只放一个 1.0 half，从输出通道/数值/边界缺行缺列直接解出该 half 对应的 `(oc,kh,kw,ic)`）：
- slot 0..15 → oc0, ic0..15, kh0,kw0；slot 16..31 → oc1, ic0..15；slot 255 → oc15,ic15；slot 256..271 → oc0, ic0..15, kh0,kw1；slot 512.. → kh0,kw2；slot 768.. → kh1,kw0；slot 1536.. → kh2,kw0；slot 2048.. → kh2,kw2；
- slot 2304..2319 → oc0, ic16..31, kh0,kw0（cb=1 整块后移 9*OC*16=2304 half）；slot 4607 → cb1, kh2,kw2, oc15, ic31。

用该布局打包（`xmnpu_graph_compiler._conv_pack_weights`，C%16==0 生效）后真机验证：C=32/48/64 + OC=8/16/32 + 1×1/3×3 共 7/7 PASS（含 `c32_oc8`、`c48_oc8`、`c64_oc16`、`1x1 c32`）；groupconv 8/8、onnx conv 7/7、qconv 4/4、conv_graph 12/12 全 PASS。C%16!=0 的 f16 布局未定（现退化为旧 `[KH][KW][OC][C]`）。

## 8. 端到端验证结果（raw-node vs xnnl golden）

| 配置 | dtype | gen 输出大小 | 结果 |
|---|---|---|---|
| f16 1x1 p0 H16W16 C16 OC16 | f16 | 8192 | EXACT 8192/8192 |
| f16 1x1 p1 H16W16 C16 OC16 | f16 | 10368（raw 12288 page-rounded，前 10368 比较） | EXACT 10368/10368 |
| f16 3x3 p1 H8W16 C16 OC16 | f16 | 4096 | EXACT 4096/4096 |
| f16 3x3 p1 H16W16 C16 OC8 | f16 | 4096 | EXACT 4096/4096 |
| i8 1x1 p0 H16W16 C16 OC16（per-chn） | i8 | 4096 | EXACT 4096/4096 |
| i8 3x3 p1 H8W16 C16 OC16（per-chn） | i8 | 2048（raw 4096 page-rounded） | EXACT 2048/2048 |
| i8 3x3 p1 H16W16 C16 OC32（per-chn） | i8 | 8192 | EXACT 8192/8192 |
| i8 3x3 p1 H16W16 C16 OC16（per-tensor） | i8 | 4096 | EXACT 4096/4096 |
| i8 3x3 p1，自造 wdst + 自造 sdp（per-chn，无 xnnl reorder） | i8 | 4096 | EXACT 4096/4096 |
| i8 3x3 p1，自造 wdst + 自造 sdp（per-tensor） | i8 | 4096 | EXACT 4096/4096 |

输出布局：kernel 写出 `OH*OW*OC*Bpp` 字节的连续 NHWC（golden 文件大小即此值；p6 只是带 512 字节行对齐的分配上界）。raw runner 分配 page 向上取整，所以比较用 `min(len(gold), len(raw))`，均 EXACT。
首次 i8 3x3 因 `--w-size` 未给导致 2304B 权重缓冲被截断为 2304<3072 而 DIFF；修正为 `--w-size 3072`（或自动 max(runner gen, file 大小)）后 EXACT — 代码已改为按文件大小自动扩 buffer。

## 9. 从零发起 stock conv 的配方（给图编译器集成）

1. 选 stock ELF（`convSplitHW`；本探针用 `artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`，与 `elf18_convSplitHW.elf` 同大小 5168B；`midaModuleLoadData` 加载后 `midaModuleGetFunction("convSplitHW")` 取 func）。
2. 准备输入：f16 `[H][W][C]`半精度 NHWC 连续；i8 `[H][W][C]` int8 NHWC 连续（带 pad 时由 kernel 按 s0 dims/0x1a 的 pad 信息做边界，输入只需 H×W×C 有效数据）。
3. 权重：f16 `[OC][KH][KW][C]` half 连续；i8 按 §7.1 公式生成 `wdst`（`OC*K'` 字节）。
4. SDP：i8 按 §7.2 生成 64B（per-tensor）或 192B（per-channel，32 通道槽位）；f16 无 EPL 时 s4 的 VA 置 0（dims=(16,1,1)，可分配 64B 零/任意缓冲）。
5. 按 §4/§5/§6 的公式直接生成 5 个结构体 + 15 个 u32（或者复用 `tpl_*.tpl` 作模板改字段），填 p0..p4 中 s0/s1/s2/s4 的 `0x15..0x19` 设备 VA。
6. `midaGraphCreate` + `midaGraphAddKernelNode`（dispatch={1,1,1}、thdblk={32,1,1}、grid={1,1,1}、shared=131072、interleave=1、traversal=0）+ `midaGraphInstantiate` + `midaStreamLaunchGraphAsync` + sync。已验证与 xnnl 逐字节一致。
7. 目前只做了单节点 conv；多节点（conv→conv / conv→EPL 融合图）与 `interleave` 等尚待测。

## 10. 限制、失败尝试与未解问题

- **xnnlConvCreateGraph 直接拒绝的配置**（`conv_create_failed status=1`，无 AddKernelNode）：`stride=2`（f16 3x3 p1）、`dilation=2`（f16 3x3 p2）、`group=2`（f16 3x3 p1）、**非方核 KH≠KW**（f16/i8 3x2，C=8/16/32 均失败）。即 xnnl conv 路径只支持 stride=1、dilation=1、group=1、KH=KW。这些配置是 xnnl 拒绝，不代表 `convSplitHW` kernel 本身不支持；但无法通过 shim 从 xnnl 获得模板；raw kernel 的 stride/dilation 字段位置（p14/p15 是 stride）只能推测，未真机验证。
- **f16 K' padding 规则**（§6）只有 5 个数据点；C/OC 取 4/12/24 等值时的确切换待补；且 OC=8 时权重行 stride 到底是 `K'` 还是 `KH*KW*C` 尚未用非一致权重区分（raw vs xnnl 用同一线性缓冲，无法区分）。
- **f16 + EPL**：`f16_3x3_p1_epl` 的 s4 VA 是 **host 指针**（`d0fce0497d` = 0x7d49e0fcd0，非设备 VA），s4 其余字段与无 EPL 相同（16 floats）。该 host 指针如何被 kernel 使用、f16 EPL 的 sdp 布局未探明；`xmnpu_conv_raw` 目前只把 s4 当设备缓冲处理（i8），f16 EPL 不支持。
- **struct3 字段语义**：`0x00/0x01 = 16*KH`（因 KH=KW 且非方核被拒，无法区分 KH/KW/K tile 含义）；`0x03=0x52/0x20`、`0x04=0x04000000`、`0x08=0x00001041`、`0x1a=0x01,0x1b=0x01` 在 20 个 dump 中为常量，仅知 dtype 相关/常量，确切语义未解；s3 中是否有 dilation/stride 编码未知（stride 至少由 p14/p15 承载）。
- **p17/p18**：~~bit 语义仅部分确定~~ **已解（2026-12-18 task-3/4）**：p17/p18 是 1..8 模式选择
  （1/2 xs 标量/数组+xb=0；3/4 xs=1+xb 标量/数组；5 双标量；6 xs 标量+xb 数组；7 xs 数组+xb 标量；
  8 双数组），p18 对称作用于 cs/cb；f16 下 p17/p18=0 且 SDP 被忽略。详见 `notes/xmnpu-mvs-probe.md` §1。
- **s0[3]=0x05 / s1[3]=0x05 / s2[3]=0x05 / s4[3]=0x04** 的含义未解；s0[4] 已确认是 pad value（3→s0[4]=3）。
- **i8 per-channel SDP** ~~只验证了 `xs` 数组...~~ **已解（2026-12-18）**：32 通道 chunk × 32-float 槽、数组顺序 xs,xb,cs,cb 的 chunk 交错布局已探明并真机验证（OC 64/128/224、bias、p17=5/6/7/8、s4 上限 256 floats），见文末 task-4 节与 `notes/xmnpu-mvs-probe.md` §1。
- **pad 只支持对称 pad**（p12=p13=-pad）；非对称 pad 未测（xnnl Conv 参数只有单一 pad）。
- **边界/多设备**：只在一台 O3 设备、一个固件上验证；未测非 4K 对齐 VA、非零 smem、并发流、多节点图。设备状态检查：`/sys/class/devfreq/npu_freq/cur_freq=440000000`、`gpufreq_top/cur_freq=238740000`（实验后确认未改频/未改系统分区）。
- **旧笔记勘误**：未发现 `notes/xmnpu-conv-feasibility.md` 中与本次实测矛盾的点（packing 点、ctx 布局、kernel ABI 均一致）；但此前笔记/摘要中若出现 “p8=W,p9=H”“p10=W+2pad,p11=H+2pad” 的表记法是错的，正确为 **p8=OH、p9=OW、p10=H+2pad、p11=W+2pad**；TMA 描述符 VA 偏移确认为 **0x15..0x19 5 字节**（0x14 是标志 0x01）。

## 11. 剩余工作（建议）

1. 拿到非方核/stride2/dilation2/group2 的 `convSplitHW` 模板：xnnl 拒绝，需要从其它路径（`libxnnl` 内其它 conv API / 手写 struct 字段试探 / 对比 xnnl 其它版本）或反汇编 kernel 确认 s3 字段与 p14/p15 语义。
2. 用 kernel 反汇编/非一致权重补齐 f16 K' padding 规则与 OC=8 行 stride；补齐 f16 EPL 的 s4 host 指针语义。
3. 在图编译器（`tools/npu` graph compiler）里直接按 §4–§6 生成 20 参数模板（不再依赖 dump），并把 i8 reorder 公式 + SDP 生成实现成 host 端函数；然后做 conv→EPL 多节点图（参考 `xnnl_fg4_mix.cpp`）并验证。
4. 建议把 `conv_dump_shim.c` 的 `[convdump]` 日志解析/模板生成接入 CI 数据校验（20 个日志已存 artifacts）。


## 9. 更正与 raw-kernel 图集成验证（2026-12-17）

以下由 `tools/xmnpu_conv_graph_test.py`（stock ELF + `xmnpu_kgraph_run` 自建 20 参数节点 + NumPy 参考）与单元素权重扫描确认：

1. **f16 权重布局更正（§7.3）**：`convSplitHW` 实际按 16 通道块 **[C/16][KH][KW][OC][16]** 读取 f16 权重缓冲（逻辑 `w[oc][kh][kw][ic]` 需 `w.reshape(OC,KH,KW,C/16,16).transpose(3,1,2,0,4)` 后连续存放）。C=16 时等价于 `[KH][KW][OC][C]`；C>=32 时必须分块（单元素扫描 §7.3 证实；2026-12-17 前误记为 `[KH][KW][OC][C]`，C=16 测试无法区分）。修正后 C=32/48/64 全部 PASS。
2. **i8 量化标志必须与 SDP 一致**：`p17` 在 per-tensor 时为 5、per-channel 时为 7，`p18` 恒 5、`p19` (输出标志) 恒 0；若 `p17=7`（per-channel）而 s4 只给 64B（per-tensor），kernel 会按 192B 读取越界导致 xs=0，输出恒等于 xb（acc 被乘 0）。此前 3 个 i8 FAIL 的根因就是测试脚本把 `per_channel=True` 硬编码（已修：`pc = not per_tensor` 并传入 `node_line`）。`xmnpu_conv_ops.make_sdp(per_tensor=False)` 已按 192B 生成：header 16 floats `[0,0,1,0,1,cs,cb,...]` + 从 0x40 起 32 个 xs 槽位（OC 个有效，其余补 0）；per-channel 的 xb 数组布局未探明（当前 xb 为 header 标量）。
3. **per-tensor 64B SDP**：header `[xs,xb,1,0,1,cs,cb, 0×9]`，与 xnnl 日志逐字节一致。
4. **stride>1 不支持**：`p14/p15=stride=2` 只改变输出形状（p8/p9、TMA s2 dims），数值等于单位 stride 卷积的左上 OH×OW 窗口（f16 1x1 与 3x3 均 1024/1024 一致，非 stride 抽样结果）；xnnl API 本身也拒绝 stride≠1。dilation/group 在 20 参数中无对应字段，kernel 不支持 → 图编译器的 Conv 节点约束同 xnnl（stride=1, dilation=1, group=1, 对称 pad）。
5. **当前真机测试矩阵（`tools/xmnpu_conv_graph_test.py`，12/12 PASS）**：f16 6 组（3x3 p1 16x16、3x3 p1 H16W8、1x1 p0、3x3 p1 OC8、3x3 p1 H16W8 OC16、5x5 p2、1x1 p1 —— 实际 7 组，其中 3x3 p1 H16W8 两组不同 OC）；i8 5 组（3x3 p1 per-tensor OC16、per-tensor H8W16、1x1 per-tensor、3x3 per-channel OC16、3x3 per-channel OC32）。f16 布局修正、i8 pc 标志修复后全 PASS；`xmnpu_conv_ops.py --check-tpl` 17/17 模板一致。
6. **运行方式**：`tools/mlvenv/bin/python tools/xmnpu_conv_graph_test.py`（先 `--local-only` 生成 plan/in.bin/w.bin/sdp.bin/exp.bin，再真机通过 `/data/local/tmp/fsr4_npu/xmnpu/convtest` 下 `xmnpu_kgraph_run` 执行，持 `.devlock`，`su -c`，结果拉回 /tmp/conv_graph_test/<case>/out.bin）。`xmnpu_kgraph_run` 已带 `va5` 参数补丁（0x15..0x19 写 s4 VA）；ELF 为 `conv_16x16_c16_oc16_3x3_f16.elf`（`convSplitHW`）。
7. **f16 形状边界（2026-12-17 21:25 真机 ONNX 路径探针）**：C=8/24/40（OC=16、3x3/1x1）全部 FAIL（ndiff 千余字节）→ f16 要求 **C%16==0**。OC 在 C=16、3x3 p1 下：PASS OC=1,2,4,8,16,32,48,64；FAIL OC=3,5,6,7,10,12,14,15,17,20,24,28,40 → 经验规则 **OC%16==0 或 OC∈{1,2,4,8}**（OC 尾块路径；f16 与 i8 约束不同：i8 仅 8/16-multiple）。`xmnpu_onnx_min.py` 与 `xmnpu_graph_compiler.py` 已加校验（含 stride/dilation/group!=1 拒绝）。增加回归用例：`test_xmnpu_onnx_conv.py` 现 8 例（+C32×2、1x1 C32、OC4），真机 8/8 PASS；groupconv 8/8、qconv 4/4、conv_graph 12/12 复跑 PASS。

**§10 后续剩余**：把 Conv 参数生成接入 `tools/xmnpu_graph_compiler.py` / ONNX 前端（多节点 conv+非 conv ops 图，含 per-channel i8 与 f16），并进入 `xnnl_fg4_mix` 验证；dilation/group/stride 或 dwconv 需要自研 kernel（tile/dwconv 路线）而非 stock convSplitHW。


## 图编译器集成（2026-12-17 19:30 更新）

- `tools/test_xmnpu_conv_graph.py` 全量 12/12 PASS：f16 8 例（3x3/1x1/5x5、H8W16/OC8、链、tile 混排）
  + i8 4 例（per-tensor、per-channel、per-channel OC32、3x3→3x3 链），设备输出与宿主 `_conv_ref`
  逐字节一致（i8 8192/12288 B、f16 8192–12288 B）。i8 SDP 64 B（per-tensor）/192 B（per-channel）
  与 wdst 打包公式经真机验证。
- ONNX 前端 f16 Conv 另见 `xmnpu-onnx-frontend.md` §6（4/4 bit-exact）。

### i8 convSplitHW 的 OC 约束（2026-12-17 19:40 真机探针）

- ONNX `QLinearConv` 测试 `qconv_pc`（OC=18, per-channel）设备 FAIL（ndiff 4371/4608；host interpret 与参考一致）。
- 系统探针（16x16 C16 3x3 p1，per-tensor 与 per-channel 均测）：
  - PASS：OC=8、16、32、48、64（per-tensor），OC=8/16/32（per-channel，8/16 为本次补测）。
  - FAIL：OC=4、6、12、18、20、24、40、56、72（输出与宿主 `_conv_ref` 不一致）。
- 结论（当前经验规则）：stock `convSplitHW` 的 i8 路径要求 **OC=8 或 OC 为 16 的倍数**；
  OC=8 是唯一非 16 倍数的通过值。根因未定位（可能为 kernel 内部 OC 分块/TMA 尾块行为或
  wdst 对非 16 对齐 OC 的 padding 规则；xnnl golden 仅采过 OC16/32）。**f16 路径另测（21:25）**：
  OC=1/2/4/8/16/32/48/64 通过，OC=3/5/6/7/10/12/14/15/17/20/24/28/40 失败，且 C 必须 16 倍数
  （C=8/24/40 失败）；即 f16 = C%16==0 且（OC%16==0 或 OC∈{1,2,4,8}）。
- 已在前端/图编译器/interpret 加拒绝检查与提示；qconv_pc 用例 OC 改为 8（覆盖 per-channel OC8）。
  后续若需任意 OC：用 `xnnl_conv_probe` 采 OC=18/24 的 wdst/sdp dump 比对 padding 规则。

### i8 convSplitHW 的 C/KH 约束（2026-12-17 21:35–21:42 真机探针）

- 1x1（KH=KW=1）：C=4/8/16/24/48/64/128 均 PASS（OC=8/16 组合亦 PASS；C=8+OC=8 1x1 PASS）。
- 3x3（KH=KW=3）：PASS C=8（OC=16/32/48）；PASS C=16（OC=8/16/32）；PASS C=32（OC=8/16）。
  FAIL：C=4、12、20、24、40、48、64；C=8+OC=8（ndiff 76/512，稳定复现，含 H16W16）。
- 5x5：C=8、OC=16 PASS（1 例）；1x3 非方核 FAIL（xnnl CreateGraph 亦拒 KH!=KW）。
- 结论（保守校验，已写入 `xmnpu_graph_compiler.py::_conv_shape_check` 与 ONNX 前端）：
  * 所有 dtype 要求 KH==KW（非方核拒绝）。
  * i8：OC=8 或 OC%16==0；KH>1 时要求 C∈{16,32} 或（C==8 且 OC%16==0）；1x1 允许任意 C。
  * 根因未定位（wdst 公式对 C=16/32 验证；C=24/40/48/64 的失败形态非简单权重错位，可能为
    3x3 输入/TMA 或 kernel 内部 C 分块限制；1x1 同 C 全部通过）。模型若需其他 C：优先 pad
    通道到 16/32，或改写为 1x1 分块。
- 回归：`test_xmnpu_onnx_conv.py` 9/9（+conv_3x3_c64_oc16）、`test_xmnpu_onnx_qconv.py` 5/5
  （+qconv_1x1_c24）、groupconv 8/8、conv_graph 12/12 真机 PASS（2026-12-17 21:41）。
- **图编译器 conv 基准（真机 `xmnpu_kgraph_run --iters 30`，f16 3x3 pad1，C16→OC16）**：
  单层 H=W=64 **0.933 ms**；128 **1.147 ms**；256 **1.749 ms**；两层 3x3 链 64 **1.051 ms**
  （用户态 kgraph plan；含 NPU launch+sync，无 CPU 预处理）。
  **修正（2026-12-21）**：H=128/256 时 3x3 C16→OC16 的 p5+p6+p7 分别约 1,127,936 / 4,347,392 B，
  远超 0x80000；该基准只测运行时间、无输出正确性校验，故仅保留为计时记录，不能视为合法形状真机 PASS。
  H=64（sum3≈304,640<0x80000）在约束内；后续正式 f16 3x3 真机正确性证据见
  `notes/xmnpu-m1-report.md`（mnist / super_resolution / 其余模型真机结果）。
- **i8 group conv 真机验证（2026-12-17 21:55）**：ONNX QLinearConv group>1 块对角展开路径
  真机 **10/10 PASS**（`test_xmnpu_onnx_qconv.py` 新增 5 例：group=2 C16/OC16；group=2
  C32/OC16（FSR4 partial conv 形状）；group=4 C32/OC32；depthwise group=C=16 per-channel；
  group=2 1x1 C24/OC16）。说明：展开后按稠密 C 走 `_conv_shape_check`（i8 3x3 需 C=16/32）。
  **FSR4 p7/p8 的 C=64/OC=32/group=4 partial conv 无法这样展开**（C=64 3x3 stock 不支持），
  需按 group 拆成 4 个 C=16→OC=8 的 conv（OC=8 通过 i8 约束）再做通道切分/拼接（Slice/Concat 缺）。

## SDP 生产实现 + QLinearConv per-channel/bias（2026-12-18，task-4 kc-sdp-int）

真机探针（task-3）确定的 SDP（s4）布局/模式已落地到 `tools/xmnpu_conv_ops.py` 与图编译器/ONNX 前端，
并用设备逐字节验证。

### SDP 缓冲布局（`CO.sdp_plan` / `CO.make_sdp`）

- 64B header = 16 个 float：`[h_xs, h_xb, 1, 0, 1, h_cs, h_cb, 0×9]`。`header[2..4]`（ew/act）在 i8
  路径无效（task-3 fields 探针），保持 1/0/1。
- 模式由 `p17`（dequant）/`p18`（quant）选择（1..8），每轴 `(scale, bias)`：
  - `p17=1/2`: xs 标量/数组，xb=0；`3/4`: xs=1，xb 标量/数组；`5` 双标量；`6` xs 标量+xb 数组；
    `7` xs 数组+xb 标量；`8` 双数组。
  - `p18` 对称作用于 `(cs, cb)`；默认 `p18=5`（双标量）。`p17` 默认 per-tensor=5 / per-channel=7。
- 数组按 **32 通道 chunk × 32-float 槽** 存放，活跃数组依 `xs,xb,cs,cb` 排序：
  `offset_float(a_idx, g) = 16 + (g * n_active + a_idx) * 32`，第 g 块有效 `min(32, OC-32g)` 个；
  `n = 16 + 32 * chunks * n_active`。单数组 OC64 时有效值连续落在 `[16..79]`；双数组 OC64：
  xs `[16..47],[80..111]`、xb `[48..79],[112..143]`（与 §7.2/task-3 探针一致）。
- 数组模式下 header 对应位写 0（该操作数取自数组）；标量模式写 header 对应位。
- **容量上限**：s4 TMA box ≤ **256 floats（1KB）**；`n > 256` 时 `sdp_plan`/`conv_node_params`
  抛明确 `ValueError`，图编译器转 `SystemExit("conv node ... SDP layout: ...")`。
  因此 p17=7 单数组可到 OC=224（n=16+32×7=240）；p17=8 双数组 OC=96（208 floats）可行、
  OC=128 需 272 floats → 报错。旧 192B（p17=7, OC≤32）与 64B per-tensor 字节不变。
- 兼容旧调用：`make_sdp('i8', per_tensor=True/False, xs=..., xb=..., cs=...)`；模板自测
  `tools/xmnpu_conv_ops.py --check-tpl` 17/17 不变。

### 图编译器/ONNX 集成（Lua 级语义）

- `xmnpu_graph_compiler.py` conv 节点新字段：`xs, xb, cs, cb, p17, p18`（`per_tensor` 仅兼容）；
  i8 自动调用 `CO.sdp_plan` 解析模式/数组并生成 sdp 缓冲；`_conv_ref` 参考同步：
  `real = acc*xs + xb; q = clip(rint(real*cs + cb), -128, 127)`（xs/xb/cs/cb 标量或 per-OC 数组）。
  node 参数 `p17/p18` 与 `sdp_n` 按解析结果写入；f16 分支不变（p17/p18=0，s4 TMA 16 floats）。
- `xmnpu_onnx_min.py` QLinearConv：
  - 解除 w_scale per-channel `OC>32` 限制，走 chunk 化 SDP 数组；
  - 支持可选 input[8] bias（ONNX int32/int64 常量 initializer，长度 `[OC]` 或 `[1]` 广播）；
  - 折叠到 SDP：`xs = x_scale * w_scale`（标量/逐 OC），`xb = bias`（**real 域，不再乘 xs**），
    `cs = 1/y_scale`，`cb = 0`。`per-channel w_scale` + bias 按数组形态自动选 p17：
    标量+标量=5，标量 w_scale+逐OC bias=6，逐OC w_scale+标量/无 bias=7，两者皆数组=8。
  - ONNX 语义 `y = clip(rint((acc*x_scale*w_scale + bias)/y_scale))`；参考脚本用
    `real * (1.0/y_scale)` 对齐 SDP 乘法（此前 `/y_scale` 在 OC128 出现 1 byte tie 差）。

### 真机验证（2026-12-18 00:43，device 192.168.233.158:5555，持 `.devlock`）

`tools/test_xmnpu_onnx_qconv.py`（新增 9 例，共 **19/19 PASS**，逐字节 vs 独立 NHWC 参考）：

| 用例 | 形态 | SDP 模式/大小 | 设备 |
|---|---|---|---|
| `qconv_pc_oc64` | 16x16 C16→OC64 pc w_scale | p17=7 单数组 n=80 (320B) | PASS |
| `qconv_pc_oc128` | 8x8 C16→OC128 pc | p17=7 chunks4 n=144 (576B) | PASS |
| `qconv_pc_oc224` | 8x8 C16→OC224 pc | p17=7 chunks7 n=240 (960B，上限附近) | PASS |
| `qconv_bias_pt_scalar` | 16x16 C16→OC16 标量 bias [1] | p17=5 n=16 | PASS |
| `qconv_bias_pt_pc` | 16x16 C16→OC16 逐 OC bias | p17=6 单数组 xb n=48 | PASS |
| `qconv_bias_pc_scalar_oc64` | 8x8 C16→OC64 pc ws + 标量 bias | p17=7 n=80 | PASS |
| `qconv_bias_pc_oc64` | 8x8 C16→OC64 pc ws + 逐 OC bias | p17=8 双数组 chunks2 n=144 | PASS |
| `qconv_bias_pc_oc16` | 16x16 C16→OC16 pc ws+pc bias | p17=8 n=80 | PASS |
| `qconv_g2_bias_pc` | 16x16 group2 pc ws+pc bias | p17=8 + 块对角展开 | PASS |
| `limit_oc96_bias_pc` (offline) | OC96 pc bias | n=208 编译通过 | compile OK |
| `limit_oc128_bias_pc` (offline) | OC128 pc bias | n=272 > 256 → 明确报错 | expected error |

回归：`test_xmnpu_onnx_qconv.py` 19/19（含旧 10 例）、`test_xmnpu_onnx_conv.py` 9/9 真机 PASS、
`test_xmnpu_conv_graph.py --local-only` 12/12、`test_xmnpu_onnx_groupconv.py --local-only` 8/8、
`xmnpu_conv_ops.py --check-tpl` 17/17。
结论：SDP 数组模式（p17 6/7/8 + chunk 交错）与 bias 折叠在真机逐字节成立；上限 256 floats/1KB 是
硬约束（OC 与数组个数权衡）；更大 OC 的 per-channel+bias 只能拆 conv/多段或退回 xnnl 路径。
