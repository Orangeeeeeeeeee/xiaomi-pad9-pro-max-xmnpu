# xmnpu dwConvGeneral / dwConvOpti raw kernel-node 探针笔记

日期：2026-12-17（kc-dw-raw）。目标：像 convSplitHW（见 `notes/xmnpu-conv-raw.md`）一样，从
`elf25_dwConvGeneral.elf` 直接以 mida kernel node（`xmnpu_kgraph_run`）调深度卷积内核，不经过
libxnnl 图 API；先 f16 3x3 depthwise（C=16/32/64、pad1、stride1，对 NumPy bit-exact），再记
stride2 / 1x1 优化版规律。

## 0. 结论速览（诚实版）

| 项 | 状态 |
|---|---|
| dwConvGeneral raw 调用真机跑通 | ✅ 能跑，输出写入正确缓冲（f32） |
| f32 单像素（y=0,x=0）3x3 depthwise 与 NumPy 一致 | ✅ 已验证（2 tap 基线 + in/w 布局 + 公式逐项吻合） |
| f32 整行 y=0（x=0..15，H=W=16，pad1）与 NumPy 一致 | ✅ maxdiff 7.2e-7（另一次 2.3e-7；f32 累加顺序差，非 bitwise） |
| f16 3x3 depthwise 跑通 | ❌ 未达成：dwConvGeneral 反汇编只有 f32 add（0x602/01）+ OP40 复合乘加，**无 0x600 f16 运算**；xnnl 自身对 depthwise 也只接受 dtype=FLOAT（其它 dtype 返回 status=2）。见 §7 |
| y>0 行的驱动方式 | ❓ 未解：dispatch dim0 只把 in/out/w 基址同步平移 512 元素（2KB），**不改变卷积坐标**；p5>1 会挂死；其余 p4/p10/p11/p13/p14/p17/p18 未见 y 影响。见 §5 |
| dwConvOpti（29 参、TMA-LS） | ⚠️ 参数结构已从 xnnl LD_PRELOAD shim 抓到并解出 64B TMA-LS 结构，但 raw 直跑不写 out（f32，p0..p5 都试过）；xnnl 自己跑 f32 depthwise 输出也是垃圾。见 §6 |
| 交付物 | 本笔记 + `tools/xmnpu_dwconv_raw.py`（新，探针脚本；/tmp/dwraw/*.py 为一次性草稿） |

> 备注：本任务的 f16 目标在 stock dwconv 内核上**静态证据不支持**（没有 f16 算术 op），
> 真机实验只拿到 f32 正确结果。下面把"已证"和"待证"分开写，参数表带置信度。

## 1. 内核文件与 ABI

- 产物：`artifacts/mac-analysis/kernels/elf25_dwConvGeneral.elf`（module `dwconv.mida`，bss 384KB，
  四个 kernel：`dwConvGeneral`（176 词/1408B）、`dwConvOptiK1x1C128`（240 词/1920B）、
  `dwConvOptiK1x1C256`（256 词/2048B）、`dwConvOptiK1x1Stride2`（240 词/1920B））。
- ABI（`artifacts/xnnl/kernel_abi_all.json`）：

| kernel | k_abi_raw | k_info_raw | sreg | vreg | dsmem | stack | grid_flags | cache | nparams |
|---|---|---|---|---|---|---|---|---|---|
| dwConvGeneral | 0xb2c / 0x3e10 / 0x18 | 0x0 / 0x0 / 0x404 | 44 | 11 | 0 | 0 | 0 | raw 1028（ldkp_ca=1, stkp_wb=1, insert_cache0/1=1; tma_ld/st=0） | 19 |
| dwConvOptiK1x1C128 | 0x1001c2c / 0x2e10 / 0x18 | 0x0 / 0x0 / 0x7 | 44 | 28 | 128（16KB） | 0 | 0 | raw 11792（tma_ld/st=1） | 29 |
| dwConvOptiK1x1C256 | 0x100152c / 0x2e10 / 0x18 | 0x0 / 0x0 / 0x7 | 44 | 21 | 128 | 0 | 0 | 11792（tma 1/1） | 29 |
| dwConvOptiK1x1Stride2 | 0x1000f2c / 0x2a10 / 0x18 | 0x0 / 0x0 / 0x7 | 44 | 15 | 128 | 0 | 0 | 10768（tma 1/1） | 29 |

- dwConvGeneral 的 19 个参数**全部 mode=1（mem）**：4×u64 + 15×u32。
  mode=1 的参数由 xnumd 打包进设备 param buffer，按声明顺序、按 dtype 对齐：
  p0..p3 在 0x00/0x08/0x10/0x18（u64），p4..p18 在 0x20..0x5c（u32）。内核用
  `c00/20 low=(off<<12)|0x800` 读 4B、`c00/30` 读 8B 到 sreg。
- dwConvOpti 的 29 个参数：4×u64 + 1×f32? + 20×u32 + 4×u64（TMA 结构，type=1？见 §6）。
  实际从 shim 抓到的是 4×u64 + 21×u32 + 4×64B 结构体。

## 2. dwConvGeneral 反汇编要点（`/tmp/dwgen_disasm.txt`，176 词）

### 2.1 参数 → sreg 映射（全部由 c00 装载验证）

| 参数 | param buffer 偏移 | sreg | 参数 | param buffer 偏移 | sreg |
|---|---|---|---|---|---|
| p0 (u64) | 0x00 | s0:s1 | p10 | 0x38 | s11 |
| p1 (u64) | 0x08 | s22:s23 | p11 | 0x3c | s10 |
| p2 (u64) | 0x10 | s20:s21 | p12 | 0x40 | s2 |
| p3 (u64) | 0x18 | s18:s19 | p13 | 0x44 | s28 |
| p4 | 0x20 | s16 | p14 | 0x48 | s27 |
| p5 | 0x24 | s4 | p15 | 0x4c | s26 |
| p6 | 0x28 | s15 | p16 | 0x50 | s31 |
| p7 | 0x2c | s14 | p17 | 0x54 | s9 |
| p8 | 0x30 | s13 | p18 | 0x58 | s6 |
| p9 | 0x34 | s12 | | | |

（装载指令：0x00..0x128 的 15×`c00/20 b4=20` + 4×`c00/30 b4=30`，例如 `c0002f2000040800`
= r2←off 0x40=p12；`c0000f3000000800` = r0:1←off 0x00=p0。与 xnumd param packing 一致。）

### 2.2 结构

- 0x0000..0x0208 序言：装载 19 参 + 配置（`v1=0xfff; 602/30 low=0x1100`；`v0=3`；
  `602/24 low=0x101`；`s3=0xf7` 等）；0x0078 `d44 reg=0xf7` 条件跳 0x538（退出），
  0x0098 `d00/... b4=11` + 0x00a0 `d4c reg=0xfa` 跳 0x538（p5=0 时实测不写 out，吻合）。
- 0x0220..0x0318 内层：每个 lane 的输出累加 + 写回：
  - `602/11`（intMUL `v5=4*v5`，s34=4）→ `602/16`/`602/18`（intADD，加 p3 的 low/high
    s18/s19）→ **`VMEM.LD r5 low=0x04000905`**（b1=09：64 位地址放在 vreg 对 (v5,v6) 中）
    → `602/01`（f32 add `v3 = v3 + v5`）→ 再次 intMUL/intADD 用 s0/s1（p0）算写地址 →
    **`VMEM.ST r3 low=0x04000904`**（地址对 (v4,v5)）→ `602/14` 更新循环变量 → `d4c` 回边。
  - 0x02e0..0x0318 入口块：`v3=0, v4=1; OP51 r3 low=0x18003104; V_IMM r37 low=0x103;
    v3=0x24`。
- 0x0320..0x03f0：v3=0x25/v4=0x101/v5=0x102 初始化；0x0348 循环体里 `v5=602/14(s28,v5)`、
  `v4=602/14(s31,v4)`；0x0370 `v6=0,v7=1; OP51 r6 low=0x19006107; V_IMM r37=0x106`。
- 0x03f8..0x0530：权重/输入装载 + 复合乘加：
  - 0x03f8 `v9=602/11(4, v7)`；0x0400 sync；0x0408 `v9=602/16(s20,v9)`；
    0x0410 `v10=602/18(s21,v10)`；0x0418 **`VMEM.LD r9`**（地址对 (v9,v10) = p2 基址）；
  - 0x0428 **`OP40 r3 b4=01 low=0x03009108`**（复合乘加：从寄存器编号看用到了 v8 与 v9，
    把乘积累加到 v3；这是 kernel 里唯一的乘加，具体操作数字段格式待解，语义 f32 乘加最可能）；
  - 0x0438 `v7=602/14(s2,v7)`（v7 += p12=C）；0x0448 `v6=602/14(s32,v6)`；
  - 0x0460..0x0500：子循环（`OP51`、`V_IMM`、v8=0/v9=1 初值、`v8=0x10` 常数）；
  - 0x0508 `v8=602/11(4, v6)`；0x0518/0520 加 p1（s22/s23）；0x0528 **`VMEM.LD r8`**
    （地址对 (v8,v9) = p1 基址）；0x0530 跳 0x03f8。
- 0x0538 序言收尾 + `d40/01 EXIT`。
- **没有** 0x600/0x60x 的 f16 算术 op（0x600/0x00-0x03），没有 f32 mul（0x602/00），
  没有 0x756/0x758 转换 op → 静态判断 dwConvGeneral 是 f32 内核。

### 2.3 新发现的 VMEM 寻址模式

`VMEM.LD/ST b4=00 low=0x0400090x`：本例 **b1=09 且 b0=地址 vreg 对基号**，即 64 位地址
放在相邻的 vreg 对里（v5:v6、v9:v10、v8:v9、v4:v5），每 lane 各自一个地址 → **gather/scatter
式向量地址访问**。这解释了之前 copyKernel 里 b1=09 直抄失败（缺地址对）。写 xmnpu_asm 的
VMEM 封装时注意：b1=08 是标量 sreg 地址，b1=09 是 vreg 对地址（低 32 在 v[b0]，高 32 在
v[b0+1]；本例中高 32 来自指针参数的 high word + 0）。

### 2.4 OP44 / OP40 / OP51

`OP44`（0x442/01）、`OP40`（0x402/01）、`OP51`（0x512/00）在 convSplitHW、dwConvOpti、
dwConvGeneral 都出现，仍**未完全解**：0x0400/0x0500/0x0300 的 high 字节像是 lane 掩码，
low 字节像 lane 内序号/源寄存器号。OP40 至少是两源复合运算（v8,v9 → 累加到 v3）。
后续可在 convSplitHW（已知参数、已验证数值）上对照解出这三个 op。

## 3. 真机调用方式

设备：`adb -s 192.168.233.158:5555`。真机命令必须带共享锁：

```
adb -s 192.168.233.158:5555 shell 'su -c "{ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu; \
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; \
  timeout 8 ./xmnpu_kgraph_run_kc --plan /data/local/tmp/fsr4_npu/dwraw/X.plan \
  --elf-dir /data/local/tmp/fsr4_npu/dwraw \
  --in-file in:/data/local/tmp/fsr4_npu/dwraw/in_f32.bin \
  --in-file w:/data/local/tmp/fsr4_npu/dwraw/w_f32.bin \
  --out-file out:/data/local/tmp/fsr4_npu/dwraw/cs/X.out; echo RC=\$?; } 0< /data/local/tmp/fsr4_npu/.devlock"'
```

- runner 用 `tools/npu/src/xmnpu_kgraph_run.cpp` 编译的 aarch64 版（`tools/npu/out/xmnpu_kgraph_run`
  已支持 `--in-file/--out-file/--plan/--elf-dir/--iters`；早先推到设备的旧版 `xmnpu_kgraph_run`
  没有 `--in-file`，可编 `xmnpu_kgraph_run_kc` 覆盖）。
- plan 文件格式（与 `tools/xmnpu_kgraph_test.py` 一致）：

```
buf in 65536 zero
buf w  65536 zero
buf out 65536 out
node n1 elf25_dwConvGeneral.elf dwConvGeneral \
  arg=ptr:out arg=ptr:in arg=ptr:w arg=u64:0 \
  arg=u32:0 arg=u32:1 arg=u32:16 arg=u32:16 arg=u32:3 arg=u32:3 \
  arg=u32:1 arg=u32:256 arg=u32:16 arg=u32:1 arg=u32:1 arg=u32:1 arg=u32:1 arg=u32:1 arg=u32:1 \
  block=16,1,1 dispatch=1,16,1 grid=1,1,1 shared=0
```

（arg 顺序 = `dwConvGeneral` 19 参顺序；`buf` 初值 `zero`/`out`=0x55 哨兵。）

## 4. 实测参数表（dwConvGeneral）

基线：p4..p18 = `[0,1,H,W,KH,KW,1,256,C,1,1,padT,padL,1,1]`；in/out 布局 `[y][x][c]`（row
stride W*C，x stride C，c 内层）；w 布局 `[ky][kx][c]`；block=16（=C lane 数），dispatch=(1, x, 1)。

| 参数 | 实测/推断含义 | 证据 | 置信度 |
|---|---|---|---|
| p0 (u64) | **输出**指针 out | in/w/out 分离 + 公式 | 高 |
| p1 (u64) | **输入**指针 in | 同上 | 高 |
| p2 (u64) | **权重**指针 w | 同上 | 高 |
| p3 (u64) | 第四指针，未用（传 0 正常）；反汇编 0x250 从 s18:s19 读并 f32 add 进 v3 → 疑 **bias/add 张量** | 传 0 不影响；p3 非 0 未试 | 中 |
| p4 | 未知（0）；改了不影响 16 输出 | sweep | 低 |
| p5 | **开关/迭代数**：0 → 提前退出不写 out；1 正常；2/16 → 真机挂死（StreamSync=10 超时） | sweep + 0x98/0xa0 跳转 | 中 |
| p6 | **输入 H**（行数）：H=1 时 y=0 只 1 行 tap；H=16 时 y=0 有 2 行 tap；H=16 时 16×16 全图 256 像素均出，边界行/列分别 4/6 个 tap | sweep + 全图矩阵 `[4,6...6,4]` | 高 |
| p7 | **输入 W**（列数）：W=16 时 x 边界 [2,3..,2]；W=256 时 x=0..255 全写 | sweep | 高 |
| p8 | **KH**（核高）：1 → y=0 无 tap（输出 0）；2 → 1 行 tap；3 → 2 行 tap（y=0 时） | sweep | 高 |
| p9 | **KW**（核宽）：2/3/4/8/16 的单行 tap 数 = KW-1（x=0 边界） | sweep | 高 |
| p10 | 未知（1）；改值不影响单像素 16 输出 | sweep | 低 |
| p11 | 未知（256 = H*W*C/W*C? 基线 16*16=256）；改了不影响单像素 | sweep | 低 |
| p12 | **C**（通道/ lane 数，同时是 c 维）：C=8 → 只写前 8 lane；C=256 → 16 lane 仍只写前 16？ C 控制输出元素个数与步长 | sweep | 高（量见 §5） |
| p13 | 未知（1）；不影响单像素 | sweep | 低 |
| p14 | 未知（1）；不影响单像素 | sweep | 低 |
| p15 | 疑 **padTop**（y 方向 pad）；y=0 边界下 p15=0/2 与 1 在单像素上同值（因行边界/行数限制） | 静态 s26 在循环里用 + sweep 有限 | 低-中 |
| p16 | **padLeft**（x 方向 pad）：x=0 时 p16=0→3 个 tap、1→2、2→1、3→0 | sweep 吻合公式 | 高 |
| p17 | 疑 **stride/flag**：1 正常；0 或 ≥2 → out=0（in=ones 时）；p17=2 时 out 非零？→ 实测 0 | sweep + 0x602/14 循环 | 低 |
| p18 | 与输出 stride 有关：16 → out=1（in=ones，taps=1?）；1 正常；256→out=1 | sweep | 低 |

### 4.1 已证公式（f32，单像素 / 单行）

对 y=0, x，c ∈ [0, C)：

```
out[y=0][x][c] = Σ_{ky in [0,KH), kx in [0,KW)}
    (0 <= y+ky-padT < H) and (0 <= x+kx-padL < W)
    ? in[y+ky-padT][x+kx-padL][c] * w[ky][kx][c] : 0
```

其中 padT=1（p15）、padL=1（p16），H=p6=16，W=p7=16，KH=p8=3，KW=p9=3，C=p12=16。
- ones 基线（H=1）：out[0]=2（1 行 × 2 列）。
- one-hot w：w[64+c]、w[80+c] → lane c（w 布局 [ky][kx][c]）。
- random in/w：out[c]=in[0,0,c]*w[1,1,c]+in[0,1,c]*w[1,2,c]，maxdiff 3.7e-9；整行 16 像素
  vs NumPy f32 conv：maxdiff 2.3e-7（f32 累加顺序差异，非 bitwise）。

### 4.2 并发几何（实测）

| 配置 | 写入元素 |
|---|---|
| block=1, dispatch=1,1,1 | 1 个 f32（thread 0 / lane 0） |
| block=16, dispatch=1,1,1 | out[0..15]（1 像素 × 16 通道） |
| block=512, dispatch=1,1,1 | out[0..15]（=C 决定 lane 数，多出的 thread 不写） |
| block=16, dispatch=1,16,1 | 256 元素 = 16 像素（x=0..15），每像素 16 通道 |
| block=16, dispatch=1,256,1 | 4096 元素 = 256 像素（x=0..255 连续，卷积随 x 变化） |
| block=16, dispatch=2,1,1 | 像素 0 与 像素 32（+512 f32 = +2KB） |
| block=16, dispatch=1,1,2 | 只有像素 0（dim2 无效果） |
| grid=2,2,1 | 与 grid=1,1,1 相同（grid 不参与） |

**dispatch 语义**（已复测修正）：`dispatch=(n0,n1,n2)` 是 **block 计数**（不是偏移），
kernel 按 blockId `(b0,b1,b2)` 枚举（b2 无效，不写）；每个 block 写出 1 个像素的 C 个通道
（元素 `C` 个），像素线性号 `pix = b0 * 32 + b1`（即元素基址 `b0 * 512 + b1 * C`，
`[y][x]` 行优先展开：`y=pix/W, x=pix%W`）。因此 `dispatch=(1,16,1)` 覆盖 y=0 整行、
`dispatch=(1,256,1)` 覆盖 256 像素（x 连续，卷积随 x 变化；x 越过 W 时边界逻辑按 x 裁剪）。
**b0 的 stride 恒为 512 元素 = 2KB = 一个 512-lane 向量 tile（f32）**，与 C/H/W/KW 无关
（p6=8/p7=32/p12=8 复测仍是元素 512）；**in、w、out 三个基址都同步 +512 元素**。

> 重要：b0 只平移基址、不改变卷积坐标（in-ramp 求和 2592=544+4*512；w-ramp 2432=384+4*512；
> 用仅 576B 真权重的稀疏 w buffer 时 b0=1 的输出**全 0**，因为核在 w+512 元素处读权重越界到 0
> —— 这证实 in/w/out 三指针都加 512 元素偏移）。所以它**不是 y**；b1 才是行内 x（卷积坐标随
> x 变化）。dispatch=(2,16,1) 复测写到像素 0..15 与 32..47（b0=1 行→像素 32+b1）。y 坐标如何传入是当前最大未解点。
> 可能路径：在内核里由 d00 某系统寄存器给出（例如 blockIdx.z / thread 维），或需要 host 侧
> 按 y 预先偏移 in/out 指针；需要再反汇编 0x0140..0x0220 的 d00 S_ALU 系统寄存器序列
> （d00 b4=00/06/07/0c/11/13/20/21/23/29 还没解）。

## 5. xnnl / dwConvOpti 侧的参考信息

- libxnnl **只选择** `dwConvOptiK1x1C128/C256/Stride2`（dwconv.cpp 分支 0x58e308-0x58e34c：
  ctx+0x1e8 (=C?) < 0x81 → C128@0x31963 else C256@0x1dcd8；ctx+0x1ec (stride) ==1 → 前者，
  否则 Stride2@0x36799；设 ctx+0xa0 内核名后调 vtable+0x10）。**没有 dwConvGeneral 的选择
  路径**（全库字符串只在 ELF 段名 "dwConvGeneral" 出现）。
- xnnl 对 depthwise 只接受 dtype=FLOAT；f16/i8 由 libxnnl 返回 status=2（见
  `notes/xnnl-dwconv-probe.md`）。xnnl 跑 f32 depthwise 输出也是垃圾（非确定性），但
  shim 抓到了一次完整 AddKernelNode（见下）。
- shim（LD_PRELOAD `libconvdump.so`）抓到 dwConvOptiK1x1C128 的 29 参（C=16,H=W=16,K=3,pad=1,stride=1,f32）：

```
p0=outVA(0x45d000) p1=inVA(0x456000) p2=wVA(0x45a000) p3=0
u32 p4..p24 = [0,1,1,256,3,3,1,256,16,1,1,1,1,1,1,1,256,256,3,3,0,8]
p25..p28 = 4×64B raw struct（type=1），字段字节：
  word0 低字节 0x1b/0x3b/0x5b/0x7b（fmt 3=f32 + gid 0..3 + flags），byte2=0x40, byte3=0x04
  dims @0x08/0x0e/0x1a/0x22：p25/p26=(16,1,1)，p27/p28=(16,256,1)
  byte0x14=0x01；bytes0x15..0x19 = 0x000000/0x010000/0x020000/0x030000（不是内存 VA）
```
- 64B TMA-LS 结构是 libxnnl 的 `MIBoxTmaLsArgsInit`（wrapper+0x128，经 sub_576df0）生成的：
  Q0 = fmt(3b)|arg2<<3|arg3(gid)<<5(16b)|arg4<<21|arg5<<22(2b)|arg6<<24|arg7<<25|
  stack[0]<<26|stack[8]<<27|stack[0x10]<<28(4b)|stack[0x18]<<32(32b)；
  Q1 = u16[P0],u16[P0+4],u16[P0+8],u16[P1]；Q2 含 u16[P1+4],u16[P1+8],byte[P1+0xc]<<32,[sp+0x30]<<40；
  Q3/Q4/Q5/Q6 由 P2..P5 的 u16 维度填；Q7=[sp+0x60]&0xfffff。
  xnnl 给卷积的 64B 结构里 [sp+0x30] 是低 24 位地址+[sp+0x38] 高 16 位的 VA（convSplitHW 里能
  看到真实 0x456000），而 dwconv 是 0x000000/0x010000/… 的“槽号”样式 → 需确认 TMA-LS 描述符
  VA 到底从哪来（也可能需 L2B/UMD 设置）。
- raw 直跑 Opti：p0..p5 的多种变体（in/out/w 归零、VA 填 0x456000 等）均**不写 out**：
  可能原因：64B 结构字段语义未全对（0x15..0x19 不是 VA）、需要 dsmem 16KB 参数区或
  TMA-LS UMD 初始化、dispatch/block 几何与本 kernel 约定不同（其 block=512, shared=0）。

## 6. f16 判断与替代路线

- **dwConvGeneral**：反汇编没有 f16 add/mul（0x600/0x01 等），VMEM 以 b4=00 读 f32（4B/ lane），
  0x602/01 是 f32 add，OP40 最可能是 f32 乘加；xnnl 也只为 depthwise 接受 FLOAT。→ **f16
  3x3 depthwise 不能靠 dwConvGeneral 实现**。
- **dwConvOpti**（TMA）是唯一带 TMA 的 depthwise（k_info=0x7，TMA fmt 字段可设）路径；其 64B
  结构里 fmt=3 是 f32，是否支持 f16（fmt=2）未知，但拿到正确参数打包前无法验证。
- **替代路线**：
  1. convSplitHW（已验证 raw f16/i8 EXACT）能否通过设置 group 字段做 depthwise：需查 convSplitHW
     的 56B 配置结构（`notes/xmnpu-conv-raw.md` §5）与 xnnl 拒绝 group=2 的位置，确认内核是否
     支持 group>1（host 侧校验还是 kernel 不支持）。
  2. 自研软件 conv（`notes/xmnpu-conv-feasibility.md`）：3x3 depthwise / 1x1 用 tile 内核
     （512 宽）实现，f16/i8 均可行，但需要通道重排（im2col/gather 缺失）与多 tap 累加；
     每 tap 一次 512 宽乘加，3x3 每像素 9 次向量乘加（f16 需 0x600 运算验证）。
  3. 若只要求 f32 depthwise：dwConvGeneral raw 可直接用（但 y 坐标问题需先解，见 §4.2）。

## 7. 待办 / 后续探针清单

1. 解 y 坐标来源：反汇编 0x0140..0x0220 的 d00 系统寄存器序列；试 `dispatch` 更高维或
   `base_thdblk_id`/`block` 其它轴；试在 plan 里给 node 设 `grid`/`thdblk` 其它字段；
   试把 in/out 指针按 y*W*C*4 偏移，w 不动，看输出是否=下一行；试 p15/p17/p18/p13/p14 与
   非零 p4/p10/p11 组合。
2. p5 的真实语义（1 正常、>1 挂死、0 退出）：看 0x98 的 d00/11 与 BR 条件（d4c/d44 的
   reg 0xfa/0xf7 条件位）；试 p5=1 时改 p17/p18 是否影响迭代。
3. p4/p10/p11/p13/p14/p17/p18 逐一用 one-hot 输入/权重/输出（多像素）细测；p11=256 疑
   "输入元素步长"、p18 疑 "输出元素步长"。
4. dwConvOptiK1x1Stride2（stride2 版本）与 C128/C256 的参数规律：需要先解 TMA-LS 64B
   结构与 p0..p3 的关系；试 p0..p3 直接给 in/out/w 的 VA（0x456000 等）而 64B 结构 0x15..0x19
   填 VA，或让 host xnnl 跑一次成功的 f32 depthwise 用 shim 对照（目前 xnnl f32 是垃圾，
   需查为何：L2B size 0？VA 分配？dispatch？）。
5. 验证 convSplitHW 是否支持 group>1（替代 f16 depthwise 路线）。
6. 把 `tools/xmnpu_dwconv_raw.py` 的参考实现补上多行（y>0）与 f16 转换；整理 `/tmp/dwraw`
   探针草稿为正式用例。

## 8. 相关文件

- 内核/ABI：`artifacts/mac-analysis/kernels/elf25_dwConvGeneral.elf`、
  `artifacts/xnnl/kernel_abi_all.json`（entry elf25）、`notes/o3-npu-symbol-audit.md` §34、
  `notes/o3-npu-conv-fusion.md` §86、`notes/xnnl-reverse.md` §80-83、`notes/xnnl-dwconv-probe.md`。
- 工具：`tools/npu/src/xmnpu_kgraph_run.cpp`（宿主 plan runner）、`tools/xmnpu_kgraph_test.py`
  （adb/devlock 封装范例）、`tools/xmnpu_conv_raw.py` / `notes/xmnpu-conv-raw.md`（convSplitHW
  参考）、**本任务新增 `tools/xmnpu_dwconv_raw.py`**。
- 设备：`/data/local/tmp/fsr4_npu/dwraw/`（elf25_dwConvGeneral.elf、plan、in/w 数据）、
  `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run_kc`（带 --in-file 的 runner）。
- 草稿证据：`/tmp/dwgen_disasm.txt`（dwConvGeneral 完整解码）、`/tmp/dwopti_c128.txt`
  （Opti C128 解码）、`/tmp/dwraw/c*.py`（探针脚本）、`/tmp/dw_shim_run.txt`（shim 抓包）。
