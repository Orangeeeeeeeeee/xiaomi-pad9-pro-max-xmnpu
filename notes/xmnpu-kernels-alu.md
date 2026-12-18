# xmnpu 向量 ALU 内核集与 0x602/0x600 语义（kc-asm）

日期：2026-12-17（15:35–16:15）  时间线：tree-ac58dd6671a9e29b
任务：kc-isa-simple（对应 lead 的 `kc-kernels-simple` 续：向量 ALU 与 u8 clamp/relu/quant/打包验证）
状态：**完成**。独立脚本 `tools/xmnpu_kernels_alu.py` + `artifacts/xmnpu/kernels/asm_alu.elf`：
**23 个内核**真机 **23/23 PASS**（Out 4096B 逐字节 + runner fnv64/changed 双重校验，全部 StreamSync=0 DeviceSync=0）。
未改动 `tools/xmnpu_kernels_tile.py`（kc-tiler 负责）、`artifacts/mac-analysis/kernels/` 原文件及 kc-isa2 的 `notes/xmnpu-isa-vmem-alu.md`。

## 1. 交付物与复现

| 文件 | 说明 |
|---|---|
| `tools/xmnpu_kernels_alu.py` | 独立 ALU 内核生成/验证脚本：`--selftest`（本地编码/布局断言）、`--build`、`--verify`（push+flock 真机对拍 23 例）、`--only a,b` |
| `artifacts/xmnpu/kernels/asm_alu.elf` | **19120 B**，md5 `0573e5a529e4c8e98a418921324bf86d`，module `xmnpu_alu.mida`，23 内核 |
| `tools/xmnpu_asm.py`（kc-asm 维护） | `vec_binary`(602)、`vec_binary_600`(600)、`vec_binary_s`(602 mode=0 sreg)、`vec_unary`(702 f32)、`vec_unary_f16`(700/02)、`movi_v`/`movi_s` 等 |
| `/tmp/kc-asm-alu/probe_{clamp,clamp2,clamp3,clamp4,m0,m0b,m0c,m0d,m0e}.py` | 定位探针（vreg 数、1b/1c/1d/1e/1f 六组输入对、mode=0 sreg 矩阵 31 例） |

```bash
cd "…/小米Pad项目"
python3 tools/xmnpu_kernels_alu.py --selftest   # xmnpu_kernels_alu selftest: OK (23 kernels)
python3 tools/xmnpu_kernels_alu.py --verify     # build + push + 真机 23 例对拍
# 结果: xmnpu_kernels_alu verify: 23/23 PASS
```

真机模板（脚本内自动化；设备 `192.168.233.158:5555`，目录 `/data/local/tmp/fsr4_npu/xmnpu`，锁 `/data/local/tmp/fsr4_npu/.devlock`）：

```bash
adb -s 192.168.233.158:5555 shell 'su -c "({ flock -x 0;
  cd /data/local/tmp/fsr4_npu/xmnpu;
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64;
  timeout 12 ./xmnpu_elf_run --elf asm_alu.elf --kernel clampU8Kernel \
    --arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300 \
    --dispatch 1 --block 128 --traversal 1 --out-file out:alu_clampU8Kernel.bin;
} 0< /data/local/tmp/fsr4_npu/.devlock)"'
```

所有内核统一 3 参数签名（arg slots 0,2,4；dtype=3；`sreg=16, vreg=16`）：
`--arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300`，输入模式 `in[i]=(37*i+11)&0xff`，out 初值 0x55。
输出长度：u8 内核 300B；f16 600B；i32/f32 1200B；其余仍 0x55。全部内核 prologue 沿用 copyKernel 骨架（`copykernel_asm`）。

## 2. 23 个内核真机结果（--verify 实测）

| 内核 | 语义（len=300） | 编码 | fnv64 | chg | out md5 (4096B) |
|---|---|---|---|---|---|
| `i32AddKernel` | out[i]=10+20=30（忽略 in，i32） | 602/14 v0=10,v1=20 | `ccc4e39cbb2591f3` | 1200 | `f050212e9677872007cfb0d7ccd4515e` |
| `i32SubKernel` | out[i]=10-20=-10 | 602/1a | `fbe4bb9cf5fabc23` | 1200 | `5823b4a8119245cfeb3dba1a3e3aa695` |
| `i32MulKernel` | out[i]=10*20=200 | 602/0e | `276c3885427666f3` | 1200 | `232bddaaefb433dd5007c48ca54eada8` |
| `i32MinKernel` | out[i]=min_u32(10,20)=10 | 602/1c | `5ed478b001093ab3` | 1200 | `2a524237e52169d5251e96f0e2e24e13` |
| `i32MaxKernel` | out[i]=max_u32(10,20)=20 | 602/1e | `d4b94f88a0941ab3` | 1200 | `a4189b4f24225381e313bbe0baed3952` |
| `f16AddKernel` | out[i]=2.0h+3.0h=5.0h(0x4500) | 600/01, elem=2 | `5e292a39bd561a1b` | 600 | `f67dc94f23a3b327cdaf73b3180660a4` |
| `f16MulKernel` | out[i]=2.0h*3.0h=6.0h(0x4600) | 600/00, elem=2 | `837e5b991e1b9a8b` | 600 | `6a76591369d65735ccde9a578483c5fc` |
| `f16MinKernel` | out[i]=min(2.0h,3.0h)=2.0h(0x4000) | 600/02, elem=2 | `1d77896c43c3b12b` | 600 | `947a78bbbdf3ff724aa3e1b35af2efa8` |
| `f16MaxKernel` | out[i]=max(2.0h,3.0h)=3.0h(0x4200) | 600/03, elem=2 | `3c1b46ee921ae84b` | 600 | `191bfb8b343dd1b941fc052cc7c27af8` |
| `clampU8Kernel` | out[i]=min_u32(max_u32(in[i],0x20),0xC0) | 602/1e + 602/1c（v1=0x20,v2=0xC0） | `028fc94595855ab5` | 298 | `5acedc6e32a6877c91ed00d4b8f023c7` |
| `mulU8Kernel` | out[i]=(in[i]*3)&0xff | 602/0e v1=3 | `b096c268119e9c1f` | 298 | `11e2bdc35fe663e1017a1adb281fba27` |
| `reluU8Kernel` | out[i]=max_u32(in[i],0x20) | 602/1e v1=0x20 | `5acbebf932e149ab` | 298 | `f0728a7fba654597509c0a93180a177b` |
| `subF32Kernel` | out=2.0f-3.0f=-1.0f(0xbf800000) | 602/14 翻符号 + 602/01 加 | `b2a183bd077e5f93` | 1200 | `354527e07a108ec5e7fc57243c876f44` |
| `negF32Kernel` | out[i]=-in[i]（f32 符号位翻转） | 602/14 v0+0x80000000 | `f6c66e12575cbfa3` | 1195 | `320127fc844cda6d133710483f23a223` |
| `reluF32Kernel` | out=max_f32(-2.0f,0.0f)=0.0f | 602/03 v1=0 | `c2c6d31cf64dcd73` | 1200 | `03f568485fa9ca740a6a212f53a836b5` |
| `relu6F32Kernel` | out=min_f32(max_f32(7.0f,0),6.0f)=6.0f | 602/03 v1=0 → 602/02 v2=6.0 | `53f81860d67b7a73` | 1200 | `0dc92b6fdf376595cb966de70c89ac21` |
| `clampF32Kernel` | out=min_f32(max_f32(2.5f,1.0f),2.0f)=2.0f | 602/03 v1=1.0 → 602/02 v2=2.0 | `eb972f52befba573` | 1200 | `53cb1aa93ba9454e710451499fea6079` |
| `relu6F16Kernel` | out=min_f16(max_f16(7.0h,0),6.0h)=6.0h | 600/03 v1=0 → 600/02 v2=6.0h | `837e5b991e1b9a8b` | 600 | `6a76591369d65735ccde9a578483c5fc` |
| `subF16Kernel` | out=2.0h-3.0h=-1.0h(0xbc00) | 600/00 v3=3.0h*(-1.0h) → 600/01 | `02d6ecb269f55a4b` | 600 | `f9c12d6e48996f3c22d28f51280371ed` |
| `i16SubKernel` | out=0x4000-0x4200=0xFE00（int16 打包 SUB） | 600/1a | `693724b39ca0e2ab` | 600 | `85e1c6dcbc61e3824f6b2c78bc87af16` |
| `packF32F16Kernel` | out=(f16(3.0f)<<16)\|f16(2.0f)=0x42004000 | 602/0a | `8263dd520dd22ab3` | 1200 | `ea83b57ecd3139f0a4ab13e5056eb8a4` |
| `packLow16Kernel` | out=(0x4444<<16)\|0x2222=0x44442222 | 602/0c | `352937d9f7564b73` | 1200 | `420963e49fb5985a0538cf6e4e181c20` |
| `absF16Kernel` | out[i]=abs_f16(in[i])（清每 lane 符号位） | 700/0a（f16 unary ABS） | `61339f81747d34a3` | 597 | `e362263ee3bd53a2e672b713d4723888` |

说明：f16/f32/i32 常量内核用 `replace_load=movi_v(0, va)` 忽略输入（验证二元 ALU srcB=v1 常量）；
`clampU8Kernel`/`mulU8Kernel`/`reluU8Kernel`/`negF32Kernel`/`absF16Kernel` 走真实 load→ALU→store 数据路径（输入相关期望）。
每个 602/600 后都有 `sync()`；连续两个 ALU 之间也各有 `sync()`。所有模式均为 **mode=1（vreg 操作数）**。

## 3. 0x602 / 0x600 字段布局与子操作（融合 kc-isa2 §10 + kc-asm 实测）

字段：`word(op=0x602 或 0x600, b4=子操作, low=(srcB<<12)|(mode<<8)|srcA, reg=dst, b5l=0xF)`。
- **mode=1（推荐）**：`v[dst] = op(v[srcA], v[srcB])`，srcA/srcB 均为 vreg 号（0..15，受 vreg 声明数限制）；`low[31:16]` 未用（本脚本恒 0）。
- **mode=0**（kc-isa2 §10.1）：`v[dst] = op(s[srcA], v[srcB])`，srcA 为 sreg #；copyKernel 骨架内**不推荐**（s4/s5 等状态寄存器陷阱，见 §4.6）——本脚本已全部改为 mode=1。
- `0x600` 与 `0x602` 同字段布局（`0x600` 为 f16/16-bit 家族，内存用 2B 元素 b4=0x50、s6=2）。

修正后的 b4 表（i32 6 组输入对 (10,20),(20,10),(0xC4,0xC0),(0xFFFFFFFF,5),(5,0xFFFFFFFF),(0x80000000,1)）：

| b4 | 结论 | 证据（out=op(srcA=v0,srcB=v1)） |
|---|---|---|
| 0x00 / 0x01 / 0x02 / 0x03 | f32 MUL / ADD / MIN / MAX（602 家族） | 2.0/3.0→6.0/5.0/2.0/3.0（kc-isa2）；本脚本 f32 常量/动态用法通过 |
| 0x04–0x09 / 0x0a | 0x0a = f32→f16x2 pack：`(f16(srcB)<<16)\|f16(srcA)` | packF32F16Kernel 0x42004000 ✓；04–09 对 f32 输出 0 |
| 0x0c / 0x0d | 低16打包：`(srcB[15:0]<<16)\|srcA[15:0]` | packLow16Kernel 0x44442222 ✓ |
| 0x0e..0x11 | int32 MUL | 10*20=200 ✓ |
| 0x14..0x19 | int32 ADD | 10+20=30 ✓；0xC4+0xC0=0x184 ✓（movi_v 零扩展正数） |
| 0x1a | int32 SUB | 10-20=-10 ✓ |
| **0x1b** | **恒返回 srcA（不是 MIN！）** | 6 组全等于 srcA |
| **0x1c** | **U32 MIN（无符号）** | 6 组全符合 ✓ |
| **0x1d** | **S32 MIN（有符号）** | (0xFFFFFFFF,5)→0xFFFFFFFF；(5,0xFFFFFFFF)→0xFFFFFFFF；(0x80000000,1)→0x80000000 ✓ |
| **0x1e** | **U32 MAX（无符号）** | ✓ |
| **0x1f** | **S32 MAX（有符号）** | (0xFFFFFFFF,5)→5；(5,0xFFFFFFFF)→5；(0x80000000,1)→1 ✓ |
| 30 / 31 | `v[dst]=v[srcA]` / `v[srcB]`（pass-through） | kc-isa2 §10.3 |

- 之前 `i32MinKernel` 用 0x1b 能“PASS”是巧合：测试输入 (10,20) 时 srcA=10 恰等于 min；已改用 **0x1c**（输出不变，语义正确）。
- **0x600 f16 家族实测**：b4=00 MUL、01 ADD、02 MIN、03 MAX（2.0h/3.0h → 6.0/5.0/2.0/3.0h）；kc-isa2 §10.2：0b MIN、1a int16 SUB、1e/1f MAX、30/31 pass；本脚本 relu6F16/subF16/i16Sub 通过。
- **无硬件 f32 SUB**（kc-isa2）：`a-b = (-b)+a`，用 `v2=movi_v(0x80000000); 602/14 v2=v2+v1; 602/02?` → 本脚本 `subF32Kernel` 配方：`602/14 v2=v2+v1(3.0f)=0xC0400000(-3.0f)`；`602/01 v0=v0+v2` = -1.0f ✓。
- **f16 SUB**：无 600 SUB 时用乘 -1.0h 翻符号再 600/01：`600/00 v3=v2(3.0h)*v1(0xBC00=-1.0h)` → `600/01 v0=2.0h+v3=-1.0h` ✓。
- clamp/relu 配方（推荐 vreg 常量）：`max`→602/03（f32）/600/03（f16）/602/1e（u32）；`min`→602/02（f32）/600/02（f16）/602/1c（u32）。**u8 用 32-bit 无符号 min/max 对字节加载值零扩展后运算，结果低 8 位正确**（clampU8/reluU8/mulU8 真机通过）。
- `0x602/1b` 真语义仍未知；`0x602/04..09, 12,13, 20, 24,25, 30–34` 与 f32 SUB 未解（kc-isa2 已列）。

## 4. 关键陷阱（真机血泪）

1. **vreg 声明数**：`kernel_def(..., vreg=2)` 只声明 v0/v1；`srcB=v2` 时 **StreamSync=14 且 ALU 不生效**（probe2：修前 14，`vreg=16` 后同一 ELF/指令流正常）。凡使用 vN 须 `vreg > N`；本脚本统一 `vreg=16`。
2. **load 之后 `movi_v(0,const)` 不覆盖 v0**（load 结果胜出）：常量内核必须用 `replace_load=movi_v(0, const)`（即直接顶替 0x88 的 VMEM load 字），不能在 `pre_store` 里写 v0。曾导致 subF32/reluF32/i16Sub/subF16/packLow16 等 6 个内核输出错乱（首元素/整段未变）。
3. **packF32F16 早期 bug**：`602/0a dst=reg2` 却 store v0 → 输出原输入；改为 `reg=0, src_a=0, src_b=1` 后通过。
4. **不能把 0x1b 当 MIN**：见上表；u8 clamp/relu 用 0x1c/0x1e。
5. **sync 纪律**：`movi_v` 后到 602 前、602 后到 store 前、两个连续 602 之间都要 `sync()`；本脚本与 `binary_const_kernel` 均遵守。
6. **copyKernel 骨架的 sreg 占用（本会话 probe_m0e，重要）**：在 `copykernel_asm` 生成的循环内核的 `pre_store`（0x90 sync 前）写 sreg 时：
   - **s0**=out 地址（写→输出全 0x55，store 静默丢）；**s2**=in 地址（load 后才被写，本迭代安全）；
   - **s4:s5 像循环计数/流状态**：`movi_s(4,1)`→只写首元素即退出（StreamSync=0 1.04ms）；`movi_s(4,0)`→挂死(StreamSync=14，~5.48s)；`movi_s(5,非0)`→挂死；`movi_s(5,0)`→正常；**不要写 s4/s5**；
   - **s6**=stride（写 1→StreamSync=14 或只写 1 元素）；**s7**、**s10** 写入→挂死；**s1**→StreamSync=10（~3.8s）；
   - **安全可用**：s3、s8、s9、s11–s15（s11/12/13 尾部每迭代会被 0xa/7/7 重写，但 store 前写入有效）；**首选 s3** 或直接 **mode=1 vreg 常量**（无需 sreg）。
   - kc-isa2 `recipe_relu6_f32` 默认 `sreg_zero=3, sreg_six=5`：若放进 copyKernel 骨架会因写 s5 挂死（在其自带 prologue 的 `mkern` 探针内核里可能不同）；建议 s3+s8 或 mode=1。
7. **sreg 存储陷阱（kc-isa2 §9.5，另一维度）**：`movi_s(1,x≠0)` 破坏 s0 地址 store；`movi_s(7,x≠0)` 破坏 s6；s10/s12/s14 不能作 VMEM 地址；s16+ 越界→StreamSync=14。本脚本只用 s2/s0 作地址且不在 store 前改它们。
8. **vreg mode=0 的 sreg 源**：B 操作数仍是 vreg（srcB）；A 可 sreg；但 copyKernel 里 sreg 陷阱多——**统一 mode=1** 最稳。kc-isa2 p30e 用 s23 且 ABI sreg=16 时 StreamSync=14 但值仍正确（越界 sreg 读）。
9. **每个内核恰 1 条 EXIT**；`copykernel_asm` 的早退 d44/循环 d4c 自动回填（不额外插 exit_；kc-isa2 曾因额外 exit_ 多一个 imm 落入 NOP 区挂 3.5s）。
10. **`mk()` 前须调用 `A.kernel_def`**（先 `mk(body)` 再 `mkern` 走完整 prologue）；漏掉 prologue 会“全错”但不一定挂。

## 5. 语料统计（供参考）

`artifacts/mac-analysis/kernels/*.elf`（686 个）中：
- `0x600` b4 分布：00:275, 01:269, 02:8, 03:81, 04:16, 06:45, 07:25, 09:16, 14:22, 24:2, 25:2, 26:2, 27:2, 30:12, 31:22, 33:10。
- `0x602` b4 分布（前几）：01:15697, 14:14968, 00:9317, 30:5715, 31:5280, 33:3272, 03:2676, 15:2209, 1d:1694, 1e/1f 在长尾；0e int MUL 常见。
- 部分 0x600 的 b5l=0（未测）；0x602 常见 b5l=15。

## 6. 未决

- `0x602/1b` 真语义；`0x602/04..09,0a(ll?),12,13,20,24,25,30,31,33,34` 与 f32 SUB 硬件位（kc-isa2 §10 已给 0a/30/31，04–09 对 f32 为 0）。
- `0x600` 在负数/NaN/有符号比较上的 MIN/MAX 语义，及其余 b4（0b/1a/1e/1f 已见 kc-isa2；本脚本只测 00–03）。
- `mode=0` 下 sreg 操作数在 copyKernel 骨架中的安全 sreg 集与 s4:s5 循环状态精确语义（仅知写 s4/s5 危险）。
- `0x512/0x524` 的 low[31:16] 作用、`0x4c2` 语义（见 kc-isa2 §9.3）；VMEM min/max 是否另有硬件（当前用 602/600 取代）。
