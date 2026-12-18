# xmnpu ISA：浮点↔整数转换 / 量化 / 取反 / clamp（kc-isa3-quant）

日期：2026-12-17（真机实验持 `flock -x 0` 锁，`timeout 12`，全部返回 StreamSync=0，无挂起/重启/超时）
探针：`/tmp/kc-isa2/p5/q6.py`、`q7.py`、`q8.py`、`q9.py`（设备侧 ELF `q6.elf`–`q9.elf` 在 `/data/local/tmp/fsr4_npu/xmnpu/`）
可复用编码/配方：`tools/xmnpu_quant_ops.py`（`recipe_*`，自检通过）
前置阅读：`notes/xmnpu-isa-vmem-alu.md`（§5 模板、§9 标量/分支、§10 f16/clamp）、`notes/xmnpu-multiblock.md`（ALU 表、bit22）、`notes/xmnpu-asm.md`

## 0. 速查结论（置信度：★=真机数值验证，☆=静态/推断）

| 语义 | 编码 | 字段 | 置信 |
|---|---|---|---|
| f32 → int32 **rint**（round-to-nearest-even） | `0x756 b4=0x0c` | `low[15:12]=src, low[7:0]=mode(0x100 正常)`，dst=reg | ★ |
| int32 → f32 | `0x758 b4=0x0b` | 同上 | ★ |
| f32 min / max | `0x602 b4=0x02` / `0x03` | `low=(srcB<<12)\|(mode<<8)\|srcA`，mode=1；常数必须是 **f32 位型** | ★ |
| int32 min/max（裸位型） | `0x602/1d`=S32 MIN、`1f`=S32 MAX、`1c`=U32 MIN、`1e`=U32 MAX | 同上；常数用 **int32 位型** | ★ |
| f32 sub | `0x602/01` + `low bit22 (0x400000)` | 翻转 srcB：`y=a-b` | ★ (kc-tiler) |
| f32→f16x2 pack | `0x602 b4=0x0a` | `lo=f16(srcA), hi=f16(srcB)` | ★ (kc-isa2 §10) |
| f32 ADD/MUL | `0x602/01` / `0x602/00` | mode=1 | ★ |
| 一元 f32：ABS=`702/0a` NOT=`702/05` | `0x702 low=0x100\|src` | f16 对应 `0x700/0a`(ABS) | ★ |
| VMEM 混合宽度 | load `0x800 b4=0x00` 4B / store `0x820 b4=0x30,b3=1` 1B | low[7:0]=地址 sreg 号 | ★ |

**量化最小配方（真机通过）**
```
f32 clamp → 756/0c (rint) → u8 store(820 b4=0x30)
u8 : clamp [0.0f(0x00000000), 255.0f(0x437f0000)]  → out[4i] = [02,02,00,ff,00,00,01,ff,ff,fe,00,00]
i8 : clamp [-128.0f(0xc3000000), 127.0f(0x42fe0000)] → out[4i] = [02,02,fe,7f,80,00,01,7f,7f,7f,fd,80]
```
（输入 12 个 f32：2.5, 1.7, -1.5, 300, -200, 0.4, 0.6, 256, 255, 254.5, -2.7, -128；输出为 u8/i8 两补码低字节，`out[4i]` 稀疏因 4B load 与 1B store 共享 stride s6=4。）

## 1. 方法（copyKernel 骨架 + post_sync 钩子）

内核用 `xmnpu_asm.copykernel_asm(elem_bytes=4, post_sync=[...])` 生成：4B load 到 v0，`post_sync` 插在 load 的 `sync()` 之后、store 之前，最后 store（4B 或 patch 成 1B）。参数 `make_arg([0,2,4], dtype=3)` = (out ptr, in ptr, u64 n)；stride 固定 4B/轮（`s6`）。设备侧：

```
cd /data/local/tmp/fsr4_npu/xmnpu
export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64
timeout 12 ./xmnpu_elf_run --elf q8.elf --kernel f32q_u8 \
  --arg ptr:out:512:zero --arg ptr:in:512:zero --arg u64:12 \
  --in-file in:in --dump out:64
```
（整条包在 `su -c "({ flock -x 0; ...; } 0< /data/local/tmp/fsr4_npu/.devlock)"` 里。）

**坑（实测）**
- **不要写 s10**（copyKernel 循环哨兵 `s10=0xFFFFFFFF`；q6 里 `movi_s(10,255)` → StreamSync=10、5805ms 挂死）。s11/s12/s13 每轮被 `movi_s_short` 重写；s1/s6/s7 也不稳定（见 xmnpu-isa-vmem-alu.md §9.5）。
- 长延迟 op（`756/0c`、`758/0b`、`602/*`）之后至少 `sync() + nop() + sync()` 再 store；两个依赖 602 op 之间也插 `sync()`（q7 连续 602/02→602/03 行为异常；q8 后加 sync 后正常）。
- 常数必须分清域：602/02、03（f32 min/max）用 **f32 位型**；602/1c–1f（U32/S32 min/max）用 **int32 位型**。q7 用 `movi_v(1,255)`（0x000000ff = 3.6e-43）当 f32 用，导致“上限 127、负→0”的假结果。

## 2. 浮点↔整数转换（真机 q6）

输入 f32 → 输出 int32（4B/4B，`post_sync=[756/0c r0 low=0x100, sync]`）：

| in f32 | 2.5 | 1.7 | -1.5 | 300 | -200 | 0.4 | 0.6 | 256 | 255 | 254.5 | -2.7 | -128 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| out int32 | 2 | 2 | -2 | 300 | -200 | 0 | 1 | 256 | 255 | 254 | -3 | -128 |

→ **round-to-nearest-even**（0.4→0、0.6→1、2.5→2、-1.5→-2、254.5→254），非截断、饱和到 int32；**无饱和夹取**。

反向 `758/0b`（int32 → f32）：in ints [7,-2,0,1,300,-300] → [7.0,-2.0,0.0,1.0,300.0,-300.0] ★。

静态对照（stock `quantPerLayer__halffloatfloatint8_t` / `quantPerLayer*`）：尾部 `702/02 r1=0x7fff; 602/1d r0 low=0x1100; 702/02 r1=0xffff8000; 602/1f r0 low=0x1100; 602/16 r1 low=0xe010; 756/0c ...` → **在 rint 之后用 1d/1f 夹 int16**，与 q9 的 int min/max 结论一致（702/02 是 movi_v：`low` 数值，`reg` 目标 vreg）。

## 3. clamp（f32 域 / int32 域）

- **f32 域**：`602/02`=min(v[srcA], v[srcB])、`602/03`=max(...)。q8 的 f32 clamp + rint + u8 store 结果全部正确（见 §0）。
- **int32 域**（q9，先 756/0c 转 int32，再用裸 int 常数）：
  - `602/1f low=0x1100`（S32 MAX，v1=-128）→ [2,2,-2,300,**-128**,0,1,256,255,254,-3,-128]（只钳下界）★
  - `602/1d low=0x2100`（S32 MIN，v2=127）→ [2,2,-2,**127**,-200,0,1,**127**,**127**,**127**,-3,-128]（只钳上界）★
  - `602/1e`（U32 MAX，v=0xffffff80）→ 全 -128（0xffffff80 为无符号最大）★
  - `602/1c`（U32 MIN，v=0x7f）→ 全 127 ★
  ⇒ 与 kc-asm 表一致：**1c U32 MIN、1d S32 MIN、1e U32 MAX、1f S32 MAX**（int32 裸位型，非 f32）。
- 若在 f32 域 clamp 后转 rint（推荐做法，stock 也是先转再夹），u8/i8 量化配方见 §0。

## 4. 0x600 f16 补充与 bit22（待/已确认）

- kc-tiler 已确认 `602/01` low bit22 翻转 srcB：`y=a-b`（f32）；同一规则在 `0x600`（f16）的 `600/01` 上**预期同构**，但**本次未单独实测**（未列在 q6–q9）；`602/02` min 在 bit22 下不变、`602/03` max 不变（multiblock 表）。
- 0x600 b4 表（kc-isa2 §10）：00=f16 MUL、01=f16 ADD、02=f16 MIN、03=f16 MAX、0b=MIN、1a=int16 SUB、1e/1f=MAX、30/31 透传 srcA/srcB；**0a/12/13 仍未解**（0a=f32→f16x2 pack 是 602 的；600/0a 未单测）。
- 602 b4=0x32（>>8?）**未实测**：q6 之前的“602 b4=32–3f 全扫”中多为 0/StreamSync=14，未见 >>8 证据；0x32 语义保持**未解**。

## 5. 否定/未解结果（如实记录）

| 候选 | 测试 | 结果 |
|---|---|---|
| 602 b4=04–09（量化/round/mul?） | kc-isa2 全扫 + 本次未再测 | **04–09 对 f32 输入返回 0**（不改变 vreg/不力）；09 曾有异常表现未复现 → 未解 |
| 602 b4=21–2e、32–3f | 全扫 | 21–2e: 0/StreamSync=14 混合；32–3f: 0 或流同步 → 无转换语义证据 |
| 4c2 / 442 转换候选 | 静态频次高（442:1.3 万次；4c2:1.8 千），多为 DMA 标记位 | 本次未真机验证；语义仍属 **未解**（与 multiblock 一致：4c2 是 marker/descriptor） |
| 758/0b 以外 f32→f16 转换 | — | 仅 `602/0a` pack 已验证；f16→f32、f32→f16 单独（非 pack）**未解** |
| d00 标量 ALU | kc-isa2 §9 全扫 | 未解（b4=0x21 部分 X 值有 OR/MAX 疑似；地址算术仍不能用） |
| SFU（exp/rsqrt/div） | 语料中 `0xd10`/`0x118`/`0x710` **不存在**；正则家族 0x700/0x702 已是一元（abs/not/exp/sigmoid/...） | 超越函数由 0x702 b4 表承担（kc-isa2 §10）；**除法/倒数**未验证（用 f32 mul 或 1/x 手算、或用 702 表未覆盖的 b4 待测） |
| 0x512/524 | kc-isa2 §9.3 | 搬运（512=v[low[15:12]]、524=v[low[7:0]]），非转换/ALU |
| 0x602/0b 是否 min | kc-asm 修正 | 0b = MIN（f32/整型？以 kc-tiler 表为准）；本次未独立复测 |

## 6. stock 对照：量化类内核

- `quantPerLayer__halffloatfloatint8_t` 80 词：load(800/00) → `702/02 r1=0x7f` → `602/1d`… 等等；完整反汇编见 `notes/xmnpu-isa-vmem-alu.md` 与 `/tmp/kc-isa2` 探针。核心：**756/0c (f32→int) + 602/1d/1f (S32 夹) + store 820 b4=0x30(1B) / 0x50(2B)**。
- `quantPerLayer__halffloatint16_t` 用 0x7fff/0xffff8000 夹 int16，与 q9 的 1d/1f 一致。
- 量化参数（scale/zero point）来自 `d20/01` movi_s 与 `602/00/01` 的 f32 乘加；**f32→int 的 rint 用 756/0c**，无“截断模式”编码被找到。

## 7. 给 kc-asm / 编译器的配方（tools/xmnpu_quant_ops.py）

- `recipe_f32_to_s32()`：f32→int32 rint（4B/4B）
- `recipe_s32_to_f32()`：int32→f32（4B/4B）
- `recipe_quant_u8(lo=0.0, hi=255.0)`：f32→u8，`out[4i]` 稀疏（因 shared stride）；要连续 u8 输出需改循环（参考 stock quantPerLayer 的独立步长写法）
- `recipe_quant_i8()`：f32→i8
- `recipe_clamp_s32(lo, hi)`：f32→int32 rint→S32 clamp（`602/1d/1f`，常数裸 int32）
- `recipe_clamp_f32(lo, hi)`：f32 clamp（`602/02/03`，常数 f32 位型）
- 设备侧 runner 命令：`python3 tools/xmnpu_quant_ops.py --cmd`

**工具配方复测（16:51，用 `quant_tool.elf` 从 tools 直接生成，真机 ss=0）**
- `quant_u8` 输出 hex `02000000 02000000 00000000 ff000000 00000000 00000000 01000000 ff000000 ff000000 fe000000 00000000 00000000` ✓
- `quant_i8` 输出 hex `02.. 02.. fe.. 7f.. 80.. 00.. 01.. 7f.. 7f.. 7f.. fd.. 80..` ✓
- `clamp_s32(lo=-32768,hi=32767)` 输入 [100000,-100000,40000,-40000,32767.4,-32768.6,0,300] → **[32767,-32768,32767,-32768,32767,-32768,0,300]** ✓（先 rint 再 S32 min/max）
- `f32_to_s32` 与 q6 结果一致 ✓；`quant_u8`/`quant_i8` 的 kernel text 与 q8 已验证 ELF **逐字节相同**。
- 提醒：`quant_u8/quant_i8` 的 1B store 与 4B load 共享 stride → out 稀疏（out[4i]）；连续输出需独立步长（见 §8.1）。

## 8. 下一步建议

1. **连续 u8 输出**：找拍/图形内核中 load 4B/store 1B 不同步长的写法（quantPerLayer 的循环：load stride 4、store stride 1）；或验证 0x820 的 b5l/b6l 是否携带“输出 stride”。
2. **f16 转换**：`600/0a`（f16→f32？）与 `602/0a` pack 的逆运算、f16 rint（756/0e? 或 600/1?）。
3. **饱和**：u8/i8 转换无饱和（0xff 存成 0xff、-128 存成 0x80 只是低字节截断）；放置/量化需要先 f32 clamp（已可用）或找饱和版 756/758 b4。
4. **SFU 除法**：0x702 b4 表中未覆盖的 b4（0x08/0x09/0x0c/0x0d/0x0e/0x0f/0x10/0x13/0x15/0x19）在 stock 中不出现，可能没有除法；建议检查 DumpKernel/Demo 中是否有 `702/0b` 等非常规用法。
5. bit22 的 f16 600/01 实测（一行实验）与 602/32 >>8 实测。

## 9. 文件

- 探针：`/tmp/kc-isa2/p5/q6.py`（转换 + u8 挂死教训）、`q7.py`（f32 min/max 常数位型陷阱）、`q8.py`（量化配方正确版）、`q9.py`（int32 min/max）。
- 编码/配方：`tools/xmnpu_quant_ops.py`（依赖 `tools/xmnpu_asm.py`；不改 kc-asm 的文件）。
- 本文：`notes/xmnpu-isa-quant.md`。

## lead 补注（2026-12-17 16:56，真机反例）
- `recipe_clamp_f32` 的内核在本机 6 节点图（quant.elf:clamp_f32）里对负值未钳到 0：
  输入 2.5,1.7,-1.5,300,-200,0.4,0.6,256,255,254.5,-2.7,-128,0.5 输出中 -1.5/-200/-128 保持原值，
  300/256/255/254.5→6（min(.,6) 生效）；而 quant_u8/quant_i8（同 movi_v+min+max 配方）正常钳 0。
  未定位差异；图编译器改用 kc-asm 的 clampFmaF32Kernel(scale=1,bias=0) 实测正确。若要用
  `recipe_clamp_f32`，需先查清（可能 movi_v(2,0.0) 在 4B-store 内核中被覆盖/未写入）。
