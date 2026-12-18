# xmnpu（玄戒 O3 NPU）指令编码逆向草稿（第一版）

日期：2026-12-17
范围：`artifacts/mac-analysis/kernels/elf*.elf` 内嵌 `.mida` 模块的 `.k_text.<kernel>`（64 个非空 ELF，686 个 kernel，542,560 个 64-bit word = 4,340,480 B）
方法：纯静态。word 切分 + 字节直方图 + 跨变体差分（同 op 不同 dtype / 同 dtype 不同 op）+ 资源上限回归（`.k_abi` 的 sreg/vreg 计数 + 分支目标回归到 `d4000001` EXIT word）。
产物：

- `tools/xmnpu_isa.py`：反汇编骨架 / 字段解码 / 统计 / 异常检查 / 差分（见 §8）
- `artifacts/xmnpu/diffs.txt`：变体差分原始证据（每条差异 word 的 `@偏移 原→新` 与字段）
- `artifacts/xmnpu/family_stats.txt`：`--stats` 输出的家族/字段统计快照
- `artifacts/xmnpu/kernels.pkl`：全部 686 个 kernel 的 word 缓存
- `artifacts/xmnpu/xnumd_instr_names.txt`：从 `libxnumd.so` 提取的 ~200 个硬件性能计数器指令类名（见 §7）

**重要限制**：本机无设备，以下结论均为静态推断；标注"推测/待验证"的条目需真机改码验证（§9 给出具体实验）。`notes/xnnl-reverse.md` 已完整解码 ABI（`.k_abi/.k_info/.k_arg`），本文件只讨论指令编码。

---

## 0. 结论摘要

| 结论 | 置信度 |
|---|---|
| 指令固定 8 字节小端 64-bit word；`0xd4000000_00000000` = NOP/填充；`0xd4000001_00000000` = EXIT（每 kernel 恰好 1 条） | 高 |
| `.k_text` 128 B 对齐，尾部用 `d4000000` 补零；分支立即数以 8 字节（1 条指令）为单位 | 高 |
| 顶层按字节分层：`b7`(bits63:56) = 主操作码；`b6`(55:48) = 子操作码 + 寄存器高 4 位；`b5`(47:40) = 寄存器低 4 位 + 辅助 nibble；`b4`(39:32) = 子操作码/dtype/模式；`low32` = 立即数/偏移/打包字段 | 中高 |
| 寄存器字段 `reg = (b6l<<4) | b5h`（bits 51:48 + 47:44），8-bit；用 `.k_abi` 的 sreg/vreg 上限做全语料回归：`0xd20/0xd00/0xc00/0x702 b4=04` 等家族 100% 落在 **sreg** 空间（685/686 kernel，maxr 到 118）；`0x702 b4=01/02、0x602 b4=01/14/30/…、0x512、0x402、0x524、0x758 b4=02` 等 100% 落在 **vreg** 空间 | 中高 |
| `0xd20 b4=01` = `MOVI sreg, imm32`（`low32` 为完整 32-bit 立即数：`0xffffffff`、`0xff`、`0xffff0000`、`0x3f800000`、`0x1000`…） | 中高 |
| dtype/元素宽度字段：`0x702`(b6h=2) vs `0x700`(b6h=0) 对应 f32 vs f16；`0xa00/0xa20/0x800/0x820` 的 `b4`（`0x00/0x50/0x30`）与 `low` byte3（`0x04/0x02/0x01`）= 元素字节数；`0x702 b4=02` 的字节偏移随 dtype 减半（f32 `0x800`→f16 `0x400`） | 中高 |
| 逐元素运算的操作码在 `b4`：`0x702 b4=0a` = ABS，`b4=1b` = EXP（`unaryABSFloat` vs `unaryEXPFloat` 只差这一个字节）；RELU 多出 `b4=03/17` 代码块 | 中高 |
| 分支：`0xd44 b4=02`（`d44f7f02`）= next-PC 基址 `pc+8+imm*8`；`0xd4c b4=02`（`d4cfaf02` / `d4cf7f02`）= PC 基址 `pc+imm*8`；`0xd54 b4=02`（`d5400f02`）= next-PC 基址 | 中（回归到 EXIT 的命中数见 §6） |
| `0xd4c b4=06`（`d4c00f06`，low 恒 0）= 无参控制/块结束；`0xd44 b4=04`（`d4464004`，low 负值 -2401..-415）= 另一类跳转/返回类，未定 | 低 |
| 234 个 kernel 以 `d5400f02` 结尾（无显式 EXIT 收尾），452 个以 EXIT 收尾 ⇒ 允许"落出 `.k_text` 末尾"结束 kernel | 中高 |
| 家族语义映射到 `libxnumd` 的 ~200 个性能计数器类名（SE/VLSC/FMA/CLA/SFU/WS/TBS/AIE） | 低-中（类别级，未逐条对齐） |
| Phase 0 门禁：**静态可改写 + 可手写最小 kernel 的路径已通**（非本子代理完成：`tools/xmnpu_elf.py` 可字节级重建/补丁/新建 ELF，`tools/npu/src/xmnpu_elf_run.cpp` 真机 6/6 selftest PASS）；ISA 层"改码验证"现在是下一步最容易做的实验（§9） | — |

---

## 1. 语料与方法

- 686 个 kernel 的 `.k_text` 长度全部是 128 的倍数；每 kernel 有 `.k_abi`(12B)、`.k_info`(12B)、`.k_arg`(2B×nparams)、DSMEM 符号。
- 统计脚本：`tools/xmnpu_isa.py`（`--stats`、`--fit`、`--diff`、`--suspicious`）；`--suspicious` 对 686 个 kernel 当前 **0 条异常**（0 未知操作码、0 分支越界/未对齐/指到 text 末尾、每 kernel 恰好 1 条 EXIT）。
- 差分对象（全部同名同长度 kernel，仅 dtype 不同）：
  - `unaryABSFloat` vs `unaryABSHalf` / `unaryEXPFloat` / `unaryRELUFloat`（elf56 unary.mida，144 word）
  - `rotateFloat` vs `rotateHalf`/`rotateInt16`/`rotateInt8`（elf06 rotate.mida，112 word）
  - `scatterndF16` vs `scatterndF32` / `scatterndF32` vs `scatterndU8` / `U8` vs `S8` / `U16` vs `S16`（elf07 copyKernel.elf，96 word）
  - `gatherFloat` vs `gatherHalf`、`gatherInt8` vs `gatherUint8`、`gatherHalf` vs `gatherInt16`（elf30 gather，80 word）
  - `cropKernelFloat` vs `cropKernelHalf`/`cropKernelUint8`（144 word）
- 参考内核：`copyKernel`（256 B/32 word，3×u64 参数，sreg=16 vreg=2 dsmem=0）、`DemoAddKernel`（896 B/112 word，3×u64+3×u32，sreg=32 vreg=3 dsmem=128）。

---

## 2. 指令字格式（字段图）

```
 63    56 55    52 51    48 47    44 43    40 39    32 31                 0
+--------+--------+--------+--------+--------+--------+--------------------+
|   b7   |  b6h   |  b6l   |  b5h   |  b5l   |   b4   |       low          |
+--------+--------+--------+--------+--------+--------+--------------------+
  主操作码  子操作码   reg[7:4]  reg[3:0]  辅助/   子操作码   立即数/偏移/打包
           (b6h<<4|b6l = "op" 见下)         默认f   /dtype/模式
```

术语：`op = (b7<<4) | (b6>>4)`（即 b7 + b6 高 nibble 组成的 12-bit 家族号）；`b6l = b6 & 0xf`；`b5h = b5>>4`；`b5l = b5 & 0xf`；`b4h = b4>>4`；`b4l = b4 & 0xf`；`reg = (b6l<<4) | b5h`。

### 2.1 主操作码（b7 高 nibble + b6 高 nibble，12-bit 家族）

全语料 55 个不同主操作码（`--stats` 输出前 20 个见 `artifacts/xmnpu/family_stats.txt`）：

```
702:100083 d00:98562 d20:91464 602:85388 d60:24822 402:21184 512:18311 d4c:16404
c00:16175 758:7351 d40:6225 d44:6212 524:6160 a00:6154 a20:4856 d54:3603 a10:2799
502:2717 f00:2702 740:2548 4c2:2228 d02:2018 756:1868 800:1823 f10:1583 442:1518
700:979 754:971 600:809 744:807 d34:686 820:562 d32:505 d22:493 e42:349 a30:276
482:243 f20:151 604:150 400:113 532:109 f30:100 522:80 742:64 750:62 526:60 404:57
d30:50 d36:47 704:28 606:18 460:16 e41:8 e40:6 e00:3
```

- `b7` 分布（542,560 word）：`70`(101,090) `d0`(100,580) `d2`(91,957) `60`(86,365) `d4`(28,841) `d6`(24,822) `40`(21,354) `51`(18,311) `c0`(16,175) `75`(10,252) `52`(6,300) `a0`(6,154) `a2`(4,856) `d5`(3,603) `74`(3,419) `a1`(2,799) `50`(2,717) `f0`(2,702) `4c`(2,228) `80`(1,823) …
- `b6` 分布（高 nibble 有 0..4 的"子操作码"用法）：`20`(180,984) `00`(112,093) `01`(39,187) `21`(33,564) `0f`(33,165) `02`(31,073) `03`(23,853) `04`(15,968) `cf`(13,882) `22`(10,774) `40`(9,856) …
  - `b6l == 0xf`（`b6` 低 nibble = f）出现在 0xd4c/0xd44 分支与 `d0f7f21…` 清理序列等少数家族（这些指令不携带 reg 字段）。
- `b5` 分布：低 nibble 以 `f` 为默认（`0f`:54,473 `1f`:47,346 `af`:44,566 `7f`:44,179 `2f`:35,818 `6f`:26,407 …，`00`:12,472 `01`:11,185 等）；高 nibble 0..f 均匀（寄存器低 4 位）。
- `b4`：`0x00`(122k) `0x01` `0x02` `0x20` `0x50` `0x21` `0x06` `0x14` `0x23` `0x30` `0x13` `0x04` …，是子操作码字节；部分家族 `b4l` 恒 0（`0x512`、`0x524`、`0xc00`、`0x402`、`0xd60`），部分家族 `b4h` 恒 0（`0x702`、`0xd20`、`0xd00` 部分）。

### 2.2 寄存器字段

`reg = (b6l<<4)|b5h`（8 bit，高 4 位在 `b6` 低 nibble，低 4 位在 `b5` 高 nibble）。
**证据**：对每个 (op,b4) 子家族，统计"该家族所有 word（去掉 b6l=0xf 的）的 reg 是否全部 < kernel 的 sreg 计数 / < vreg 计数"（`--fit` 的 bound 版）：

| 子家族 | kernel 数 | word 数 | 全部 reg < sreg | 全部 reg < vreg | max(reg) |
|---|---|---|---|---|---|
| `0xd20/01` (MOVI32) | 685 | 55,985 | **1.00** | 0.02 | 118 |
| `0xd20/00` | 683 | 24,800 | **1.00** | 0.03 | 120 |
| `0x702/04` | 648 | 23,423 | **1.00** | 0.10 | 114 |
| `0xd00/20` | 674 | 19,624 | **1.00** | 0.28 | 117 |
| `0xc00/20` | 621 | 9,384 | **1.00** | 0.42 | 90 |
| `0x702/02` | 670 | 44,833 | 0.99 | **1.00** | 69 |
| `0x702/01` | 680 | 23,029 | 0.99 | **1.00** | 70 |
| `0x602/01` | 395 | 15,697 | 0.99 | **1.00** | 71 |
| `0x602/14` | 608 | 14,968 | 1.00 | 1.00 | 37 |
| `0x512/00` | 430 | 18,311 | 1.00 | 1.00 | 31 |
| `0x402/01` | 305 | 14,449 | 1.00 | 1.00 | 31 |
| `0x524/00` | 217 | 6,160 | 1.00 | 1.00 | 72 |

(说明：fit 列是"该子家族所有 word 的 reg 是否都 < kernel 的 sreg / vreg 计数"的 kernel 占比；`0x602/00/04/24/25/26/2a/20/09/06/07` 等 b4 家族为 sreg 空间，`0x602/01/14/30/31/32/33/34/35/15/0e` 为 vreg 空间——同一 0x602 主操作码按 `b4` 区分寄存器文件，推测是 SE_S_* 标量族 vs VLSC_* 向量族的同前缀编码，需真机/更多 dump 确认。)

**同 op 不同 b4 落在不同寄存器文件**是一个非平凡发现：`0x702 b4=01/02/05/0b/13/1a` 是 vreg 空间（`b4=05/0b/13/1a` 的 maxr ≤ 29，且 sreg 上限也满足，属"两者皆可"型，仅 vreg 解释与 maxr 量级一致），`0x702 b4=04` 是 sreg 空间（maxr 114，fit_sreg=1.00 而 fit_vreg=0.10 ⇒ 只能是 sreg）。因此 `b4` 不是简单"立即数位数"，而有子操作码 + 寄存器文件选择的混合含义。置信度：中。

### 2.3 辅助 nibble `b5l`

除少数家族外恒为 `0xf`（"无/默认"）。取值分布（按 op 族）：`0x702` 中 95,516/100,083 为 f；`0x602` 中 77,159/85,388；`0xd00` 中 86,778/98,562；`0xd60` 中 100% 非 f（见 §7）；`0x512` 中 12,144/18,311（其余 0/1/2/3/6）——在 `0x512` 里像是在编码一个 0..6 的小子类。

### 2.4 `low32`

按家族语义分三类（§4/§5 给出证据）：
1. **完整 32-bit 立即数**（`0xd20 b4=01`、`0x702 b4=01/02` 的一部分）：`ffffffff`、`ff`、`ffff0000`、`3f800000`、`461c4000` 等。
2. **分支位移**（`0xd44/0xd4c/0xd54 b4=02`）：有符号 32-bit，单位 8 字节，异常值 `0x000ffff6` = -10。
3. **打包字段**：`0x512/0x524/0x702 b4=04/0x602` 等，常见形如 `0x00000101`、`0x00001100`、`0x13001105`、`0x0e006107`、`0x09002101`、`0x02005101`——byte1/byte3 含小计数/索引（如 `b5h==(low>>12)&0xf` 在 `0x602/01/14` 中 100%，`low` = `0x0000X100` 形式），byte3 常为 0..3。

---

## 3. dtype / 元素宽度字段（差分证据）

**`unaryABSFloat` vs `unaryABSHalf`（同 144 word，39 处不同）**：

| 偏移 | Float | Half | 差异 |
|---|---|---|---|
| 0x118 | `70201f02 00000002` | `70201f02 00000001` | 元素字节数/计数 2→1 |
| 0x128 | `a0001000 04100000` | `a0001050 02100000` | b4 `00`→`50`；low 0x04→0x02 |
| 0x130 | `70202f02 00000800` | `70202f02 00000400` | 偏移 0x800→0x400 |
| 0x148 | `70203f02 00001000` | `70203f02 00000800` | 偏移减半 |
| 0x1f0 | `70201f0a 00000101` | `70001f0a 00000101` | 主操作码 `702`→`700`（b6h 2→0） |
| 0x1f8 | `a2001000 04109000` | `a2001050 02109000` | 同 0x128 |
| 0x200 | `70201f02 00010800` | `70201f02 00010400` | 仅低 16 位偏移减半（0x800→0x400），bit16 保持 ⇒ low 高/低半部分属不同字段 |
| 0x308 | `70201f0a 00000108` | `70001f0a 00000108` | 同 0x1f0 |

⇒ 结论：(a) `0x702`(b6h=2) 与 `0x700`(b6h=0) 是同一指令的 f32 / f16 变体（至少 `b4=0a` 逐元素运算如此）；(b) `b4` 与 `low` byte3 一起编码元素宽度：在 `a00/a20` 家族全语料统计里 `(b4, low>>24)` 只出现 `(0x00,4)=4B`、`(0x50,2)=2B`、`(0x30,1)=1B`、`(0x10,8)=8B`、`(0x20,0x10)=16B` 这 5 组配对（2934/2651/98/215/256 与 2469/1705/678/4/… 次），`0x800/0x820` 同为 `(0x00,4)/(0x50,2)/(0x30,1)` 三组；(c) `0x702 b4=02` 的 `low[15:0]` 是**按元素大小缩放的字节偏移**（8 元素步长 0x800→0x400），`0x702 b4=0a` 的 `low` 是循环展开的指令序号（`0x101..0x108`）而不是偏移。`a00/a20` 的 reg 字段对 sreg/vreg 上限双满足（maxr 31），归属未定。

**`unaryABSFloat` vs `unaryEXPFloat`（8 处不同，全在 0x1f0..0x308 步长 0x28）**：
```
@01f0 70201f0a00000101 -> 70201f1b00000101   b4 0a -> 1b
@0218 70202f0a00000102 -> 70202f1b00000102
...  @0308 70201f0a00000108 -> 7020111b00000108  (b4 0a->1b 且 b5 1f->11)
```
⇒ `b4` 低位 = 逐元素运算 op id：**ABS = `0x0a`，EXP = `0x1b`**（高置信）。`0x0a` 在 `0x702`/`0x700` 两个 b6h 变体中都出现（f32/f16）。

**`rotateFloat` vs `rotateHalf`（3 处不同）**：
```
@02c8 d2006f01 00000004 -> d2006f01 00000002      MOVI 立即数 4->2 (=元素字节数)
@02f8 80002000 04000902 -> 80002050 02000902      b4 00->50, b3 04->02
@0320 82002000 04000903 -> 82002050 02000903
```
`rotateFloat` vs `rotateInt16` 与上表**完全相同**（3 处同样 diff）⇒ `0x800/0x820` 家族按元素宽度而非符号性区分。
`rotateFloat` vs `rotateInt8`（14 处不同）：`80002000 04000902`→`80003030 01000904`（b5 20→30、b4 00→30、b3 04→01），且循环体多出 `6020?f35` 等指令、`d00` 的 low 字段（`7004`→`6004`、`9004`→`7004`）随元素宽度变化 ⇒ 1B 元素走不同的（更慢的）代码路径。

**`scatterndF16` vs `scatterndF32`（4 处不同）**：
```
@00e0 60203f11 00003015 -> 60203f11 0000300e
@00f8 80003050 02000903 -> 80003000 04000903
@0100 60204f11 00002015 -> 60204f11 0000200e
@0120 82003050 02000904 -> 82003000 04000904
```
`800/820` 的 b4 `0x50`↔`0x00`、b3 02↔04 与元素宽度一致；`6020?f11` 的 low 末 byte `0x15`↔`0x0e` 说明 `602/11` 的 low 低字节可能也含 dtype/op 子码（置信度低）。

**`scatterndF32` vs `scatterndU8`（65 处不同，且存在指令块整体增删）：**
`96 word` 相同长度但差异是"块重排" —— 例如 F32 在 0x120 有 `82003000 04000904`，U8 在 0x128 才有 `82003030 01000905`，中间插入了 `60206f18`/`60201f14` 等额外指令；`602/35`（`b4=35`）在 U8 出现、F32 没有。⇒ 不同元素宽度不仅是位字段，还生成不同长度的循环体（与 rotateInt8 一致）。

**符号性不在码里**：`scatterndU8 == scatterndS8`、`scatterndU16 == scatterndS16`、`gatherInt8 == gatherUint8`、`gatherHalf == gatherInt16` 逐 word 相同；`cropKernelFloat == cropKernelHalf == cropKernelUint8` 也逐 word 相同（说明 Crop 的 dtype 可能由 TMA 描述符用运行时选择，或 kernel 只做字节搬运；置信度中）。

**`gatherFloat` vs `gatherHalf`（18 处不同，集中在 0x198..0x218）**：half 版本少 3 条指令（`d2014f01 00000002`、`70205f01 00000003` 等），且 `800/820` b4 00↔50、b3 04↔02；`d44f7f02` 的分支位移 `0x1d`↔`0x1e` 随代码长度改变 ⇒ 进一步坐实分支位移按指令数计。

**`unaryABSFloat` vs `unaryRELUFloat`（62 处不同，结构重排）**：RELU 在每个元素块里用 `6020?f03` + `d6000401 00007000`（`d60` 同步 / 掩码选择序列）替代 ABS 的 `7020?f0a` + `a20...`，因此 `b4=03` 疑似比较/选择类逐元素 op（低置信，需与 unaryCLAMP/MIN/MAX 等更多变体交叉验证）。

---

## 4. 立即数、常量池、参数加载

### 4.1 `0xd20` 家族 = 标量立即数 / 标量运算（sreg 空间）

- `0xd20 b4=01`（`d200?f01 <imm32>`）**MOVI sreg, imm32**（置信度中高）：
  - 55,985 word / 685 kernel；`reg` 全部 < sreg（fit=1.00，max 118）；`low32` 值与已知常量吻合：`ffffffff`(-1,3547 次)、`ff`(255)、`ffff`、`ffff0000`、`3f800000`(1.0f)、`1000`、`0`、`1`、`8`、`10` 等。
  - 典型实例（DemoAddKernel 0xa8 `d200cf01 000000ff`、0xc0 `d200bf01 00001000`、copyKernel 0x48 `d200af01 ffffffff`）。
- `0xd20 b4=00`（`d200?f00 <imm>`）：同样是 sreg + 立即数，`low` 值多为小整数（`0xf7` 5968 次、`1`、`0x17`、`0x15`…）⇒ 推测为短立即数 MOVI（imm<256/12bit）或特殊常量（`0xf7`=247 高频出现，可能是编译器常量/掩码）；置信度低-中。
- `0xd20 b4=02`（`d201?f02 <low>`，1787 word，reg 也 fit sreg）：`low` 多为 `0x2a..0x30` 等连续小值，推测为 ADD/SUB 立即数或地址回退；置信度低。
- `0xd20 b4=02` 在 `unaryABSFloat` 没有；`d2015f00 00000013`/`d2017f00 00000000`/`d2018f00 00000017`/`d2019f00 00000017`/`d201af00 00000017`/`d201bf01 00000000`/`d201cf00 0000001b`/`d201df00 0000001b`/`d201ef00 0000001b` 是 ABSFloat 结尾序列（b4=00 的 d20 带小立即数，疑似"返回/写回/收尾"参数）。

### 4.2 `0x702` 家族（vreg 空间 + 立即数/偏移）

- `0x702 b4=01`（`7020?f01 <low>`，23,029 word，fit_vreg=1.00）：`low` 为小整数（`0,1,0xb,0xa,0xd,0xc,7,2,4,8,0x101,0x105`…）⇒ **MOVI vreg, imm**（置信度中）。
- `0x702 b4=02`（`7020?f02 <low>`，44,833 word，fit_vreg=1.00）：`low` 既出现字节偏移（unary：`0x800,0x1000,0x1800,…`，且 f16 变体减半）也出现 float 常量（`3f800000`, `4b800000`=2^24，出现在 LSTM/quant 内核），⇒ 最可能是"vreg ← imm32（低 16 位为按元素大小缩放的偏移字段）"，但**两种用法共享同一 op 码**尚未分清；置信度中。
- `0x702 b4=04/05/0b/13/1a`：`b4=04` fit sreg=1.00（`low` 多为 `0x100..0x114`），`b4=05/0b/13/1a` 为 vreg ⇒ 疑似"vreg←sreg 搬运 / 向量-标量运算"，置信度低。
- `0x702 b4=0a/1b`：逐元素运算 op id（ABS/EXP 等，见 §3）。

### 4.3 标量 reg 参数如何进入内核

- 内核入口第一波指令里大量出现 `0x700/0x10`（`70000f10 <even>`，738 word，669/686 kernel，其中 102 个是首条指令）、`0x702/0x02`（低 12 位 `fff` = 掩码）、`0x602/01`（`00001100`）等。
- `0x700 0x10` 的 `low` 为偶数 2..0x18：对纯 inline-arg kernel 与 low 的关系不是简单的"参数字数"（6 个 inline word → low=8 的 59 kernel；9 word → 6/10；12 word → 12；5 word → 8；…），对 mem 描述符 kernel 则常见 low=2/4。**未解**，可能是参数块/线程布局配置；置信度低。
- 参数读取本身：`.k_arg` 描述"inline 参数在 IB 中的 32-bit 槽位 / mem 参数区偏移"（`tools/kernel_abi.py`），码内参数加载应是"从参数基址读取 + MOVI 偏移"的组合（`d5/d6/d3` 系列 + `602` 系列）；**具体"哪条指令读参数"尚未定点**（未发现形如 `0x70000f10` 直接对应 param 地址的单调关系；需真机切参数看差异或对比不同参数个数的 kernel 前 20 word）。
- 常量池：`.k_text` 内**未发现独立常量池**；32-bit 常量直接内嵌在 `low32`（`3f800000`、`c2f60000` 等），TMA 描述符 64B 走参数区（`--arg tma:...`，见 `notes/xmnpu-runner.md`）。

---

## 5. 控制流

### 5.1 EXIT / 终止

- `0xd4000001_00000000` = EXIT（libxnumd 性能计数器名 `RESULT_INSTRUCTION_NUM_WS_S_CTRL_EXIT` 对应 `d4000001`）。**686/686 kernel 恰好 1 条**；在 `copyKernel`/`DemoAddKernel`/`unaryABSFloat` 里它是倒数第 2~3 条有效指令（后面接 `d4000000` 填充）。
- 452 个 kernel 以 EXIT 收尾；**234 个 kernel 以 `d5400f02`（回边跳转）收尾**：EXIT 位于代码中段（例如 `padFloat` 0x440，`GroupNormMean` 等），只在早退路径被执行；正常路径"落出 `.k_text` 末尾"结束。⇒ 硬件/运行时把"PC 越过 text 末尾"当作内核结束（置信度中高；需真机改码验证：把 EXIT 改 NOP 看是否仍正常结束/挂死）。

### 5.2 分支指令与基址

| 指令 | 数量 | b6l/b5h/b5l | 基址 | 证据 |
|---|---|---|---|---|
| `0xd44 b4=02`（`d44f7f02`） | 5,962 | f/7/f | **next-PC**：`pc+8+s20(imm)*8` | next 基址 408 次命中 EXIT，PC 基址 0 次；两基址均 0 越界；前向 5600/回边 362 |
| `0xd4c b4=02` b5h=a（`d4cfaf02`） | 12,827 | f/a/f | **PC**：`pc+s20(imm)*8` | PC 基址 153 次命中 EXIT vs next 基址 37；next 基址另有 5 次目标 > text 末尾（越界 5），PC 基址 0 越界；前向 12414/回边 413 |
| `0xd4c b4=02` b5h=6（`d4cf6f02`） | 509 | f/6/f | **PC** | PC 基址 54 次命中 EXIT vs next 基址 0（next 基址 3 次越界）；前向 508/回边 1 |
| `0xd4c b4=02` b5h=7（`d4cf7f02`） | 546 | f/7/f | 未定（多为**回边**，397/546 负位移） | 两基址都 0 次命中 EXIT、0 越界；前向 149/回边 397 |
| `0xd54 b4=02`（`d5400f02`） | 3,603 | 0/0/f | **next-PC** | next 基址 20 次命中 EXIT vs PC 基址 0；两基址均 0 越界；前向 2355/回边 1248 |
| `0xd4c b4=06`（`d4c00f06`，low=0） | 2,522 | f/0/f | 非位移（low 恒 0） | 疑似块结束/条件占位（"skip 0"） |
| `0xd44 b4=04`（`d4464004`） | 250 | f/4/f | low 为负 s32（**-44872..-202**） | 另一类跳转/长跳（位宽/单位/基址均未定）；未定 |

- 全部 686 kernel 的 3 类分支目标：**0 越界、0 未对齐（恒为 8 的倍数）、0 指到 text 末尾**（按上表基址规则）。
- 小位移统计（支持 d4c=PC 基址）：全部 23,447 条分支中 `imm` 最小正值恒为 **2**（无 0、无 1，无自环/空跳）；`d4c b5h=6` 有 230/509 条 `imm=2`（PC 基址下 = 目标 `pc+16`，即"跳过 1 条指令"的 if 模式）；`d4c b5h=7` 的负位移集中在 `-13`(69)、`-12`(34)（PC 基址 = 回跳 12~13 条指令的循环回边）；`d44 b5h=7` 正位移集中在 2/3/4/5（82/342/310/257），`d54` 正位移 2/3/4/5（136/158/34/21）。
- **位移字段 = `low[19:0]` 有符号 20-bit**（补码），全部 23,447 条分支指令的 `low[31:20]` 恒为 0；单位 8 字节（1 条指令）。例：`copyKernel` 0xd8 `d4cfaf02 000ffff6` → s20 = 0xffff6 = -10；`copyKernel` 0x78 `d44f7f02 0000000d` → +13。
- `copyKernel` 实例（两种基址都"看起来合理"，靠语料回归判别）：0xd8 -10 → PC 基址 0x88（`80000f30 01000802`，循环体首条 VMEM）vs next 基址 0x90（`d6000101` sync）；0x78 +13 → next 基址 0xe8（EXIT，零迭代早退）vs PC 基址 0xe0（`d00f7f21 000080f7` epilogue）。0xd8 是回边（loop back-edge），0x78 是条件早退。
- `unaryABSFloat`（1152 B = 0x480，EXIT 在 0x410）只有 2 条 `d44f7f02`：@0x40 imm=23 → next 基址 0x48+0xb8=0x100（`d6000302` 同步）vs PC 基址 0x40+0xb8=0xf8（`d00f7f21` 清理 + 0x100 同步，二者相邻）；@0x348 imm=24 → next 基址 0x350+0xc0=**0x410 = EXIT** vs PC 基址 0x348+0xc0=0x408（`d00f7f21 000000f7` 清理后紧接 EXIT 0x410）。第二处明确支持 next 基址。

**建议 Phase 0 先验证基址**：改 `copyKernel` 0xd8 的 imm（-10 → -9/-11），若输出长度/结果按预期变化，即可确定 next-PC 与 PC 哪个对。

### 5.3 同步/屏障/配置家族（候选 `d60`/`d4c`/`d44`/`c00`/`f00`/`f10`）

- `0xd60`（24,822 word）：`b6l=0`、`b5h=0` 恒成立，只有 `b4l ∈ {0,1,2}` 与 `b5l ∈ {1,3,4,7,8,f}` 变化；`low` 多为 0 或 `0x1000*k`。⇒ 典型"无寄存器操作数的同步/等待/屏障"编码（WS_S_CTRL / WS_S_WAIT / BARRIER / MBAR），置信度中。
- `0xd4c b4=06`、`0xd44 b4=04`：同属控制类（见上表）。
- `0xc00`（16,175）与 `0x800/0x820`（1,823/562）：`b4h ∈ {0,3,5}` 且 `low` byte3 ∈ {1,2,4} 为元素宽度（见 §3）；`0xc00` 的 `low` 多为 `0x800/0x1000` 倍数 ⇒ 疑似"同步/描述符/VMEM 描述"；置信度低。
- `0xf00`（2,702）与 `0xf10`（1,583）：无寄存器操作数（b6l=0,b5h=0,b4=0），`low` 是 17-18 bit 打包值，形如 `0x1700c`、`0x1d012`、`0x4020`、`0x1018`、`0x1800e`、`0x1b010`、`0x2701c`、`0x2a014`（bit0 恒 0，高位 0..0x2a000 像计数/索引，低位 nibble ∈ {0,2,4,8,c,e}）⇒ 立即数型控制/配置（"CFG"），具体字段未解。
- `0x758`（7,351）+ `0x756`/`0x754`/`0x750`/`0x744`/`0x742`/`0x740` 一系列 0x7x 家族：疑似 VLSC/AIE 的 descriptor/control 指令；低置信。

### 5.4 Prologue / Epilogue 形态（观测，非结论）

- 首指令分布：`0xd34`(203) `0xc00/20`(171) `0x700/10`(102) `0xd22`(100) `0xd20`(41) `0x800/50`(34) `0x800/30`(12) …
- `0xd34`（686 次 = 每 kernel 恰好 1 次，218 个不同 word）：`b5l=f`，`low` 为小值（7/8/9/0x13/0x14/0x1a/0x1c/0x22…），**与参数个数/资源数无明显关系**；猜测是"kernel 入口/调度配置"（如 `S_CTRL` 初始化），未定。
- 结尾清理序列：`d00f7f21 0000??f7`（如 copyKernel 0xe0、DemoAdd 0x300、ABSFloat 0x3f0、padFloat 0x438）后接分支到 EXIT；`d00f7f21` 的 `low` 已见 `0x0080f7`、`0x0000f7`、`0x00a0f7`、`0x0140f7`（带 `f7` 后缀，与 `0xd20 b4=00` 的 `0xf7` 呼应）⇒ 可能是 epilogue 的"释放/写回/屏障"指令，低置信。
- `0x602` 家族（85,388 word，最多样）：`b4` ∈ {01,14,30,31,33,00,20,16,18,11,17,2b,35,04,26,25,24,2a,09,06,07,…}，同一 b4 下不同 kernel 用 sreg 或 vreg；疑似 CLA（向量 ALU）/FMA 的算术指令族（`notes/xmnpu-isa-draft.md` §7 映射），低置信。

---

## 6. 字段语义映射到 `libxnumd` 指令类（低置信）

`libxnumd.so` 的硬件性能计数器名（800 串 = 100 计数器 × 4 CU × 2 PU）列出全部指令类，用命名对齐做粗分类（完整列表 `artifacts/xmnpu/xnumd_instr_names.txt`）：

| 编码家族（猜测） | libxnumd 类名 |
|---|---|
| `0x702`/`0x700`/`0x704`/`0x602`/`0x512`/`0x402`/`0x524` | CLA_*（ABS/ADD/BIT_OPERATION/CMP/CVT/MINMAX/MISC/MOV/RED/ROUND/SHIFT/SHUFFLE 及 _THREAD）、FMA_*（FLOAT16/32/INT、ADD/MUL/FMA、DOT）、SFU_FP16/FP32 |
| `0xd20`/`0xd00`/`0xd02`/`0xd34` | SE_S_*（ADD/BIT/CMP/CTRL/IABS/MINMAX/MOV/MUL/SMEM_*）与 `0xd2x`=VLSC_VMEM_*（LD/ST/MISC/ATM/PREFETCH） |
| `0xd40`/`0xd44`/`0xd4c`/`0xd54`/`0xd60`/`0xc00` | WS_S_CTRL_EXIT/NOP、WS_S_WAIT、BARRIER_RLS_CYCLE、TBS_BARRIER_NUM、VLSC_MBAR、VLSC_DSMEM_*、SE_S_CTRL_BARSYNC |
| `0xa00`/`0xa10`/`0xa20`/`0x800`/`0x820`/`0xc00`/`0x758` | AIE_T_*（CONV/CONV_TRANS/MATMUL/TMA_*）与 VLSC_*DSMEM*/VMEM_* |
| `0xf00`/`0xf10`/`0x4c2`/`0x442`/`0x502` | 未定（控制/描述符/配置） |

（`libxnumd` 中另有字符串 `KernelBaseNpuAddr: 0x%lx InstrTextSize: %d`、`InstrCpuVA: %p InstrPaddedSize: %d InstrPaddedCnt: %d`，出现在 `KernelImpl::PrintInfo`（libxnumd VA 0x92804 附近），只是元数据打印，**不是反汇编器**；库内无 ISA 解码表可用，故必须走"差分 + 改码实验"路线。）

---

## 7. 反汇编骨架：`tools/xmnpu_isa.py`

```bash
python3 tools/xmnpu_isa.py artifacts/mac-analysis/kernels --list          # 686 个 kernel 名/大小
python3 tools/xmnpu_isa.py artifacts/mac-analysis/kernels --stats         # 家族/字段/立即数统计
python3 tools/xmnpu_isa.py artifacts/mac-analysis/kernels --fit           # 寄存器空间 / 资源上限回归
python3 tools/xmnpu_isa.py artifacts/mac-analysis/kernels --suspicious    # 异常（当前 0 条）
python3 tools/xmnpu_isa.py artifacts/mac-analysis/kernels --diff A B      # 两 kernel 逐 word 差分
python3 tools/xmnpu_isa.py artifacts/mac-analysis/kernels/elf07_copyKernel.elf --kernel copyKernel   # 反汇编
python3 tools/xmnpu_isa.py artifacts/mac-analysis/kernels --kernel scatternd --json out.json
```

每条输出包含：`pc`、`word`、`op` 家族、`b4`、`reg`（v/s 标记）、`low` 解释（立即数/偏移/分支目标/打包）、置信度与备注。解码字段与注释即本文 §2–§5 的证据；不确定的家族标注 `low`。它**不是**完整反汇编器（没有助记符表），但可直接用于：
- 定位要 patch 的 word（例如给 `xmnpu_elf_run` 做改码实验）；
- 统计任意新 kernel 的家族/立即数分布；
- 检查 `.k_text` 结构异常（当前 686 kernel 全通过）。

---

## 8. 未解问题与下一步可验证实验

**未解（按优先级）**
1. **分支基址 PC vs next-PC**（§5.2）：现有回归强烈支持 `d4c`=PC、`d44/d54`=next-PC，但只靠"命中 EXIT"的间接证据；需真机改 imm 验证。
2. **`0xd44 b4=04`（low 为 -2401..-415）与 `0xd4c b4=06`（low=0）的真实语义**：可能是条件分支的反向/条件结束/`skip` 占位；需要更多带循环的 kernel 上下文或改码验证。
3. **`0x602` 家族内部子操作码表**：它是最大词频家族（85k word），sreg 与 vreg 混用，b4 有 20+ 取值；需按变体（unary/quant/conv）做更细的差分，或借 libxnumd 性能计数器名反查。
4. **`0x700 b4=0x10` 的 low**（§4.3）与参数块加载路径（哪条指令读 `.k_arg` 的 inline 槽位/参数区）。
5. **`0xd34`（每 kernel 1 条）** 的 low 含义。
6. **指令长度可变性**：目前只有 8 字节一种长度（无对齐异常），但 TMA/AIE 描述符/常量如何编码（64B 结构体走参数区，不见常量池）未确认。
7. 操作码家族到 `libxnumd` 类名的**逐条**映射（现为粗分类）。

**Phase 0 门禁判断**
- 静态侧：**可行**。ELF 布局与 ABI 已完全解码且可逐字节重建（`tools/xmnpu_elf.py`），改码/新建最小 kernel 的"封装层"已通；真机 raw loader 已 6/6 selftest PASS（`notes/xmnpu-runner.md`）。
- ISA 侧：本稿给出可用的字段解码骨架与 0 异常的语料级一致性校验，足以支持**改码实验**；但要"手写一个最小 kernel"仍需解开 §8 的第 1–4 项（否则无法确定取参数与循环写法）。

**建议真机实验（按性价比排序，全部可复用 `tools/npu/out/xmnpu_elf_run` + `tools/xmnpu_elf.py` 重打包）**
1. **分支基址**：`copyKernel` 0xd8 的 `d4cfaf02 000ffff6` 改 `-9`/`-11`（及 `d44f7f02` 的对应实验），观察输出长度是否按预测变化；同时验证 `0x80` 目标。
2. **立即数验证**：`unaryABSFloat` 中 `7020?f0a` 的 b4 `0a`→`1b`（应变成 EXP 语义，与 `unaryEXPFloat` 输出逐 bit 对比）；或 `7020?f02` 的 low 改动看是否改变地址/常量行为。
3. **dtype 位验证**：`unaryABSFloat` 单条 `7020?f0a`→`7000?f0a`（或 `a0001000`→`a0001050`、`low byte3` 04→02）在 f32 kernel 里做"假 f16"改写，看输出/异常。
4. **EXIT/终止语义**：把 `copyKernel` 末尾 EXIT（0xe8）改 NOP（0xd4000000）或删除尾部回边，确认"落出 text 末尾"是否等价结束；反向把 `padFloat` 的 EXIT 改 NOP 看是否挂死（带 timeout/`.devlock`）。
5. **`0xd20 b4=01` MOVI 验证**：`copyKernel` 中 `d200af01 ffffffff`（-1）改为其它负数，看循环上界/结果变化 ⇒ 确认 MOVI 语义。
6. **同步家族**：`d6000102 00000001` 等 `d60` 指令改 NOP/改 b5l，观察是否挂死/错乱（可推断其屏障/等待角色）。
7. 解开第 3 项后，可在 unary/quant 变体上做逐 op id 扫描（改 `b4` 遍历 0..3f 的 0x702 b4=?? 逐元素 op），建立 op id 表 —— 这是得到"可用 opcode 表"的最快途径。

---

## 9. 附：证据文件

- `artifacts/xmnpu/diffs.txt`：10 组变体差分的逐 word 明细（`@偏移 原→新` + op/b4/low/xor）。
- `artifacts/xmnpu/family_stats.txt`：`--stats` 快照（主操作码表、b4/b5 分布、立即数 top）。
- `artifacts/xmnpu/kernels.pkl`：686 kernel 的 word 缓存（`{(elfname, kname): {'words': [...], 'args':..., 'resource':...}}`）。
- `artifacts/xmnpu/xnumd_instr_names.txt`：libxnumd 性能计数器名（指令类名全集）。
- 本文件 `notes/xmnpu-isa-draft.md`；工具 `tools/xmnpu_isa.py`。
