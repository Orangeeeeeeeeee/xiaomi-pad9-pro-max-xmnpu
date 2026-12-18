# xmnpu ISA 关键指令字段求解（VMEM / ALU / 分支 / 同步 / 最小内核配方）

作者：kc-isa2；日期：2026-12-17。
证据来源：① 静态差分（`artifacts/mac-analysis/kernels/*.elf`，64 个 `.mida` 模块 / 686 kernel / 542560 词）；② 真机补丁实验（设备 `192.168.233.158:5555`，`xmnpu_elf_run`，全部只改自制安全小内核/已验证 copyKernel 骨架，flock + `timeout 12`）；③ 交叉核对 `notes/xmnpu-isa-draft.md`、`notes/xmnpu-asm.md`、`notes/xmnpu-phase0-runtime-validation.md`。

> 约定：本文档中 `0x800/30` 表示 `op=0x800, b4=0x30`。
> 字格式（沿用 draft）：64-bit 小端，`b7=w>>56, b6h=(w>>52)&0xf, b6l=(w>>48)&0xf, b5h=(w>>44)&0xf, b5l=(w>>40)&0xf, b4=(w>>32)&0xff, low=w&0xffffffff`；`op=(b7<<4)|b6h`；`reg=(b6l<<4)|b5h`（除特别说明外）。
> 新解码脚本：`tools/xmnpu_decode.py`（字段/家族/统计/差分/反汇编，可读 `--elf` 或 `--dir`，本文件所有表格可用它复现）。

---

## 0. 本会话新确认的关键结论（速查）

| 结论 | 证据 | 置信度 |
|---|---|---|
| `0x800` = VMEM **load**（内存 → vreg），`0x820` = VMEM **store**（vreg → 内存） | copyKernel / fill / zero / memov / d54a 系列真机；nop load→v0=0（lead）；`memov`：out[0]=0x0b=in[0] | 高 |
| VMEM `reg` 字段 = **vreg 号**（load 目的 / store 源） | fill 内核 `reg=1`→v1、`reg=0`→v0；scatternd `800/00 reg=1/2` | 高 |
| VMEM `low[7:0]` = **sreg 号**，该 sreg 的值是本次访存的 **VA 地址**（不是 arg slot 索引！） | `memov`：`movi_s s0,0x1000; movi_s s7,0x2000; load big-endian b0=7; sync; store b0=0` → out[0]=in[0]=0x0b；scatterndF16 0x1e0 `d02/06 r26←0x18002` → 0x200 `800/00 low=0x0400081a`（0x1a=26）；MaxRoiPoolFloat 同类；kc-asm 4 参 slot6 失败是因为 s6 被 stride=1 覆盖 | 高 |
| VMEM 单条指令只搬 **1 个元素**（b4=30/low b3=1 时 1 字节），**不自动递增**地址 | `memov` out[0]=0x0b 且 out[1..]=0x55；`memov2` 两条 load/store 仍只写 out[0] | 高 |
| copyKernel 循环的地址推进靠 **每轮重读 arg-stream `d02/06 r0←[0x6000]` / `r2←[0x6002]`**（配合 s6=stride），不是 VMEM 组件的自增 | copyKernel 反汇编 0xa8–0xb8；stride 实验（imm 0/2/3） | 高 |
| `d4c` 条件分支基址 = **PC**（`target = PC + imm*8`） | lead probe（imm=2→0xe8 EXIT；-10→0x88） | 高（他人+本会话复现一致） |
| `d44` 条件分支基址 = **PC**（`target = PC + imm*8`） | 本会话 `probe7/d44x`：len=0 时 0x78 `d44 imm=13` → PC 目标=EXIT(idx28)→0.91ms 正常退出；next 目标=idx29 NOP→越界应挂起；与 lead `br_78_14`(imm=14→0xe8 PC) 一致。静态回归得到 next-PC 疑似把其它家族混入/公式错位，实验优先 | 高 |
| `d54` = **无条件跳转**，基址 = **PC**（`target = PC + imm*8`） | `probe5/d54a`(imm=1→PC 目标 store 0x77→out=0x77；next 目标 EXIT 应 0x55)；`d54b`(imm=1→PC 目标 movi_v 0x99→out=0x99；next 目标 sync→store 0x77 应 0x77)；`probe7/d54self`(imm=0 自环)→ StreamSync=10 3805ms 挂起 | 高 |
| 234 个以 d54 结尾的 kernel **全部另有更早的 `d40/01`(EXIT)**（234/234），d54 只是基本块布局/回边，不是"落到结尾即退出" | 全语料统计；padFloat 0x440 EXIT 在主路径，0x460..0x4d0 为尾部循环/清理块 | 高 |
| `d40/01` = EXIT，`d40/00` = NOP；全语料 686 kernel **每个恰好 1 条** `d40/01` | d40 统计：b4=01 计数 686 = kernel 总数；EXIT→NOP 挂起（lead） | 高 |
| `d20/01` = MOVI sreg, imm32（仅普通 sreg，语料 reg 最大 0x2e；**不能写 0xf0+ 特殊寄存器**） | lead/k-asm stride 实验；语料 d20/01 reg 分布无 ≥0xf0 | 高 |
| `d20/00` = MOVI sreg, imm8（low 恒 ≤ 0xf8，n=33576），可写特殊 sreg（0xf7/0xfb 等） | 语料统计；copyKernel 0x30 `d20/00 reg=6 low=7` 等 | 中高（未单独真机验证数值语义） |
| `d60` = 同步/屏障（`b4=01` 向量↔访存之间必需；b5l 为作用域类字段） | copyKernel 0x90 必需（lead）；`unaryABSFloat` 0x178 d60/01 b5l=4、gather 0x178 d60/01 b5l=4 等 | 中高（精确作用域语义未决） |
| **VMEM 元素宽度由 b4 与 low 的 b3(b1) 共同决定，s6(0x80 imm) = 指针流字节步长**：`b4=30,b3=1`→u8 1B；`b4=50,b3=2`→f16 2B；`b4=00,b3=4`→f32 4B。**s6 必须 = 元素字节数 × 每轮元素数**（f32 用 s6=4、f16 用 s6=2、u8 用 s6=1），否则 StreamSync=14 | probe8/9：f32s4a(s6=4,len=8) 拷 32B；f16s2a(s6=2,len=8) 拷 16B；f16s2b(len=4) 拷 8B；f32s4c(len=4) 拷 16B；u8s2(s6=2,len=8) 拷偶数下标；f32s1(s6=1) 与 f32s4b/f16s2(b1=09) 均 StreamSync=14 | 高 |
| VMEM `low[15:8]`(b1) 必须为 `0x08`（至少对 b4=30/50/00 的简单拷贝；b1=0x09 的 f32s4b/f16s2 均失败 StreamSync=14）；`b5l=0` 的 f32k 也失败（不可区分 b1/stride/b5l 因素） | 上 | 中高 |
| 参数 4（slot6）地址流读取失败：kernel 内 `d02/06 r7←[0x6006]` 或 loop 内多读一次 `[0x6002]` 都会 StreamSync=14 挂起（5.48s） | `probe4/sregR`, `probe4/arg4R` | 中（现象确定，机制未决） |

---

## 1. 方法与环境

### 1.1 真机命令模板（安全、可恢复）
```bash
adb -s 192.168.233.158:5555 shell 'su -c "({ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu; \
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; \
  timeout 12 ./xmnpu_elf_run --elf probe5.elf --kernel memov \
    --arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:8 \
    --dispatch 1 --block 128 --traversal 1 --out-file out:p5_memov.bin; } 0< /data/local/tmp/fsr4_npu/.devlock)"'
```
- naive 分配器固定 VA：`out=0x1000`, `in=0x2000`, `xa=0x3000`；out 初值 sentinel `0x55`；`in` 初值 0x0b 0x30 0x55 0x7a 0x9f 0xc4 0xe9 0x0e 0x55...
- 无限循环/异常：约 3.4–3.8s 后返回 `StreamSync=10/14 DeviceSync=10/14`，不会挂死设备（本会话 10+ 次实验无重启）。
- 实验 ELF 构造：`tools/xmnpu_asm.py`（kc-asm 的 DSL：`Asm`/`kernel_def`/`build_elf`/`copykernel_asm`）+ `tools/xmnpu_elf.py`。
- 本会话探针文件：`/tmp/p4/probe4.py`, `/tmp/p5/probe5.py`（修正版）, `/tmp/p6/p6.py`, `/tmp/p7/p7.py`；设备端 `/data/local/tmp/fsr4_npu/xmnpu/{probe4,probe5,p6,p7}.elf`。
- 教训：先确认 prologue 分支 `d44@0x78` 的目标索引（它按 PC 基址跳转；目标若落在 NOP 区会越界→3.48s 超时）。

### 1.2 语料统计总量（复核）
- 686 kernel / 542560 词；55 个 op 家族；`d40/01`=686（=kernel 数）；`d34` 恰好 686（每 kernel 一条）；`d20/01` reg 最大 0x2e；`d20/00` n=33576 且 low≤0xf8。

---

## 2. 0x800 / 0x820 VMEM 家族

### 2.1 字段布局（当前最好解释）
```
 63..56   55..52  51..48  47..44  43..40  39..32        31..24      23..16     15..8        7..0
   b7       b6h     b6l     b5h     b5l      b4          b3          b2         b1           b0
 0x80/0x82  op lo   vreg hi vreg lo  aux     dtype/mode  elem?size   ?     flags/0x08|0x09  addr sreg
```
- `op`：`0x800`=load，`0x820`=store。
- `reg=(b6l<<4)|b5h`：vreg 索引（0..0x1f 常见，语料最大需查；`800` reg 出现 0..0x1f 为主）。
- `low[7:0]`：**sreg 号**，sreg 内容 = 访存 VA。**不是 arg slot 号**（见 2.2 证据）。
- `b4`：dtype/元素宽度编码；与 `low[31:24]`(b3) 严格共现：

| b4 | b3(low>>24) | 出现次数(800/820) | 解释（推测） |
|---|---|---|---|
| 0x00 | 0x04 | 897 / 209 | f32（4B）常见；也见 b4=0x08 同 b3=04 |
| 0x08 | 0x04 | 262 / 191 | b0 恒 0x68（特殊）、b1=0x?c（低 nibble c）→ 疑似"带 mask/特殊寻址"变体 |
| 0x10 | 0x08 | 3 / 0 | 8B/64-bit |
| 0x20 | 0x10 | 98 / 0 | 16B/128-bit 块 |
| 0x30 | 0x01 | 177 / 57 | 1 字节（u8/i8）——copy/fill 用这个 |
| 0x40 | 0x01 | 5 / 0 | 1 字节（bool/其它） |
| 0x50 | 0x02 | 375 / 105 | 2 字节（f16/u16） |
| 0x60 | 0x02 | 6 / 0 | 2 字节变体 |

- `low[15:8]`(b1)：最低固定 0x08；bit0 (0x08/0x09) 在两态间分布（f32: 0x08/0x09 各 325；store/f32 多为 0x09）；b4=08 时为 0x0c/0x1c/0x2c/0x3c/0x4c…（高 nibble 0..）；b4=00 也见 0x48/0x88/0xc8（高 nibble 4/8/c）。疑为小字段打包（flag/mask），**未解**。
- `b5l`：aux；0xf 默认、0x0 常见于 store/部分 load、少量 1/2/3/9/12。与 b4 有关（见统计：b4=30 时 0=141 次、f=93 次；b4=50 时 f=238、0=234）。**未解**（显式地址模式 vs stream 模式？）。
- `low[23:16]`(b2)：多为 0；b4=20 时 0x00/0x01 各半；b4=50/00 偶见 0xff 等（与 b1 高位联合）。

### 2.2 真机证据
| 实验 | 内核内容（关键） | 结果 | 结论 |
|---|---|---|---|
| copyKernel 基线（probe5b） | 32 词原样；len=8 | out[0:8]=in[0:8]，StreamSync=0，0.98ms | 800=load、820=store，1 字节/轮 |
| `memov`（probe5） | prologue(0..14)+d44(→exit)；`movi_s s0,0x1000; movi_s s7,0x2000; 800/30 reg=0 low=0x01000807; sync; 820/30 reg=0 low=0x01000800; EXIT` | out[0]=0x0b(=in[0])，out[1..]=0x55，0.90ms | **low b0 = sreg 号**；movi_s 可设地址；b4=30 单条搬 1 字节；s0=0x1000 有效 |
| `memov2`（probe5） | 上述 load/sync/store 重复两组 | 仍只有 out[0]=0x0b，1.17ms | VMEM **不自增**地址寄存器 |
| `f32k`（probe5） | `movi_s s0,0x1000; movi_s s2,0x2000; 800/00 reg=0 low=0x04000902 b5l=0; sync; 820/00 reg=0 low=0x04000900 b5l=0` | StreamSync=14（1.9ms），out 未变 | b4=00 不能单独配 copy prologue 的 1B 模式（需 prologue 602/30/31/20 配套） |
| `width4`（probe4） | copyKernel load/store 改 b4=00 low=0x0400080x b5l=f，len=8 | 先拷 out[0:8]=in[0:8] 再 StreamSync=14（2.07ms） | 同上：b4=00 在 1B prologue 配置下"能搬但随后报错" |
| scatterndF16 静态 | 0x1e0 `d02/06 r26←0x18002`；0x1f0 `d22/00 r28←6`；0x200 `800/00 reg=1 low=0x0400081a`；0x208 `800/00 reg=2 low=0x0400081c` | — | low b0=0x1a=26 / 0x1c=28 正好对应前两条写入的 sreg |
| MaxRoiPoolFloat 静态 | `d02/06 r36←…` 与 `800/00 low=0x0400…24`(0x24=36) | — | 同上 |
| probe4 sregR / arg4R | loop 头插 `d02/06 r7←[0x6002]/[0x6006]` + `800 low b0=7` | StreamSync=14 5.48s 挂起 | 额外读 arg-stream 会破坏/耗尽流；slot6 地址流未验证可用 |
| **probe8 f32s4a** | copyKernel 骨架，load `800/00 reg0 low=0x04000802`，store `820/00 reg0 low=0x04000800`，s6=4，len=8 | StreamSync=0 0.893ms，out[0:32]=in[0:32]（32B） | **f32 拷贝配方成立**：b4=00/b3=04/b1=08/b5l=f/s6=4 |
| probe8 f32s4b | 同上但 low b1=0x09（0x04000902/0x04000900） | StreamSync=14 1.83ms，out 未变 | b1=0x09 不适合简单拷贝 |
| probe8 f32s1 | 同 f32s4b 但 s6=1 | StreamSync=14 1.785ms | s6 必须=4（字节步长） |
| probe9 f16s2a | b4=50 low=0x02000802/0x02000800，s6=2，len=8 | StreamSync=0 0.891ms，out[0:16]=in[0:16] | **f16 拷贝配方成立**（b1=08，s6=2） |
| probe9 f16s2b | 同上 len=4 | 0.891ms 左右，out[0:8]=in[0:8] | len = 元素个数 |
| probe9 f32s4c | f32 配方 len=4 | StreamSync=0，out[0:16] | len = 元素个数 |
| probe9 u8s2 | b4=30 low=0x01000802/0x01000800，s6=2，len=8 | StreamSync=0 0.909ms，out 偶数下标=in 偶数下标（0,2,4,…14） | s6 = 指针流字节步长（stride）；b0 地址 sreg 随流前进 |

### 2.3 0x88 / 0x98 两条 VMEM 的具体语义（问题 1）
- **0x88 = `800` VMEM load**：把 `[sreg(b0)]` 指向的全局内存元素读入 vreg(reg)。（copyKernel 0x88、memov、zero/fill 内核）
- **0x98 = `820` VMEM store**：把 vreg(reg) 写入 `[sreg(b0)]` 指向的全局内存。（copyKernel 0x98、memov）
- `0x88` 到 `0x98` 之间必须有 `d60/01` sync（copyKernel 0x90），否则 store 读不到新值（fill 内核同样需要 `movi_v` 后的 sync；lead 的 NOP 0x88/0x90 实验同理）。
- 数据来源/去向：**全局内存（VA 由 sreg 提供，naive 分配器下 out=0x1000/in=0x2000）↔ vreg 文件**；未发现 VMEM 直接与 TMA/共享内存/标量寄存器互相搬运的证据（`a00/a20/c00` 才是 TMA/共享内存侧家族，见 §6）。
- 0x800/0x820 的 `low` 中并没有独立的"TMA/共享内存"选择位被证实；`b5l`、`b1` 的差异可能与此有关但未证。

### 2.4 未决问题（VMEM）
1. `low[15:8]`(b1) 的 0x08/0x09 与 0x0c/0x1c…、`b5l` 0/0xf 的精确含义（寻址模式？mask？对齐？）未决。
2. `low[23:16]`(b2) 及 b4=20 的 b2=0x01、b4=50 的 b2=0xff 未解。
3. b4=08（b0=0x68 固定、b1=0x?c）：疑似"scalar/常量广播 load 到 vreg"或 mask 路径，未验证。
4. `b1=0x09` 的真正含义（语料中很常见：820/00 207/209、800/00 一半；但简单拷贝里失败）；`b5l=0` 的作用；prologue `602/30/31/20` 是否对 f32/f16 也需改动（当前证据：copyKernel 原 prologue 对 b4=00/50 + 正确 s6/b1 均可跑通）。
   已解：元素宽度由 b4+low b3 决定，步长由 s6 决定（字节），与 prologue 602/30/31/20 无强耦合（至少这几种组合）。
5. 如何访问第 4 个参数（slot6）：地址流 `[0x6006]` 读取失败；`d02/06` 读地址流有副作用/配额（probe4），未解。

---

## 3. 标量/向量 ALU 家族

> **更新（2026-12-17 15:40）：本节若干条目已被 §9 的真机结果修正/补充**——特别是：`0x602` 字段布局与子操作表（§9.1–9.2：00/01/02/03=f32 mul/add/min/max，0e–11=int mul，14–19=int add，1a=int sub，1b–1f=int min/max）；`0x512/0x524` 实测为 vreg 搬运而非二元 ALU（§9.3）；sreg 存储陷阱（§9.5，写 s1/s7 会使经 s0/s6 的 store 失效）。

### 3.1 0x702（向量寄存器相关）
| b4 | 语义（当前解释） | 证据 | 置信度 |
|---|---|---|---|
| 0x02 | **MOVI vreg, imm32**（每 lane 广播 imm 低字节/完整32位） | fill 内核 `movi_v(0,0xAB)` 生效、`0x11223344→字节 0x44`（kc-asm）；unary/quant 中大量 `702/02 reg=… low=小值` | 高 |
| 0x01 | **读元素索引/流值**（low=0 → vreg=元素下标 i；low=0xab → StreamSync=14） | kc-asm 实测；`702/01 r11 low=0x101` 之类常见 | 中高（仅索引情形实测） |
| 0x04 | 疑"立即数/短码 → 标量或向量寄存器"（如 `702/04 r19 low=0x101`、`702/04 r25 low=0x101`） | 静态；padFloat/rotate/quant | 低-中 |
| 0x0a/0x14/0x16/0x18/0x1a/0x1b/0x12/… | **向量一元数学函数**：0x0a=ABS、0x1b=EXP、0x1a=SIGMOID、0x16=SQRT、0x18=TANH、0x14=LOG、0x12=COS（由 unary 系列差分行得到；同一位置 702/0a/1b/1a/16/18/14/12 只差 b4） | 静态差分（12 个 unary kernel 逐位置 diff） | 中高（静态，未真机跑未验证内核） |
| 0x05/0x0b/0x15/… | 其它一元/特殊（另有 702/15 1918 次、70b 1077 次等） | 静态 | 低 |

- 702 语料统计：n=100083；b4=02 44833、04 23423、01 23029、15 1918、0a 1367、1b 1311、0b 1077、05 1049；reg 最大 0x72。`low>>16` 常见 0xffff/0x3f80/0x8000/0xc000/0x3c80（f32 常量位型）。

### 3.2 0xd20（标量 MOVI）
| b4 | 语义 | 证据 | 置信度 |
|---|---|---|---|
| 0x01 | **MOVI sreg, imm32**（low=imm32；reg 0..0x2e） | lead copyKernel s6=1→改 0/2/3 验证；kc-asm 实测；`d20/01 reg=247` 在语料 0 次 | 高 |
| 0x00 | **MOVI sreg, imm8**（low≤0xf8；可写 0xf7/0xfb 等特殊 sreg） | 语料 n=33576，low 恒 ≤0xf8；copyKernel 0x30/0x60/0x70/0xa0/0xc0/0xc8 | 中高（数值语义未单独真机验证） |
| 0x02 (1787次) / 0x06 (116次) | 未解（可能 reg 到 reg 或特殊搬运） | 静态 | 低 |

- 特殊 sreg 号：`0xf7`(247)、`0xfa`(250)、`0xfb`(251)、`0xf6`(246)、`0x64`(100)、`0x68`(104) 等，像是**控制/条件/流计数寄存器**（不是通用标量数据寄存器）。
- 我的 probe6 试图用 `movi_s(d20/01) s247,1/0` 控制 d44，无效（4 个实验均 not taken，out=0x55）；语料里 d20/01 从不写 ≥0xf0 → 特殊 sreg 需 `d20/00` 或 `d00/d02` 写。

### 3.3 0xd00 / 0xd02 / 0xd22 / 0xd34 / 0xd36 家族
- `0xd00`（n=98562）：b4 子操作码：0x21(23644)、0x20(20679)、0x06(11892)、0x23(11376)、0x13(6693)、0x00(4096)、0x29(4005)、0x15(3419)…；reg 常见 0xfa(16186)、0xf7(7694) 以及通用 sreg；`low` 混有 5 位寄存器字段与 16 位偏移（如 `d00/29 reg=6 low=0x700a`、`d00/20 reg=6 low=0x8006`、`d00/21 reg=247 low=0x80f7`、`d00/13 reg=250 low=0x10013`）。疑为**标量 ALU 的 add/sub/and/cmp/shift + 特殊寄存器读写**。**未解**。
- `0xd02`（n=2018）：b4=0x23(598)、0x06(579)、0x07(263)、0x13、0x14、0x20、0x24、0x11…；`d02/06` 是"读流/参数地址"：`r0←[0x6000]`(out 指针流)、`r2←[0x6002]`(in 指针流)、`r4←[0xa004]`、`r26←[0x18002]`(scatternd)；`d02/13` 读 `[0x6004]`(len) 与 `[0xc004]`(循环计数)。`low` 的 16 位是地址偏移（0x6000/0x6002/0x6004 对应 inline 参数槽 0/2/4，即 slot 字偏移）。
- `0xd22`（n=493，全 b4=0）：如 `d22/00 r28 low=6`（scatternd），小立即数。未解。
- `0xd34`（n=686，**每 kernel 恰好一条**）：b4=0 reg 最大 0x68，low>>16 恒 0；reg=0x68 占 203。疑为 kernel 入口的"函数/DSMEM/参数布局配置"。未解。
- `0xd36`（n=47）：b4=1，reg 0x2c 等；`d36/01 r24 low=0x11`（scatternd）。疑为条件/配置。未解。

### 3.4 0x602 / 0x512 / 0x524（配置与向量 ALU）
- `0x602`（n=85388）：**prologue 配置/寻址设置家族**。b4 分布：0x01(15697)、0x14(14968)、0x00(9317)、0x30(5715)、0x31(5280)、0x33(3272)、0x20(2947)、0x03(2676)…；reg 0..0x48；b5l 多为 0xf（77159）。copyKernel prologue 用到的具体：
  - `602/30 low=0x1100 reg=0 b5l=1`（0x10）与 `602/31 low=0xa reg=0`（0x18）
  - `602/20 low=0x1100 reg=8`（0x28）
  - gatherFloat 的 `602/11 low=0x11011 / 602/16 low=0x500c / 602/18 low=0x600d / 602/25 …`（配合 c00/702/442 生成地址）
  - 语义：**VMEM/TMA 流水线配置（地址源选择、步长/类型、mask 等）**，未逐位解出。b4=30/31/20 正好出现在 copyKernel 的"1 字节流式访存"prologue，且 `f32k` 错配会 StreamSync=14。
- `0x512`（n=18311）：b4=0，reg 0..0x1f（vreg 空间），b5l 有 0xf/0/1/2/3；`low` 高 16 位多为 0x100/0x2c00/0x2e00/0x2d00…；如 padFloat 0x470 `512/00 r1 low=0x13001105`。疑为**二元向量 ALU（vreg= vreg op vreg，low 打包源/目的）**或向量指令。未解。
- `0x524`（n=6160）：b4=0，reg 0..0x48，low>>16 常见 0x501/0xf00/0x3500…；疑为向量 ALU 的另一形式（带 sreg 源 0x501?）。未解。
- 结论（问题 2 的诚实回答）：本会话**没有**把 d00/602/512/524 的算术语义（loop counter/compare/add/sub/and/shift）逐条解出；已确定的是：`d20/01/00`=MOVI、`702/02`=MOVI vreg、`702/0x`=一元函数、`d02/06`=读流/参数窗口、`602/30/31/20`=prologue 访存配置。循环计数实际走**特殊 sreg（s250/s247）链**：`d02/13 r250←[0x6004]`（len）→ `d20/01 s10=-1` → `d00/29/d00/20` 链 → `d20/00 s8=0xf7` → `d00/20 s6←[0x6008]` … → `d44 s247`（len==0 时跳）。具体每条 d00 的运算未定。

### 3.5 0x700 / 0x710
- `0x700`（n=979）：b4=0x10 占 738（另有 1b/18/b/a/17/1a/14…）；reg 0..0x17；low>>16 恒 0。`700/10`：reg=0..2，low ∈ {2,4,6,8,0xa,0xc,0xe,0x10,0x12,0x14,0x18,0x1c?}（top：4:218, 8:94, 16:75, 4 reg1:73, 2:44…；copyKernel=8、rotate=0xc、gather=4、unaryABS=8、DemoAdd=0xc）。疑为 **kernel 入口配置**（grid/block 维度、dsmem 大小、参数个数之类），未验证；与 ABI/sreg/vreg/dsmem 数值无简单对应（已检验不匹配）。
- `0x710`：语料中**未出现**（0 次）（draft 提及，实测无此 op）。
- 推论：`700/10` 只出现在部分 kernel（738 次），不是所有 kernel 必需；对自写内核可省略（kc-asm 的 fill/zero/copy 骨架未用 700/10 而能跑）。

---

## 4. 分支与同步

### 4.1 分支家族（全部 PC 基址：target = (branch_pc / 8 + imm) * 8，imm 为 s20 有符号，low[19:0]）
| op/b4 | 语义 | reg 字段 | 证据 |
|---|---|---|---|
| `d44/02` | 条件分支（reg=0xf7 → s247 条件） | 0xf7（特殊 sreg 号） | copyKernel 0x78：len=8 不跳；len=0 跳；`probe7/d44x` imm=13→EXIT(idx28) 0.91ms 正常；next 基址会落 idx29 NOP→越界挂起 |
| `d4c/02` | 条件分支（reg=0xfa → s250 循环计数） | 0xfa（另有 f7/f6 少量） | lead copyKernel 0xd8 imm=-10→0x88；imm=2→0xe8 EXIT；imm=-11→0x80 |
| `d54/02` | **无条件跳转**（基本块布局/回边） | 恒 0 | `probe5/d54a,d54b` imm=1 落 PC 目标；`probe7/d54self` imm=0 自环挂起；语料 n=3603 |
| `d44/04` | reg=0x64，b5l=0，low>>16=0xffff（250 次） | 0x64 | 未解（疑 call/特殊分支） |
| `d4c/06` | reg=0，low>>16=0/0xf（2522 次） | 0 | 未解（疑 loop 结束/其它条件形式） |

- **d44 基址结论**：PC 基址（`target = PC + imm*8`）。静态回归的 next-PC 结果不成立（lead 的 br_78_14：len=0 时 imm=14 PC 目标=0xe8 EXIT 正常退出；next 目标=0xf0 NOP→越界；本会话 d44x 再证）。
- **d54 结尾 234 kernel**：全部有更早的 `d40/01` EXIT（234/234）；d54 是尾部块循环/布局跳转（例 padFloat 0x440 EXIT；0x4d0 d54 imm=-14→0x460 回边；主路径 0x150 d44→0x438 epilogue→0x440 EXIT），不会"落下结尾"。
- `d40`：b4=00→NOP（5539 次）、b4=01→EXIT（686 次 = kernel 数）。EXIT 后跟 NOP 填充到 128B 对齐；落到 NOP/文本外会挂起（lead exit_nop 实验）。

### 4.2 d60 同步（b4=1/2/0；reg 恒 0；low 多为 0/1/0x1000/0x7000…）
统计（n=24822）：
- b4=01（12166）：b5l=1(9703 主)、4(7463)、7(2521)、15(500)、5(8)；low 常见 0x0(10311)、0x1000(496)、0x7000(407)、0x3000(193)…。copyKernel 0x90=`d60/01 low=0 b5l=1` 必需（load→store 之间）；unaryABS 0x178=`d60/01 b5l=4 low=0x7000`（store 后/循环间）；padFloat 0x3c0=`d60/02 low=1`。
- b4=02（11073）：b5l=1(8029? 见前表：b4=2 b5l=1 8029 / b5l=3 3044)、low 0/1/2/0xb/0x2…
- b4=00（1583）：b5l=3(1456)、8(105)、15(22)；low 0。
- 解释：d60 = **流水线同步/屏障**，b4 可能是"同步类型/阶段"（1=vector↔VMEM？2=其它？），b5l 可能是"作用域/队列掩码"（1/3/4/7/15），low 可能是计数/掩码。精确语义（谁的 barrier、掩码位含义）**未决**；真机已知：load 后 & movi_v 后到 store 前必须有 `d60/01 low=0 b5l=1`（或等效 sync）。

---

## 5. 最小内核配方（交付给 kc-asm，全部基于已验证指令）

### 5.1 已验证可用的指令（真机）
```
MOVI sreg, imm32      d20/01 reg=sreg low=imm32       (sreg < 0xf0)
MOVI sreg, imm8       d20/00 reg=sreg low=imm8        (可写 0xf7 等特殊；数值语义中等置信)
MOVI vreg, imm32      d20/02 reg=vreg low=imm32       (每 lane 广播；fill 验证)
MOVI sreg→地址流读    d02/06 reg=sreg low=addr16      (用于读参数/地址流；addr16=0x6000+2*slot)
LOAD  vreg←[sreg]    800 reg=vreg b4=0x30 low=0x01000800|sreg b5l=0xf
STORE [sreg]←vreg    820 reg=vreg b4=0x30 low=0x01000800|sreg b5l=0xf
SYNC                 d60/01 low=0 reg=0 b5l=1
COND BRANCH          d44/02 imm  (reg 固定 0xf7，条件= prologue 计算的 s247；len==0 才跳)
LOOP BRANCH          d4c/02 imm  (reg 固定 0xfa；条件=s250)
JMP                  d54/02 imm  (reg=0)
EXIT                 d40/01 ; NOP d40/00
```
> `b5l`/`b4` 字段在 word 中的位置见 `tools/xmnpu_asm.py` 的 `word()`；clone 时务必用 `tools/xmnpu_decode.py` 核对。

### 5.2 骨架（copyKernel，32 词，打印自 `xmnpu_isa.py`/`decode.py`）
```
 0x00 700/10 reg0 low=8            ; prologue 配置（可留可省，kc-asm 自写内核已省）
 0x08 702/02 reg1 low=0xfff
 0x10 602/30 b5l=1 low=0x1100
 0x18 602/31 low=0x0a
 0x20 702/02 reg1 low=0
 0x28 602/20 reg8 low=0x1100
 0x30 d20/01 reg7 low=0            ; s7=0
 0x38 d20/00 reg6 low=7            ; s6=7（后改 1 为 stride）
 0x40 d02/13 reg250 low=0x6004     ; s250 ← len（slot4）
 0x48 d20/01 reg10 low=0xffffffff  ; s10=-1
 0x50 d00/29 reg6 low=0x700a
 0x58 d00/20 reg6 b5l=0 low=0x8006
 0x60 d20/00 reg8 low=0xf7
 0x68 d00/20 reg6 low=0x6008
 0x70 d20/00 reg247 low=6
 0x78 d44/02 imm=13  reg=0xf7      ; len==0 → PC 目标 0xe8 EXIT（PC 基址）
 0x80 d20/01 reg6 low=1            ; s6=stride (=1)
 0x88 800/30 reg0 low=0x01000802   ; load v0 ← [s2]（in 指针流）
 0x90 d60/01 reg0 low=0 b5l=1      ; sync
 0x98 820/30 reg0 low=0x01000800   ; store [s0] ← v0（out 指针流）
 0xa0 d20/00 reg11 low=0xa
 0xa8 d02/06 reg4 low=0xa004
 0xb0 d02/06 reg0 low=0x6000       ; 重读 out 指针流（每轮推进）
 0xb8 d02/06 reg2 low=0x6002       ; 重读 in 指针流
 0xc0 d20/00 reg12 low=7
 0xc8 d20/00 reg13 low=7
 0xd0 d02/13 reg250 low=0xc004     ; 循环计数
 0xd8 d4c/02 imm=-10 reg=0xfa      ; PC 目标 0x88（loop）
 0xe0 d00/21 reg247 low=0x80f7     ; epilogue
 0xe8 d40/01                        ; EXIT
 0xf0 d40/00 ; 0xf8 d40/00          ; NOP 填充
```
- 参数（k_arg，inline，dtype=3=8B，slot=字节偏移 0/2/4/6）：slot0=out ptr、slot2=in ptr、slot4=len、slot6=第 4 指针（未接入）。
- 定制配方：
  - **fill/zero**：把 0x88 的 load 换成 NOP(0xd40/00)，在 0x90 sync 前后放 `d20/02(0x702/02) reg=0 low=const` 再 sync（kc-asm 的 fillKernelAB/A5 已验证；注意 0x702/02 直接使用 b4=0x02）。
  - **copy（u8 1B 流，原版）**：b4=0x30 low=0x01000802/0x01000800，s6=1，len=N → N 字节。
  - **copy f32**：load `800/00 reg0 low=0x04000802 b5l=0xf`，store `820/00 reg0 low=0x04000800 b5l=0xf`，0x80 的 `d20/01 s6,4`，len=N → N×4 字节（probe8 f32s4a：len=8 拷 32B，StreamSync=0）。
  - **copy f16**：load `800/50 reg0 low=0x02000802`，store `820/50 reg0 low=0x02000800`，s6=2，len=N → N×2 字节（probe9 f16s2a：len=8 拷 16B；f16s2b len=4 拷 8B）。
  - **stride2/3（u8 下跳采）**：0x80 的 `d20/01 s6,1` 改 s6=2/3（lead 验证：改 imm 只拷偶数/3 倍数下标；probe9 u8s2 复核偶数下标）。s6 = **指针流字节步长**（不是元素下标步长；f32/f16 必须分别=4/2）。
  - **显式地址版（不依赖指针流）**：见 5.3 `memov` 模板——用 `movi_s sreg, VA` + load/store `low b0=sreg`；注意 naive 分配器固定 VA（out=0x1000/in=0x2000），通用场景仍应用指针流。
  - **一元数学（如 exp/abs）**：静态差分显示 `702/0a..1b` 即可，但未真机验证，仅可在受控条件下试。
  - **dtype 选择速查**：u8 → b4=0x30/b3=1/s6=1；f16 → b4=0x50/b3=2/s6=2；f32 → b4=0x00/b3=4/s6=4；b1 统一 0x08，b2=0，b5l=0xf。load 与 store 同 b4/b3，只有 low b0(sreg) 与 op 不同。
  - **四参数（第 4 个指针）**：暂不可行（slot6 地址流读取失败）；变通：一次传 out/in/len 三参、把第二输入放在共享缓冲/由 host 预置，或分两次 launch。

### 5.3 memov 最小配方（本会话真机验证：out[0]=in[0]）
```
prologue0..14 = copyKernel 0x00..0x70 原样
idx15 d44/02 imm=exit_idx-15         ; 若 len==0 跳到 EXIT（PC 基址；不跳则进 body）
idx16 d20/01 reg0 low=0x1000         ; s0 = out VA
idx17 d20/01 reg7 low=0x2000         ; s7 = in VA
idx18 800/30 reg0 low=0x01000807     ; v0 ← [s7]
idx19 d60/01 reg0 low=0 b5l=1        ; sync
idx20 820/30 reg0 low=0x01000800     ; [s0] ← v0
idx21 d40/01                         ; EXIT ; 其余 NOP 填充到 128B
```
运行结果：out[0]=0x0b（=in[0]），out 其余 0x55；0.90ms。

### 5.4 kc-asm 可以直接用的字段含义修正表
- `vmem_load/vmem_store` 的 `low` 中 **byte0 = 地址 sreg 号**（不是 arg slot）；想要"读 slot N 的指针"需先用 `d02/06 reg=某 sreg low=0x6000+2N` 把指针读进 sreg，再让 VMEM 的 b0 指向该 sreg；或沿用 copyKernel 的"指针流重读"模式。
- `d44`/`d4c`/`d54` 基址统一为 **PC**（`target = (pc_word_index + imm)*8`）；`xmnpu_asm.py` 的 `br_d44` 默认 `base="next"` 是错的，应改 `base="pc"`（`br_d4c` 已 pc；`br_d54` 默认 next 也错）。
- `d44@0x78` 的 imm 取决于你 kernel 里 EXIT 的下标：`imm = exit_idx - 15`（copyKernel exit_idx=29 → imm=13，因为 0xe0 epilogue 也在路径上；若你的 body 直接 `EXIT` 在 idx21 则 imm=6）。
- `movi_s`（d20/01）不要往 0xf0+ 特殊 sreg 写；`movi_s_short`（d20/00）才是语料中写特殊 sreg 的形式。
- `d54` 是无条件跳转（用来做布局/回边），不要用作"条件退出"。
- `b4` 是 dtype 字段，但 f32 需要配套 prologue 配置（`602/30/31/20`），copyKernel 的 prologue 是 1 字节流式模式；在它里面强行用 b4=00 会 StreamSync=14（但会先搬完再报错，别当稳定功能用）。

### 5.5 关于二进制公式/命令行中的注意事项
- `xmnpu_elf_run` 的 `--out-file NAME:path`：文件名不要带 `out:` 前缀（实际写 `p5_memov.bin` 之类到 cwd）；本会话探针文件名以 `out:` 开头导致拉取失败，实际落盘为裸名。
- toybox `od` 参数与 host 不同，检查字节请 `adb pull` 到 host 后用 python 看。

---

## 6. 其它家族速查（静态，置信度低，供后续）
- `0xa00/0xa20`（各 6154/4856 次）：reg 0..0x1f（vreg 空间），b4=0/0x50/0x20/0x30/0x10，low>>16 常见 0x210/0x410/0x110…，b5l 有 0(4177)/0xf(1266)。疑为 **TMA / 共享内存 ↔ vreg 的块搬运（tensor load/store）**；与 800/820 的"全局内存"不同（unaryABSFloat/rotate/DemoAdd 用 a00/a20 搬运 tile，再配合 602/11/16/18 等配置，最后 800/820 搬结果）。
- `0xc00`（16175 次）：b4=0x20(9384)、0x50(3700)、0x30(2974)；reg 0..0x6a；low>>16 0..5；疑为**共享内存地址/描述符生成**（gatherFloat 中 `c00/20 r3/r9/r10 low=0x…800` 后 800 b0=3/5/9/10 使用）。
- `0x442`（1518 次）：b4=0/1，reg 0..0x1f，low>>16 0/0x100/0x200…；疑为向量寄存器立即数/配置。
- `0x4c2`（2228 次）：b4=0/1，reg 0..0x1f，low>>16 0x200/0x300/0x800…；疑为向量 ALU/转换。
- `0x612`（未列统计）与 `0x602` 相似；`0x602` 的 b4=0x14（14968 次）疑为 `sreg = vreg/scalar` 配置类。

---

## 7. 未决问题清单（按优先级）
1. **0x6000/0x6002 地址流机制**：为何每轮读取会推进？与 s6 的关系？配额/副作用（probe4 额外读挂起）？如何读 slot6（第 4 参数）？
2. **b4/dtype 与 prologue `602/30/31/20` 的配套规则**：f32/f16 正确配方；b4=08（b0=0x68）语义。
3. `low[15:8]`/`b5l` 在 VMEM 中的意义（0x08/0x09、0xc/0x1c、0/0xf）。
4. `d00/06/13/15/20/21/29` 各子操作的算术语义（add/sub/and/cmp/shift）与特殊 sreg（f6/f7/fa/fb）的角色；d44 条件极性如何由 prologue 链计算。
5. `d60` b4=0/1/2 与 b5l=1/3/4/7/15 的精确作用域/掩码。
6. `d34`（每 kernel 一条）、`d36`、`d22` 的语义。
7. `700/10` low 与 reg 的语义（是否 grid/block/dsmem 配置）；`0x710` 未见于语料。
8. 二元向量 ALU（`512`/`524`/`4c2`/`442`）与 `702/0x` 一元函数的完整映射（unaryABSFloat 静态差分给出 0a/1b/1a/16/18/14/12，但未真机验证；该内核历史上有风险，勿直接盲目跑）。
9. `d44/04`（reg=0x64）与 `d4c/06`（reg=0）两种非标准分支形式。

---

## 8. 复现材料
- 探针：`/tmp/p4/probe4.py`（sregR/arg4R/width4/d44base2）、`/tmp/p5/probe5.py`（memov/memov2/f32k/d54a/d54b/d44p）、`/tmp/p6/p6.py`（T1/T2 v0/v1）、`/tmp/p7/p7.py`（d44x/d54self）。
- 设备侧：`/data/local/tmp/fsr4_npu/xmnpu/{probe4,probe5,p6,p7,p8,p9}.elf` 与 `run4.sh`/`run5*.sh`/`run6.sh`/`run7.sh`/`run8.sh`/`run9.sh`，输出 `p5_*.bin`/`p6_*.bin`/`p7_*.bin`/`p8_*.bin`/`p9_*.bin`。
- probe8：`/tmp/p8/p8.py`（f32s4a/f32s4b/f16s2/f32s1）；probe9：`/tmp/p9/p9.py`（f16s2a/f16s2b/f32s4c/u8s2）。
- 解码器：`tools/xmnpu_decode.py`（`--elf --kernel --disasm`、`--stats`、`--diff`、`--fields`）。
- 语料缓存：`/tmp/kc-isa2/corpus.pkl`（{module, kernel} → words/abi/info/arg）。

---

## 9. 后续 ALU/602/512/524/4c2 真机结果（2026-12-17 15:20–15:40，kc-isa2 续）

> 本节为 §3 的补充与修正；所有实验用 `tools/xmnpu_asm.py`（`mk()` 骨架：copyKernel 15 词 prologue + d44 early-exit）+ `mkern(vreg=20)`，设备 `xmnpu_elf_run --arg ptr:out:256:zero --arg ptr:in:256:in --arg u64:16 --dump out:8/12`，全部 StreamSync=0（无挂起）。探针：`/tmp/kc-isa2/p5/p24.py`、`p25.py`、`p26.py`、`p27.py`、`p28.py`，ELF `p24.elf`/`p25.elf`/`p26.elf`/`p27.elf`/`p28.elf`。

### 9.1 0x602 字段布局（本次确定，高置信）
对 `0x602` 的所有 b4 子操作（二元/一元/配置）统一：
```
word: op=0x602, b4=子操作, reg = 目的 vreg
      low[7:0]   = srcA vreg
      low[11:8]  = mode（1=正常计算；0 视为"直通/特殊"，见下）
      low[15:12] = srcB vreg
      low[31:16] = 未用（本次测试恒 0）
```
证据：① 语料反汇编自洽：`quantPerLayer__halffloatint16_t` 0x140 `602/31 r1 low=0x2101` = v1 ← op(v1, v2)（前文 0x138 刚设 v2=0.5），0x148 `602/01 r1 low=0x1100` = v1 ← op(v0, v1)，0x168 `602/07 r0 low=0x3102` = v0 ← op(v2, v3)；gatherFloat 0x150 `602/11 r3 low=0x2005` = v3 ← op(v5, v2)；rotateFloat `602/30 r0 low=0x1100` 等。② 真机 p28：对固定输入 v1=2.0/v2=3.0（f32）与 v1=10/v2=20（int32 bits），`602 b4 reg=0 low=0x2101` 输出见下表，结果与字段完全对应（若把 srcA/srcB 对调，f32 min/max 仍一致但 0x01 add 一致；**以 sub/add 的配对 0x0a/0x1b 等非对称 op 可区分**；且 0x602/31 在语料中的用法（v1←op(v1,v2)）与 0x2101 的 srcA=1=reg 自洽）。

### 9.2 0x602 子操作表（真机 p28：输入 f32(2.0,3.0)→out[0]，int32(10,20)→out[1]）
| b4 | f32(2.0,3.0) 输出 | int32(10,20) 输出 | 结论 | 置信度 |
|---|---|---|---|---|
| 00 | `0x40c00000`=6.0 | 0 | **f32 MUL**（2*3=6；int 情况下 subnormal 10*20 下溢=0） | 高（与 kc-tiler 一致） |
| 01 | `0x40a00000`=5.0 | 30 | **f32 ADD**（2+3；int bits 为 subnormal 尾数相加 10+20=30） | 高 |
| 02 | `0x40000000`=2.0 | 10 | **f32 MIN** | 高 |
| 03 | `0x40400000`=3.0 | 20 | **f32 MAX** | 高 |
| 04–09 | 0 | 0 | 未解（(10,20) 全 0；可能为比较/掩码/位运算，需换输入如 0xffff/0x0f0f 再测） | 低 |
| 0a | `0x42004000`=32.0625 | 0 | 未解 | 低 |
| 0b | 2.0 | 10 | MIN（f32；与 02 结果相同，或为 NaN 变体） | 中 |
| 0c/0d | 0 | `0x0014000a` | 两 16-bit 打包（low16=10, high16=20），疑 pack/zip | 低-中 |
| 0e–11 | 0 | 200 | **int MUL**（10*20；可能为 u8/s16 家族，f32 bits 低字节为 0 → 0） | 中高 |
| 12/13 | 0 | `0x10100000` | 未解（`0x10100000` 恰 = 0x40000000*0x40400000 >> 32，疑 mul-high 或第二次测试沿用首结果） | 低 |
| 14–19 | `0x80400000` | 30 | **int32 ADD**（0x40000000+0x40400000=0x80400000，10+20=30） | 高 |
| 1a | `0xffc00000` | -10 | **int32 SUB**（0x40000000-0x40400000=0xffc00000，10-20=-10） | 高 |
| 1b–1d | 2.0 | 10 | int MIN | 中 |
| 1e/1f | 3.0 | 20 | int MAX | 中 |
| 20/24/25 | 0 | 0 | 未解 | 低 |
| 30 | 2.0 | 0 | 疑 f32 MIN/直通（仅 1 个数据点） | 低 |
| 31 | 3.0 | 30 | 同 0x01/0x03 结果；**注意语料 602/31 在 prologue 常与 0x2101 搭配，疑非普通 ALU，需再测** | 低 |
| 33 | 0 | `0x00a00000` | 未解 | 低 |
| 34 | 0 | 0 | 未解 | 低 |

- **sub 存在**：`0x602/1a` = int32 SUB（10-20=-10 且 f32 bits 0x40000000-0x40400000=0xffc00000），这是 lead 要的 "sub 未扫" 结论（仅 int 家族；f32 SUB 未见：0x04..0x09 对 f32 2.0,3.0 输出 0，未发现 f32 sub；**待测**：可能 f32 sub 是 0x04 需要 srcA/srcB 顺序（sub 非交换）——本测试 srcA=v1=2, srcB=v2=3，若为 2-3=-1 应显示 0xbf800000，实际 0，故 0x04..0x09 ≠ f32 sub；结论：**f32 减法未找到**）。
- `mode`（low[11:8]）：本次 mode=1；probe10 早期 512/524 的 mode=0 行为异常（见 9.4）；602 的 mode=0 未单测，列未决。
- 与 kc-tiler 结论关系：kc-tiler 的 "0x602 b4=0x00 mul、0x01 add、0x02 min、0x03 max（f32/u8；f16 用 0x600 家族）" 与本表一致；本表补出 **int32 家族 14/1a（add/sub）、0e..11（mul）、1b..1f（min/max）** 以及 00..03 的 f32 语义由真机 f32 输入直接确认。
- `0x600` 家族（f16 对应）本次未测（语料存在；dtype 区分类似 0x602）。

### 9.3 0x512 / 0x524 / 0x4c2：不是二元 ALU（真机 p28）
输入 v0=10, v1=20, v2=7, v3=5, v4=40；op b4=0，reg=0（dst=v0），low 变体；out[0]=v0，out[1]=v1（用 s2=0x1004 存 v1，见 9.5）：

| op | low | v0 结果 | v1 结果 | 说明 |
|---|---|---|---|---|
| 512 | 0000 0100 | 10 | 20 | 源 = low[15:12]=0 → v0 |
| 512 | 1100 | 20 | 20 | 源 = low[15:12]=1 → v1 |
| 512 | 2100 | 7 | 20 | 源=2 → v2 |
| 512 | 1101 | 20 | 20 | low[7:0]=1 不影响（仍取 srcB=1） |
| 512 | 1102 | 20 | 20 | low[7:0]=2 被忽略 |
| 512 | 2101 | 7 | 20 | srcB=2 |
| 512 | 3102 | 5 | 20 | srcB=3 → v3=5 |
| 512 | 0101 | 10 | 20 | srcB=0 |
| 512 | 1000 | 20 | 20 | mode=0 仍取 srcB=1 |
| 512 | 1110 | 20 | 20 | low[7:0]=0x10 忽略 |
| 524 | 0100 | 10 | 20 | 源 = low[7:0]=0 → v0 |
| 524 | 1100 | 10 | 20 | srcB=1 忽略 |
| 524 | 2100 | 10 | 20 | 忽略 |
| 524 | 1101 | 20 | 20 | low[7:0]=1 → v1 |
| 524 | 1102 | 7 | 20 | low[7:0]=2 → v2 |
| 524 | 2101 | 20 | 20 | low[7:0]=1 → v1 |
| 524 | 3102 | 7 | 20 | low[7:0]=2 → v2 |
| 524 | 0101 | 20 | 20 | low[7:0]=1 → v1 |
| 524 | 1000 | 0x1000 | 20 | mode=0 异常（low 自身？） |
| 524 | 1110 | 0xfcc8c779 | 20 | low[7:0]=0x10 越界 → 垃圾 |
| 4c2 | 全部 10 个 low 变体 | 0 | 20 | 全部 v0=0；**本轮未见 v1 变化/非零输出**；与 probe10 C 组旧的 4c2 结果（0x0100→10 等）矛盾，旧结果疑受 9.5 的 sreg 存储陷阱污染，以本轮为准 |

**结论**：
- `0x512/00` 行为 = **vreg→vreg 搬运，源 = low[15:12]（srcB），dst = reg**；`0x524/00` = **vreg→vreg 搬运，源 = low[7:0]（srcA），dst = reg**。本轮（low[31:16]=0）**没有观察到任何二元 ALU 语义**；二者更像是"向量寄存器 move/select"（或某个需要 high16 配置才激活 ALU 的模式——语料中 512/524 的 low 常带非零高 16 位，如 `512/00 r1 low=0x13001105`、`524` low>>16 常见 0x501/0xf00/0x3500，**high16 的作用未测**）。
- `0x4c2` 本轮 10 组 low 全 0 输出（v0 被写为 0）——要么是把操作数当条件/掩码（10/20/7/5 非 0 却给 0），要么与 high16（语料 `4c2/00 low=0x04003102`，b3=4）有关；**未找到二元 ALU 证据**；列为未解。
- 置信度：512 src=low[15:12]、524 src=low[7:0] 为高（多组交叉验证）；"不是（low[31:16]=0 时的）二元 ALU" 为中高；"4c2 语义" 未解。

### 9.4 0xd00 标量族：仍未解，但已排除/收窄
- 字段形状（全语料统计）：`d00` 的 low 呈 `low = (hi16<<16) | (X4<<12) | val`（X4=low[15:12]，val 常为 sreg 号或小立即数），reg 为另一 sreg；例子：`d00/20 r6 low=0x8006`（X=8, val=6=reg）、`d00/20 r6 low=0x6008`（X=6, val=8）、`d00/29 r6 low=0x700a`（X=7, val=0xa=s10）、`d00/21 r247 low=0x80f7`（X=8, val=0xf7=reg）、quant `d00/04 r62 low=0x63062`（hi=6, X=3, val=0x62=reg）、gather `d00/20 r12 low=0xb002` 等。
- copyKernel 条件链（0x48–0x78）：`d20/01 s10=-1` → `d00/29 s6 low=0x700a` → `d00/20 s6 low=0x8006` → `d20/00 s8=0xf7` → `d00/20 s6 low=0x6008` → `d20/00 s247=6` → `d44/02`（len==0 时跳走）。**推断**：d00 是"两 sreg 之间的运算（低 12 位为源/立即数，[15:12] 为 sub-op 选择）"，但具体运算（add/sub/cmp/and/shift）本轮**未能**用真机证实（时间不足；地址探测受 9.5 影响）。
- `d02/06`：读参数/地址流（`low[15:0]=0x6000+2*slot` 类；例 copyKernel `d02/06 r0 low=0x6000`、`r2 low=0x6002`、`r4 low=0xa004`），d02/13 写 s250（`low=0x6004`/`0xc004`）。`d02/23`、`d02/07`、`d22/00`、`d34/00` 仍未解。
- 已排除假设：① d00 不是 MOVI（d20 才是）；② 702/01 不是 MOVI（kc-asm 已证）；③ d44/d54 不是 next-PC 基址（见 §4）；④ d00/29 等不是单条"清零/置位"（copyKernel len=8/0 行为由链决定）。

### 9.5 新发现的 sreg/存储陷阱（对写内核/做实验很重要）
- `movi_s(1, x≠0)` 之后，**用 `820/00 low b0=0`（地址 sreg 0）的 store 静默失效**；`movi_s(1,0)` 可恢复；`movi_s(0,0x1004)` 重写 s0 也不能恢复（说明不是 s0 被改）。
- 同理 `movi_s(7, x≠0)` 之后经 s6 的 store 失效（K1/K2/K3/K13 实验）；`movi_s(6,0x1000); movi_s(7,0x1000)`（相等）时又正常。
- `movi_s(2/4/5/7/8/9/11/13/15, 0x1004)` 不影响经 s0 的 store；`movi_s(0,0x1004)` 正常使 s0=0x1004；`movi_s(1,0x1004); movi_s(3,0x1000)` 等组合下 s3 地址正常（V4：out[0]=out[1]=0xbeef）。
- probe14 中 s10/s12/s14 作地址失效（其余 1..9,11,13,15 可用）；probe19 中 s16–31 全部 StreamSync=14（ABI sreg=16 限制）。
- **实验/配方建议**：自定义内核的 VMEM 地址寄存器只用 **s2/s3/s4/s5/s8/s9**（或经 `d02/06` 填的 sreg），**避免把 movi_s 写到 s1/s6/s7/s10/s12/s14**；需要临时地址时可用 s2（in 指针）或 s3/s5/…；本会话的写 out[0] 失败均来自把 `movi_s(1,0x1004)` 放在 store 之前（p24 早期版本因此把 f32 结果全测成 0，修正后得 9.2 表）。
- 机制猜测（未证）：sreg 可能是 32-bit 槽但 VMEM 地址取 64-bit（sreg 对）或 s1/s7 为高半/控制位；s0:64 的地址语义需要后续用 800 读/边界测试验证。

### 9.6 探针可复现命令（本轮）
- `cd /tmp/kc-isa2/p5 && python3 p28.py run`（602 全 b4 + 512/524/4c2，输出 out[0]=f32 结果、out[1]=int 结果；需要 p24–p28 任一 elf 已 push 到设备 `/data/local/tmp/fsr4_npu/xmnpu/`）。
- 依赖修改：`mk.py` 的 `mkern(name, words, args=(0,2,4), dtype=3, sreg=16, vreg=2)`，`mk(body)` 自动加 prologue(15)+d44+body+EXIT；**body 里不要再放 `A.exit_()`**（mk 已加；重复无妨但注意 d44 imm 由 `exit_idx=16+len(body)` 计算 => 若 body 含 exit 则 imm 多 1，会跳过 EXIT 落到 NOP 区 → 3.5s 超时挂起，本轮 p22/p23 的挂起即由此 + 忘记 mk 造成）。

### 9.7 仍未决（下一位接手时优先）
1. f32 SUB / f32 DIV 是否存在（602 b4=04..09、0x0a、0x12/13、0x20/24/25/30/31/33/34 未解；f32 sub 未找到）。
2. 602 的 mode 字段（low[11:8]≠1）语义；`602/30/31/33` 在 prologue 中的真正作用（本轮 0x31 结果与 add/min 冲突，疑与"配置寄存器"混用或需搭配 602/30）。
3. 512/524 的 high16（low[31:16]）作用：是否激活二元/转换模式（语料 512 常见 0x13001105 等）；4c2 的语义（语料 b3=4）。
4. d00 各 b4 的算术含义（建议用"地址 sreg 探测"：量 d00 后的 sreg 值 → 用 s3 作 store 地址，观察 out 槽位变化；避免 s1/s6/s7）。
5. f16 家族 0x600 与 0x602 的对照。
6. sreg 对/高半与 VMEM 地址 64-bit 假设（s1/s7 怪癖的机制）。

---

## 10. 追加（kc-alu-extra，2026-12-17 15:40–16:05）：f16 0x600 家族、二元/一元字段、sreg 标量操作数、clamp 模式、f32 SUB 配方、512/524 high16、d00 续

方法同前：自写内核（`/tmp/kc-isa2/p5/mk.py`：prologue 15 词 + d44 early-exit + body + EXIT，`mkern(vreg=20/32, sreg=16)`），`run_remote` 逐个跑，输出 `--dump out:N`。探针：`/tmp/kc-isa2/p5/p30a.py`（96 内核）、`p30b.py`（64）、`p30c.py`（72）、`p30d.py`（48）、`p30e.py`（9），全部 StreamSync=0 或仅 14/10（无挂起、无超时）。可复用常量/配方见 `tools/xmnpu_kernels_alu3.py`。

### 10.1 关键结论：0x602/0x600 的 low 字段布局与 mode（真机确认）
`low = (srcB<<12) | (mode<<8) | srcA`；`dst = reg`（vreg）。
- **mode=1**：`v[reg] = op( v[srcA], v[srcB] )`，srcA/srcB 都是 vreg 号（4-bit）。
- **mode=0**（**新确认**）：`v[reg] = op( s[srcA], v[srcB] )` —— **srcA 是 sreg（标量寄存器）索引，取该 sreg 的 32-bit 值**。
  证据（p30e，全部数值吻合；StreamSync=14 仅因本内核 ABI sreg=16 < 0x17，非语义错误）：
  | 内核 | 代码 | 输入 | 输出 |
  |---|---|---|---|
  | M0_mul | `d20/01 s23=2.0`; `602/00 r0 low=0x1017` | v1=3.0 | 0x40c00000=6.0 ✓ 3.0×2.0 |
  | M0_max | `s23=6.0`; `602/03 r0 low=0x1017` | v1=2.0 | 0x40c00000=6.0 ✓ max(2,6) |
  | M0_min | `s23=6.0`; `602/02 r0 low=0x1017` | v1=2.0 | 0x40000000=2.0 ✓ min(2,6) |
  | M0_min2 | `s23=-1.0`; `602/02 low=0x1017` | v1=2.0 | 0xbf800000=-1.0 ✓ min(2,-1) |
  | H6_min | `s23=0x4600(f16 6.0)`; `600/02 r0 low=0x1017` | v1=(3.0,-3.0) | 0x4200=3.0 ✓ min(3,6) |
  | H6_min2 | `s23=0x3c00(f16 1.0)`; `600/02 low=0x1017` | v1=(3.0,-3.0) | 0x3c00=1.0 ✓ |
  | H0_mul | `s23=0x4000(f16 2.0)`; `600/00 low=0x1017` | v1=(3.0,-3.0) | 0x4600=6.0 ✓ 3×2 |
  - 注意：`low[7:0]=0x17` 是 **sreg 0x17（=23）**，不是 vreg 23；`d20/01 s23=0` 是 stock 的固定套路（RELU 系列都用它）。
  - mode=2 在 p30a 中与 mode=0 结果相同（T00..U13 全部一致，如 01→5.0、03→3.0、其余 0）——**疑同为 sreg 模式或无效**，未深挖。
- **CLAMP 立即数模式（lead 问）**：
  - `0x602/0x600` 的 MIN(02)/MAX(03) 配 mode=0 即 clamp：`d20/01 sX=imm32`（f32 位型；f16 写 16-bit 值）+ `602/03`（max，下限）/`602/02`（min，上限），`low=(tile<<12)|(0<<8)|X`。
  - stock 证据：unaryRELUFloat `0x1e8 d20/01 s23=0` + `0x1f8 602/03 r1 low=0x1017`；unaryRELU6Float `0x200 d20/01 s0=0x40c00000(6.0)` + `0x208 602/02 r1 low=0x1000`；unaryRELU6Half `0x200 d20/01 s0=0x4600(f16 6.0)` + `0x208 600/02 r1 low=0x1000`（0x00=s0，0x17=s23）。所以 **RELU = max(x, s[0])**，**RELU6 = max(x,0) 再 min(., s[6.0])**，clamp 立即数=通过 `d20/01` 写进 sreg 的 32-bit 值。
  - 我方内核用 sreg 索引 ≤15（如 s3/s5）或把 ABI 的 sreg 开到 ≥24（stock unary 为 sreg=28）。
- **0x700 vs 0x702（一元家族）**：`700/0a` = **f16 的 ABS**，`702/0a` = f32 的 ABS；low[7:0]=src（`0x100|src`），`700/0a low=0x101` 对 v1=(2.0,-2.0) 得 0x4000 ✓，`702/0a low=0x101` 对 v1=-2.0 得 2.0 ✓。unaryABSHalf 用 `700/0a`、unaryABSFloat 用 `702/0a`；**0x700/0x702 只做一元（unary），RELU/CLAMP 不在 0x700/0x702 里，而在 0x602/0x600 的 MIN/MAX+sreg 模式**。
  另：unaryABSHalf 的 a20 是 `a20/50 low=0x02109000`（f16 tile store），Float 是 `a20/00 low=0x04109000`（f32）——a00/a20 的 b4/b3 是元素宽度（f16: 0x50/0x02；f32: 0x00/0x04），与 VMEM 一致。

### 10.2 0x600（f16）子操作表（真机 p30a，mode=1，srcA=1、srcB=2；v1=f16(2.0,-2.0)=0xC0004000，v2=f16(3.0,-3.0)=0xC2004200；out[0]=低半结果）
| b4 | out[0] (f16 lane0) | 结论 |
|---|---|---|
| 00 | 0x4600 = 6.0 | **f16 MUL** |
| 01 | 0x4500 = 5.0 | **f16 ADD** |
| 02 | 0x4000 = 2.0 | **f16 MIN** |
| 03 | 0x4200 = 3.0 | **f16 MAX** |
| 0a | 0xd002 | 未解（f32 下同一 b4 是 f32→f16x2 pack：低16=f16(srcA)、高16=f16(srcB)；f16→? 待解） |
| 0b | 0x4000 = 2.0 | MIN（同 02） |
| 0c/0d | 0x4000 | 与 602 同位置行为（pack/低半），f16 输入下待解 |
| 0e–11 | 0 | 同 602（int 乘，f16 位型溢 0） |
| 12/13 | 0x1080 | 未解（602 下 int 给 0x10100000） |
| 14–19 | 0x8040?（见 10.3） | 疑 int16 ADD（f16 位型） |
| 1a | 0xfe00 | **int16 SUB**（0x4000-0x4200=0xFE00） |
| 1e/1f | 0x4200 = 3.0 | MAX（同 03） |
| 30 | 0x4000 = 2.0 | 返回 srcA |
| 31 | 0x4200 = 3.0 | 返回 srcB |
| 33/34 | 0 | 未解 |
（未单独测 600/14–19；推断 int16 加，留给后续。）

### 10.3 0x602 全 b4 扫描（f32 输入 2.0/3.0，mode=1，srcA=1、srcB=2；p30b 0x00–0x3F 共 64 个）
- 00=6.0(f32 MUL)、01=5.0(f32 ADD)、02=2.0(f32 MIN)、03=3.0(f32 MAX)、0b=2.0(MIN)。
- **0a = f32→f16x2 pack**：`v[dst] = (f16(srcB)<<16) | f16(srcA)`（B0a=0x42004000：高16=3.0、低16=2.0；S0a 反序=0x40004200）✓。
- **0c/0d = 低16打包**：`v[dst] = (srcB[15:0]<<16) | srcA[15:0]`（p28 int 10/20 → 0x0014000a；f32 位型低16=0 → 0）✓。
- 0e–11 = int32 MUL（p28：200）；14–19 = bytewise/int32 ADD（0x40000000+0x40400000=0x80400000、10+20=30）；1a = int32 SUB（0x40000000-0x40400000=0xFFC00000；10-20=-10；**P1a 打包验证**：0x00020001-0x00040003=0xFFFDFFFE ✓ 32 位，不是 16/8 位）；1b–1d = int MIN；1e/1f = int MAX。
- 30 = 返回 srcA（2.0）；31 = 返回 srcB（3.0）；32 = 0x00400000（疑 `srcA>>8`）；2f/36 = srcA（2.0）；其余 04–09、21–2e、37–3f = 0。
- **f32 SUB：不存在**。全 b4 0x00–0x3f + mode=1 下没有 -1.0/1.0/1.5/0.6667 等 sub/div 结果（p30b/p28）。**可用配方**（p30d SUB_A/SUB_B 真机得 0xbf800000 = -1.0 ✓）：
  ```
  movi_v(3, 0x80000000); sync()
  602/14 r4 low=(2<<12)|(1<<8)|3   # v4 = v2 + v3 = 3.0 的位型 + 0x80000000 = -3.0（int32 加=翻符号位）
  sync()
  602/01 r5 low=(1<<12)|(1<<8)|4   # v5 = v1 + v4 = 2.0 + (-3.0) = -1.0
  sync(); store r5
  ```
  （srcA/srcB 交换也行；f16 对应：600/01 加 + 用 int16 加翻符号位，未单测。）
- 0x602 的 b4=33：p28/p30b 给 0（f32）/ 0xa00000（int：10<<20）→ 疑**移位**；34/35→0。04–09 未识别（不排除是别的 bit 位模式激活）。

### 10.4 512/524 的 low[31:16] 与 mode（p30c/p30d，v0=10,v1=20,v2=7,v3=5,v4=40）
- `512/00`：结果 = `v[low[15:12]]`（srcB 搬运），**low[31:16]、low[11:8]（mode）、low[7:0] 全被忽略**：0x00001100/0x01001100/0x01001101/0x01001102/0x05001100/0x04001100/0x00101100/0xff001100 → 全 20；0x01002100 → 7；0x01000100 → 10；0x01001200（mode=2）→ 20。
- `524/00`：结果 = `v[low[7:0]]`（srcA 搬运）；low[31:16]、low[15:12] 忽略；**mode nibble 有效**：mode=1 → v[low[7:0]]；**mode=2 → 0**（0x01001200）；mode=0 → 搬运（0x00001100→10）；0x1000（mode 0 但 srcA=0）→ 0x1000 原样（异常，低 16 位输出=地址本身）。
- **b3=low[31:24]=0x13 → StreamSync=14**（`0x13001100`、`0x13001105`；与 low[7:0] 无关，p30d 拆分确认：0x13001100 也是 14、0x01001105 正常 20）。其他 b3（0x00/01/04/05/ff）正常。→ 语料中 `0x13001105` 类若在 stock 出现应当有前置配置或我此处 b3/字段含义尚未完全对；**仍非二元 ALU**。
- 4c2 未再测（前轮全 0）。

### 10.5 d00 标量（续，仍未完全解）
探测方法：`movi_s(3, s3)`（地址）+ `movi_s(5, s5)`（操作数）+ `d00/<b4> r3 low=(X<<12)|5`（reg=3 写 3）+ `ST(v0=0xbeef, s3)`，看 0xbeef 落哪个 out 槽位 → 反推 s3 结果（规避 s1/s6/s7 陷阱）。p30c/p30d 结果：
- **b4=0x21 有可见效果**：
  - X=0：G0_1(s3=0x1000,s5=4)→0x1004；G0_2(0x1000,0x1004)→0x1004；G0_3(0x1004,4)→0x1004。
  - X=3：与 X=0 三例完全相同（0x1004）。
  → **X=0 与 X=3 是 OR 或 MAX 类**（ADD 会令 G0_2=0x2004 ✗；XOR/AND/MIN 会令 G0_1≠0x1004 ✗）。二者在本组数据上不可区分（待用 s3=0x1004,s5=0x1008 区分：OR→0x100c / MAX→0x1008）。
  - X=1、5、7、9：G*_2(s3=0x1000,s5=0x1004) → 0x1004，其余两例无输出 → 像 `s3 = s5`（MOV）或 `s3 = f(s5)` 返回 s5。
  - X=4：G4_2(s3=0x1000,s5=0x1004) → **0x1014**（0x1000+0x14 或 s5+0x10；G4_1/G4_3 无输出）——未解。
  - X=2 全无输出；**X=6/8/a/b/c/d/f → StreamSync=14；X=e → StreamSync=10**（这些 X 取值非法/需额外条件）。
  - X=0..f 中与 copyKernel 用的低 3 位一致（`d00/29 low=0x700a` 的 X=7 → 本组 X=7 显示 s5 类；`d00/20 low=0x8006` 的 X=8 → 属 StreamSync=14 组……说明 b4=0x20 与 0x21 的 X 语义不同，或"X 是寄存器/立即数区分位"）。
- **b4=0x20**：X=0..9 全部"无 out 写入"（H0_1..H9_1 全 0，StreamSync=0）→ s3 变为 out 外地址或未改（若未改应写 out[0]=0xbeef，实际为 0 → 说明改成了非 0x1000/0x1004 值）。**未解**（可能写高位/条件标志）。
- **结论**：d00 仍未形成可靠配方（相当于"未解"）；仅确认 b4=0x21 的 X=0/3 ∈ {OR,MAX}、X=1/5/7/9 为 s5 直通类、部分 X 触发 StreamSync=14。下一手建议：用 (s3=0x1004,s5=0x1008) 与 (s3=0x0000,s5=0x1000) 两组区分 OR/MAX/ADD，并对 b4=0x20 换 `low[15:12]`/hi16 变化再试（copyKernel 里 d00/20 的 low 有 hi16=0 与 0x6000/0x8000 形态，可能 hi16 是立即数）。

### 10.6 未决（更新列表）
1. f32 DIV、f32 SUB 的硬件编码（本轮 602/00–3f 全扫无；配方替代：`602/14` 翻符号 + `602/01` 加，已验证）。
2. 602/600 的 mode=2 语义；mode=0 时 sreg 上界/混合（是否支持 srcB 也是 sreg？）；602 b4=04–09/33/34 的语义；600/0a、600/12/13 的语义。
3. 602/32 是否移位、移多少；602/30/31 在 prologue 的真实用途。
4. d00 全貌（见 10.5）；d02/06 之外的 d02/xx、d22/00、d34/00 仍未解。
5. 512 b3=0x13 → StreamSync=14 的原因（语料中 512 的 b3 分布/上下文）；524 mode 位表；4c2 语义。
6. f16 的 600/14–19（int16 add?）与 f16 SUB 配方（600/01+flip sign?）未单测。
