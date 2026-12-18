# xmnpu tile/TMA · 共享内存布局 · 同步规则 · 可用配方（kc-tiler 交付）

日期：2026-12-17
tree/task：`tree-ac58dd6671a9e29b` / `kc-tiler-mem`（子代理 `kc-tiler`）
设备：`adb -s 192.168.233.158:5555`，runner `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_elf_run`，
设备锁 `/data/local/tmp/fsr4_npu/.devlock`（`flock -x 0 ... 0< .devlock`），每个自建内核 `timeout 12`。
语料：`artifacts/mac-analysis/kernels/*.elf`（66 ELF / 686 kernels）。
产物：`tools/xmnpu_kernels_tile.py`、`tools/xmnpu_kernels_tile_test.py`、
`artifacts/xmnpu/tile/`（elfs / results / probes / README）。

> 说明：本文中 **[静态]** = 语料统计/字段解码；**[真机]** = 设备上差分或自建内核验证；
> **[候选]** = 有证据但未完全证实。所有结论均可由 `artifacts/xmnpu/tile/probes/` 复现。

---

## 0. TL;DR

1. **tile 路径已打通**：`DemoAddKernel` 的 `a00/00`（TMA tile load → vreg）+ `602/01`（向量 ALU，一条指令 512 lanes）
   + `a20/00`（vreg TMA tile store）组成完整的 **2KB 元素级向量内核**；**自建差分内核 14/14 真机通过**：
   - f32（2KB/tile）：add / mul / min / max / copy
   - f16（1KB/tile）：add / mul / min / max / copy
   - u8 （512B/tile）：add / min / max / copy（**u8 mul 异常**，见 §5）
2. **生成方式**：`tools/xmnpu_kernels_tile.py` 以 stock `elf22_DemoAddKernel.elf` 为模板，
   仅改 `.k_text.DemoAddKernel` 的 5 个 word（55/57/60/62/65），元数据（`.k_abi/.k_info/.k_arg`）不变。
3. **吞吐**：单 block 的 tile 内核受 launch 开销主导（稳态 ~0.75–0.87 ms/kernel，2KB/launch → 2.7MB/s；
   1KB → ~1.2MB/s；512B → ~0.66MB/s）。**stock unary 家族**单 dispatch 处理 8 个 tile（16KB f32，`--block 512`，
   TMA 描述符 `R=8`）稳态 **0.971ms → 16.9 MB/s**，约为标量 copyKernel（4.6MB/s）的 **3.7×**、
   fillKernelAB（9.0MB/s）的 1.9×。
4. **单 dispatch 的 tile 上限是 kernel 侧固定的**（改 TMA 描述符 W/R 不放大搬运量；`--block >512` 不增加；
   `--dispatch >1` 各 block 重复同一 tile）。要处理更大数据只能靠 stock 的“多 tile 循环”（unary 模板）
   或未解的多 block 索引机制。
5. **不要 NOP 数学/变换指令当 copy**：unary 中 8 条 `702/0a`（ABS）NOP 后输出**数据流错位/污染**
   （首差 offset 4098，`d[1024] = A[1024]+A[1536]`），不是纯拷贝。纯 tile 拷贝请用 DemoAdd 模板 + w62=NOP。
6. **负结果**：`a00/a20` 的 `low16` 单独改 0x2000 → `StreamSync=14`（~2.2ms 恢复，非死机）；
   自由改 `602/01` 的 `low` 大部分取值也 `StreamSync=14`（有效操作数组合极少）。
7. 设备时钟状态已核对（未改动）：CPU governor `xres`、min `417792`、max `2899200`；
   内核 freq 列表/顶层含 `440000000` 与 `238740000`，与 lead 要求一致。

---

## 1. 指令字段

### 1.0 word 格式速查
64-bit：`[b7 8b][b6 8b][b5 8b][b4 8b][low 32b]`，`op=((b7<<4)|(b6>>4))`（12b），
`b6l=b6&0xf`，`b5h=b5>>4`，`b5l=b5&0xf`，`reg=(b6l<<4)|b5h`（8b）。
`b3 = (low>>24)&0xff`；`low[23:0]` 是 24-bit 地址/字段区。

实测（真机）template 各字段含义（`602/01 reg=1 low=0x2101` 为例）：
- `op` 家族：`602`/`600` = 二进制 ALU（f32/f16），`702`/`700` = 数学/配置，`a00`/`a20` = TMA tile load/store，
  `c00` = 描述符/参数槽装载，`d60` = 同步/屏障，`d40`/`d00`/`d20`/`d44`/`d4c` = 控制/标量/setup。
- `reg`：宽寄存器号。`602/01 reg=1` 是 vreg1（ALU 目的向量寄存器）；`a00/a20 reg=r` 是 vreg r；
  `c00/20 reg=k` 是 vreg k（≤ `.k_abi.vreg`）；`c00/50 reg=Rs` 是 sreg Rs。

### 1.1 `a00` / `a20`（TMA tile load / store，vreg ↔ 全局内存）

语料统计（66 ELF / 686 kernels）：

| op | b4 | b3（=low>>24） | 元素字节 | 计数 |
|---|---|---|---|---|
| a00 | 0x00 | 0x04 | 4 (f32) | 2934 |
| a00 | 0x50 | 0x02 | 2 (f16) | 2651 |
| a00 | 0x20 | 0x10 | 16 | 256 |
| a00 | 0x10 | 0x08 | 8 | 215 |
| a00 | 0x30 | 0x01 | 1 (u8/i8) | 98 |
| a20 | 0x00 | 0x04 | 4 (f32) | 2469 |
| a20 | 0x50 | 0x02 | 2 (f16) | 1705 |
| a20 | 0x30 | 0x01 | 1 (u8/i8) | 678 |
| a20 | 0x10 | 0x08 | 8 | 4 |

规则：**b4 是“宽度类”，b3 是元素字节数**（b4=0x00→b3=0x04；0x50→0x02；0x30→0x01；0x10→0x08；0x20→0x10），
一一对应，无一例外。`b2=(low>>16)&0xff` 在 f32/f16/u8 常用 `0x10`（`low >> 16 == 0x10`）；
完整 `low[23:0]` = `b3<<24`? 不——`low` 的字节：`low = b3?` 更正：`low` 的 32 位里，`low>>24 = b3`；
`low[23:16]` 对 f32/f16/u8 为 `0x10`（DemoAdd 里 `a00 low=0x04100000` 是 `b3=0x04, low[23:16]=0x10, low[15:12]=0x0, low[11:0]=0`）。

`low[23:12]` 分布（a00，top）：`0x101`(766)、`0x102`(418)、`0x103`(360)、`0x100`(334+237)、`0x105`(266)、`0x104`(261)、
`0x110`(245)、`0x10f`(221)、`0x10e`(196)、`0x010`(201) 等。
→ **tile 槽地址公式 [真机+静态]**：
```
a00/a20 low = (b3 << 24) | (0x10 << 16) | ((0x100 + T) << 12) | 0x000
  示例 f32:
    DemoAdd:  A 槽 T=0 -> low=0x04100000;  B 槽 T=2 -> low=0x04102000;  out T=0 -> 0x04100000
    unary:    load  r1..r8 -> 0x04100000 .. 0x04107000 (T=0..7, 步长 0x1000 = 4KB)
              store r1 .. rN -> 0x04109000, 0x04101000, ..., 0x04100000
  说明：0x1000 步进不是 tile 字节（f32 tile=2KB 但步进=0x1000/4KB；f16 的 low16 不变，仍 0x0000/0x2000…），
  所以 low[23:12] 更像“TMA tile 窗口/描述符行号（tile slot）”，不是字节偏移。0x100 为起始号，代码中常见 +=0x1000 的分配。
```
- f16 与 f32 的 `a00/a20` 只有 b4/b3 变化（`low[23:0]` 完全不变）：→ 真机验证 §4 的关键。
- 其它：`b5l` 常见 0（DemoAdd/Unary 的 a00/a20 是 `b5=0x10`，即 b5l=0）；`reg` = vreg 0..0x1f。
- 否定：`low16`（即 `low[15:0]`）**不能单独从 0 改为 0x2000**（DemoAdd w57/w65 改 `0x04102000` → `StreamSync=14`，
  ~2.2ms 返回）；改 TMA 描述符 W=1024/R=1 也不能扩大搬运量（只搬 2048B，后 2048B 为垃圾）。
  说明 `low` 是“描述符表/窗口索引”，必须与 kernel 内配套的 `702/02`/`602/14`/`602/33` 配置保持一致。

### 1.2 `c00`（TMA 描述符槽装载 / 参数引用）[静态+候选]

语料计数：b4=0x20: 9384、0x50: 3700、0x30: 2974、0x40: 102、0x10: 12、0x00: 3。

配对规律（在 DemoAdd、unary 及多个 xnnl 内核中一致）：
```
对每个 8B inline 参数槽 s（s = 0,2,4,…；DemoAdd 3 个、unary 2 个）：
  c00/50 reg=Rs   low = 0x800 + s             -> 载入 8B 参数/描述符引用到 sreg Rs
  c00/20 reg=k    low = 0x20000 + 0x800 + s   -> 把描述符/参数引用绑定到 vreg k（或描述符表槽）
```
实例（原始 word）：
- DemoAdd：w14 `c0010f5000000800` (c00/50 reg=16, low=0x800)、w15 `c0000f2000020800` (c00/20 reg=0, low=0x20800)；
  w36 `c0010f5000000802` (reg=16, low=0x802)、w37 `c0002f2000020802` (reg=2, low=0x20802)；
  w74 `c0006f5000000804` (reg=6, low=0x804)、w75 `c0002f2000020804` (reg=2, low=0x20804)。
  （`low=0x804` 出现 reg=6 是由于 0x804 槽的 inline arg 是第 3 个 8B 参数；reg 编号与 sreg 分配相关）
- unaryABSFloat：w9 `c000cf5000000800` (c00/50 reg=12, low=0x800)、w10 `c0000f2000020800` (c00/20 reg=0, low=0x20800)、
  w106 `c000cf5000000802` (reg=12, low=0x802)、w107 `c0001f2000020802` (c00/20 reg=1, low=0x20802)。
- 交叉佐证：`elf59_pool2D_specialcase_c32x_k16` 有 2 个 8B + 1 个 4B 参数，c00 low 恰为 {0x800, 0x802}，无多余项。
- 语料里 c00/50 low 高发值：`0x800`(331)、`0x802`(281)、`0x804`(135)、`0x80e`、`0x812`、`0x840` 等（0x800 区）；
  c00/20 low 高发值：`0x20800`(418)、`0x20802`(276)、`0x28800`、`0x38800`、`0x48800`、`0x58800`（高位 0x20000×k + 区）。
- 因此 `low` 的高位段（`0x20000` 起）是 **每个 TMA 描述符/参数块对应的“描述符上下文区”** 编号；`0x800+s` 是
  **inline 参数槽区**（s 为 8B 槽号）。`reg` 与 `.k_abi.vreg` 一致（DemoAdd vreg=3 见 reg 0/2；unary vreg=10 见 reg 0/1）。

**未决**：c00/50 与 c00/20 分别是“读参数到 reg”还是“设置描述符寄存器”无法只从静态确定；真机差分（NOP 单条）未做
（风险：c00 若缺失可能导致描述符无效 → `StreamSync=14`，可恢复）。建议后续用 DemoAdd 做单条 NOP 差分定位。

### 1.3 `702` / `700`（配置 / 数学 / 向量寄存器的移动）

语料 `702` b4 top：`0x02`(44833) `0x04`(23423) `0x01`(23029) `0x15`(1918) `0x0a`(1367 ABS) `0x1b`(1311 EXP) `0x0b`、`0x05`、`0x13`、`0x1a`、`0x09`、`0x17`、`0x14`、`0x19`、`0x16`。
- `702/02`（b4=2）：**标量/立即数配置槽**（movi_v 类）：
  - `reg=1, low=2|1|0`：**dtype 宽度码**：f32=2、f16=1、u8=0（真机：只改这一条 + a00/a20 的 b4/b3 即可切 dtype）。
  - `reg=2..r8, low=(k-1)*tile_bytes`：tile 窗口偏移（f32：`0x800,0x1000,…,0x3800` 步长 0x800=2KB；f16：`0x400,…,0x1c00` 步长 0x400=1KB）；
    unary 中 `r9 low=0x10000`。
  - DemoAdd 中 `r2 low=0x2000` 然后 `0x4000`（两条切换；与 unary 的 0x800 步长不同，语义=描述符 TMA 上下文/窗口基址配置，待定）。
  - `702/02 reg=1 low=0xABABABAB` 探针：输出仅 C 前 4B = ABABABAB，其余 2044B 垃圾；→ **702/02 不是 tile 广播**，
    vreg 在此语境像标量/首元素写入。
- `702/04`（b4=4）：地址/指针类 setup（unary w23/w120：`low=0x101`/`0x100`）。
- `702/01`（b4=1）：参数搬运/寄存器设置（unary w20 `r1 low=0`、w21 `r2 low=0x12`、w117/w118 `low=1/0x12`、w126 `low=0x10000`）。
- `702/0a` = ABS（f32）、`700/0a` = ABS（f16）：unaryABSFloat 每 tile 一条；**不可 NOP 当 copy**（见 §5）。
- 数学/单目 op 编码与 b4 映射（unary 全家族分析）：`0a`=ABS、`11`=SIN、`12`=COS、`14`=LOG、`15`=ATAN、`16`=SQRT、
  `17`=RSQRT、`18`=TANH、`19`=ERF、`1a`=SIGMOID、`1b`=EXP；f32 用 `702`，f16 用 `700` 同 b4。
- **700/710**：`700/10` 每 kernel 入口一条（`low=0x08` copyKernel / `0x0c` DemoAdd / `0x0d` rotate? 等；语料 738 次）；
  `710` 语料 0 次。作用未解（候选：内核级配置/维度控制），本项目的自建内核不改它也能工作（沿用模板值）。

### 1.4 `602` / `600`（向量二进制 ALU）与 tile 配置

语料 `602` b4 top：`0x01`(15697 add) `0x14`(14968) `0x00`(9317 mul) `0x30`(5715) `0x31`(5280) `0x33`(3272) `0x20`(2947)
`0x03`(2676 max) `0x15` `0x34` `0x04` `0x07` `0x1d` `0x1f` `0x26`…（f16 的同 b4 在 `600`）。

真机**已验证**的二进制 ALU（`low=0x2101`、`reg=1` = v1 ← v1 op v2）：
| b4 | 操作（f32：602；f16：600） | 备注 |
|---|---|---|
| 0x00 | mul | f32/f16 通过；**u8（602/00）异常输出 0** |
| 0x01 | add | f32/f16/u8 均通过 |
| 0x02 | min | f32/f16/u8 均通过 |
| 0x03 | max | f32/f16/u8 均通过 |
| 0x04.. | 语料存在（如 0x06/0x07/0x09），未逐个验证 | 包含 NEG 等（`602/01 low=0x40110a` 在 unaryNEG） |

- 验证方式：A=[...], B=[...]，C = op(A,B)，512 lanes 全覆盖 512/512 字节一致（f16/f32 为精确浮点值；u8 按 mod 256）。
- **u8 特殊**：`602/00` 在 f32 是 mul 但 u8 配置下输出全 0（16/512 仅零元素匹配）→ **u8 不能照抄 b4 表**，至少 mul 需要另一编码（未找到）。
- **subtract 未找到**：扫描 `602/01` 的 low 0..0xfff 与 b4 0x04..0x3f 没找到 A−B（有效 low 组合极少，见 §5）。
- tile 配置指令（保持模板原值即可，改它们需要同步改布局）：
  - `602/33 reg=0 low=0x1100`：tile load 通道配置（DemoAdd w56、unary w36）。
  - `602/14 reg=r low=(r<<12)|0x100`：tile 窗口地址配置（unary w39 `r2→0x2100`、w41? r3→0x3100…；DemoAdd w59 `r2→0x2100`）。
  - `602/31 reg=r0 low=0x2100`（DemoAdd w64）：tile store 通道配置。
  - `602/01 reg=1 low=0x2101`：即上表 ALU；low 里包含操作数/目的选择（`0x2101`：目的 v1、A=v1、B=v2；`0x2102`→2B；`0x1201`→A；`0x2100`→B；`0x0001`→0）。
  - `600/01`…：f16 对应家族（f32 的 602 换成 600；真机确认）。

### 1.5 `d60` 同步/屏障 [静态+真机部分]

语料 (b4, b5l) 频次 top：`(02,1)` 8029、`(01,4)` 7463、`(02,3)` 3044、`(01,7)` 2521、`(01,1)` 1674、`(00,3)` 1456、
`(01,15)` 500、`(00,8)` 105、`(00,15)` 22、`(01,5)` 8。
DemoAdd 中位置（原始 word）：
- w61 `d600040100000000` = d60/01 b5l=4 low=0：tile load（a00）之后、ALU 之前 → **load 完成等**。
- w53/w66 `d600070100000000` = d60/01 b5l=7：store 之后/循环边界（load 输入/输出依赖）。
- w67/w52 `d600030200000000` = d60/02 b5l=3：ALU/循环尾（在 unary 里也出现在循环头 w30/w31 `d60/00 b5l=3`）。
- unary w96 `d600040100007000` = d60/01 b5l=4 low=0x7000（load 后）；w99 `d60/01 b5l=7`（store 后）。
- 实测：只用标量 VMEM 时 `d60/01 b5l=1` 的全局 load→use→store 顺序必需（前序笔记）；tile 指令**沿用模板同步点**后功能正确；
  未做删同步差分（候选：缺 load 同步会读到旧 tile 或挂起）。
- 同步点经验规则（工作假说，按模板保留最安全）：load 后 `d60/01 b5l=4`；ALU 后 store 前模板自带 `702/02`+`602/31`；
  store 后 `d60/01 b5l=7` + `d60/02 b5l=3`；epilogue `d60/00 b5l=3`。

---

## 2. dtype 编码总表（真机 + 语料一致）

| dtype | 元素字节 | 702/02 r1 码 | a00/a20 b4 | a00/a20 b3(low>>24) | ALU 家族 | tile 字节（512 元素） | TMA fmt（runner `--arg tma:`） |
|---|---|---|---|---|---|---|---|
| f32 | 4 | 2 | 0x00 | 0x04 | 0x602 | 2048 | 3 |
| f16 | 2 | 1 | 0x50 | 0x02 | 0x600 | 1024 | 2 |
| u8 | 1 | 0 | 0x30 | 0x01 | 0x602 | 512 | 1 |
| (f8/i8?) | 1 | — | 0x30? | 0x01? | — | 512 | 1 |
| 8B 类 | 8 | — | 0x10 | 0x08 | — | 4096? | 未测 |
| 16B 类 | 16 | — | 0x20 | 0x10 | — | 8192? | 未测 |

- 描述符 `--arg tma:BUF:FMT:GID:WxR`：`FMT` 与 dtype 对应（3=f32, 2=f16, 1=u8），`GID`=0/1/2（参数槽里的第几个 TMA 描述符），`WxR`=宽度×行数。
- `DemoAdd` 的 `.k_arg` = 6 个 inline（slot 0/2/4 → 8B dtype3 mode0；slot 6/7/8 → 4B dtype2 mode0）；
  `unaryABSFloat` = 4 个 inline（slot 0/2 → 8B；slot 4/5 → 4B）；`copyKernel` = 3 个 inline 8B。
  `.k_abi` 中 dsmem 单位 = 字节（DemoAdd/unary=131072=128KB；copyKernel=0）。
  参数编码编码规则（`kernel_abi.py`）：u16 每项，bits0..7=slot、bits8..11=dtype（2=4B,3=8B）、bits12..15=mode（0=inline，1=mem）。
  `padFloat` 的 `.k_arg` 是 mode 1（2×8B+12×4B）。

---

## 3. 共享内存 / 描述符布局公式（目前证据下的候选）

```
1) inline 参数区 (IB 参数流 / TMA 描述符槽):
     base = 0x800，每个 8B 参数占两个“槽号”(s=0,2,4…)
     c00/50 low = 0x800 + s
2) 描述符上下文区（每个 8B/TMA 参数对应的 kernel 侧 TMA 描述符表）:
     base = 0x20000 (128KB) + k*0x10000? 观察: 0x20800, 0x28800?, 0x38800, 0x48800, 0x58800
     c00/20 low = 0x20000*k + 0x800 + s     (k=1.. 取决于内核/参数个数)
3) TMA tile 窗口/槽（a00/a20 的 low[23:12]）:
     slot = 0x100 + T   (T = 0..15; DemoAdd: T=0(A), T=2(B), T=0(out); unary: T=0..7输入, 0x9..输出)
     a00/a20 low = (b3<<24) | (0x10<<16) | ((0x100+T)<<12)
4) dsmem 大小: .k_abi.resource.dsmem（字节）: DemoAdd/unary = 0x20000 = 131072；copyKernel = 0。
   但 0x800/0x20800 这些“地址”如何映射到 dsmem 还是独立的 TMA 窗口表尚未证实；
   可确认的是 .bss 的 llvm.xmnpu.kernel.<name>.dsmem 符号与 .k_abi.dsmem 一致。
5) 未发现 VMEM 指令 (0x800/0x820) 可直接寻址 dsmem 的证据；VMEM 的地址是 sreg 中的全局 VA。
```

---

## 4. 可用配方（真机逐元素验证通过）

### 配方 A：DemoAdd 模板 —— 任意 dtype 的 tile 元素级运算（512 lanes/kernel）

模板：`artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf`（`.k_text.DemoAddKernel` 由 `tools/xmnpu_elf` 定位，
文件偏移 0x180 起 112 words；ELF 2600B）。

关键 word（原始值，f32 add 基线）：
```
w55 70201f0200000002   702/02 r1 low=2          # dtype 码 f32
w56 60200f3300001100   602/33 r0 low=0x1100     # load 通道配置
w57 a000100004100000   a00/00 r1 low=0x04100000  # load desc0(A) -> v1
w58 70202f0200002000   702/02 r2 low=0x2000     # tile 配置
w59 60202f1400002100   602/14 r2 low=0x2100
w60 a000200004102000   a00/00 r2 low=0x04102000  # load desc1(B) -> v2
w61 d600040100000000   d60/01 b5l=4 low=0       # load 同步
w62 60201f0100002101   602/01 r1 low=0x2101     # v1 = v1 add v2
w63 70202f0200004000   702/02 r2 low=0x4000
w64 60200f3100002100   602/31 r0 low=0x2100
w65 a200100004100000   a20/00 r1 low=0x04100000  # store v1 -> desc2(C)
w66 d600070100000000   d60/01 b5l=7 low=0
w67 d600030200000000   d60/02 b5l=3 low=0
w68 d4c00f0600000000   d4c/06 low=0              # 循环/尾
```
差分编辑（`xmnpu_kernels_tile.py` 实现）：
```
dtype=f32: 无修改 (a00/a20 b4=0x00,b3=0x04; w55 low=2; ALU 家族 0x602)
dtype=f16: w55 low=1; w57/w60/w65 b4=0x50,b3=0x02; ALU 家族 0x600
dtype=u8 : w55 low=0; w57/w60/w65 b4=0x30,b3=0x01; ALU 家族保持 0x602
op      : w62 b4 = 0x00 mul / 0x01 add / 0x02 min / 0x03 max
copy    : w62 = 0xd400000000000000 (NOP) -> C == A（512 lanes 拷贝）
```
运行：`python3 tools/xmnpu_kernels_tile_test.py --serial 192.168.233.158:5555 --bench`
（内部即 `tools/xmnpu_kernels_tile.py build` 生成的 `artifacts/xmnpu/tile/elfs/demo_add_<dtype>_<op>.elf`，
参数 `--arg tma:A:fmt:0:512x1 --arg tma:B:fmt:1:512x1 --arg tma:C:fmt:2:512x1 --arg u32:0 ×3 --block 512 --dispatch 1 --traversal 0 --shared 0x20000`）。

受限点：每 dispatch 只处理 1 个 tile（f32 2KB / f16 1KB / u8 512B）；`--dispatch >1` 不扩展（见 §5）。
因此大批量数据仍需用“unary 模板”的多 tile 循环（见配方 B），或通过组合多个描述符的自定义内核（未做）。

### 配方 B：stock unary 模板（16KB f32/dispatch，8 tile 循环，实测 16.9MB/s）

`unaryABSFloat`（elf56，144 words）结构：prologue（`702/0a`×8 等）→ 循环 8 个 tile（r1..r8 输入窗口 `0x04100000..0x04107000`，
每 tile `702/02 r(std)` + `a00` load + `702/02`/`602/14` 配置 + 数学 op `702/0a` + `a20` store + `d60` 同步）→ epilogue。
运行需描述符带 R=8：`--arg tma:A:3:0:512x8 --arg tma:C:3:1:512x8 --block 512 --dispatch 1`，
`--in-file A:<16384B> --out-file C:...`（参数槽 0/2 对应 A/C）。
换成其它 unary 只需换数学 op 的家族/b4/low（`702`→`700` for f16；op 映射见 §1.3）。
**不要用 NOP 掉 `702/0a` 的方式做 copy**（会数据错位，见 §5）。

### 配方 C：标量 VMEM（已有，见 `notes/xmnpu-asm.md` / `tools/xmnpu_kernels.py`）
`copyKernel`（65KB 14.2ms→4.6MB/s）、`fillKernel` 等；用于任意 VA/长数据，吞吐低于 tile。

---

## 5. 否定/异常清单（含证据）

| 尝试 | 结果 | 证据 |
|---|---|---|
| a00/a20 `low` 单独把 low16 从 0 改 0x2000（DemoAdd） | `StreamSync=14`（~2.2ms 恢复，C 垃圾） | 探针 T1/T2 |
| a00+a20 同时 low16=0x2000 | `StreamSync=14` | T2 |
| TMA 描述符 W=1024,R=1（4KB 缓冲） | launch OK 但只搬/写 2048B；后 2048B 垃圾 | T3 |
| `--block 128/256/1024` | 搬运量与 512 相同（2KB 不变）；并发/覆盖未扩展 | 探针 |
| `--dispatch 2/8` | 每个 block 重复同一 tile（同一输出），不覆盖更大缓冲 | 探针 |
| `702/02 reg=1 low=0xABABABAB`（movi_v 当 tile 广播） | 只写 C 前 4B=ABABABAB，其余垃圾 → 非广播 | P3 |
| NOP 掉 unary 的 8 条 `702/0a`（想得到 copy） | **数据错位**：首差 offset 4098；`d[1024]=-768=A[1024]+A[1536]`；不合法 | 实测 |
| `602/01` 的 low 任意值 | 有效极少：0x2100→B、0x2101→A+B、0x2102→2B、0x1201→A、0x0001→0；其余（含 0x2103..0x210f、0x2000..、0x2200..、0x3101/0x4101…）→ `StreamSync=14` | low 扫描 |
| `602/01` b4 0x04..0x3f 扫“减法” | 未找到 A−B（有效操作非 0x2101 组合）；待查其它家族/编码 | 低 nibble 扫描 |
| u8 `602/00`（乘法） | 输出全 0（16/512 仅零匹配），异常；u8 其它 op add/min/max 正常 | u8 验证 |
| f16 首次测试用错指令编码（op 写到低 12 位） | 全部 `StreamSync=14`、3.48s、C 全 85.31 —— **探针 bug**，非 f16 不支持；修正后 512/512 | 更正记录 |
| 设备时钟 | 检查（未改）：cpu governor xres、min 417792、max 2899200；gpu 节点含 440000000 / 238740000 | 现状 |
| 改 a20 的 reg 存 v2（b4=01/04/00/0a） | 输出全 0（a20 的 reg 绑定/目的选择不随 b4 变） | probe_low |

异常行为特征（多次确认）：非法 `low`/b4 → `StreamSync=14`，耗时 ~2.2–3.5s 返回（设备自动恢复，不需重启）；
JSON 中 `hGraphAsync=0 StreamSync=14 DeviceSync=0`；不会被 `timeout 12` 杀（正常返回）。

---

## 6. 吞吐实测（真机，`--iters 20`，取后 10 次平均或稳态）

| 内核 | 数据量/launch | 稳态耗时 | 吞吐 | 备注 |
|---|---|---|---|---|
| 自建 DemoAdd f32 add/mul/min/max/copy | 2KB | 0.756 ms | 2.7 MB/s | launch 主导；单次 ~1.0–1.2ms |
| 自建 DemoAdd f16 add | 1KB | 0.864 ms | 1.2 MB/s | 同上 |
| 自建 DemoAdd u8 add | 512B | 0.778 ms | 0.66 MB/s | 同上 |
| stock unaryABSFloat (8 tiles) | 16KB f32 | 0.971 ms | **16.9 MB/s** | `--arg tma:A:3:0:512x8 --tma:C:3:1:512x8` |
| stock unary NOP 掉 702/0a（损坏，仅参考） | 16KB | 0.817 ms | — | 数据错位，**非可用 copy** |
| stock copyKernel（标量 VMEM） | 65000B | 14.2–14.8 ms | 4.4–4.6 MB/s | 旧基线 |
| stock fillKernelAB（标量 VMEM） | 65000B | ~7.2 ms | 9.0 MB/s | 旧基线 |

结论：tile 路径的单位吞吐优势在“单 dispatch 多 tile”的 stock unary 模板（16.9MB/s，3.7× 标量 copy）；
单 tile 自建内核受 launch 开销限制（~0.8ms/launch），适合做小规模算子（如 unary 144w）或作为后续“多 tile 循环”的构造件。

---

## 7. 剩余未决 / 下一步建议

1. **多 block / 多 tile 扩展**：`--dispatch N` / `--block` 不放大搬运量；需要找到 kernel 内 **block 索引读取**与“tile 基址按 block 递增”的指令
   （候选：`600/700/710/d20/d00` 家族中带 `reg` 的配置、`sreg` 读取 blockIdx 可能是 `d02/xx` 或 `700/xx`；需对 stock 中 `grid`/`dispatchDim` 非 1 的内核做静态比较）。
   若支持，则可把 DemoAdd 模板改造成 N-tile 大吞吐内核（目标 ≥16KB/launch 或全缓冲）。
2. **c00/50 与 c00/20 单条 NOP 差分**（DemoAdd）确认语义及 TMA 描述符槽→vreg 绑定；同时确认 c00 是否可省。
3. **同步点删减差分**：d60/01 b5l=4、b5l=7、d60/02 b5l=3、d60/00 b5l=3 是否每条必需（当前均保留）。
4. **dtype 扩展**：8B（b4=0x10,b3=0x08）与 16B（b4=0x20,b3=0x10）的 a00/a20 在语料存在；tile 字节推测 4KB/8KB（需 TMA fmt 与描述符验证），
   以及 f16 的 `700` 模板/更多数学 op。
5. **subtract 与 u8 mul 编码**：在 `600/602` 其它 b4（0x04/0x06/0x07/0x09…）与 math 家族里找；或通过 low 字段的其它操作数编码。
6. **0x700/0x710/0x760/0x758** 语义仍未解（`710` 语料 0 次，`700/10` 常见）；可与 `--block/--dispatch` 索引需求一起研究。
7. `dsmem`（`.k_abi.dsmem`）与 `a00/c00 low` 地址区（0x800/0x20000）的确切映射：可能需要借助带 `.bss dsmem` 符号的内核或 `midaGraphL2b` 路径。
8. 端到端 benchmark 建议：把 xnnl unary 家族的 `unaryABSFloat` 模板（16.9MB/s）与标量 fill/copy 在 64KB–1MB 级别做端到端对比
   （需先解决多 descriptor / 多 dispatch 映射；否则 16KB/launch × N dispatch 若可并行需 block 索引支持）。

---

## 8. 产物与复现

- `tools/xmnpu_kernels_tile.py`：模板 patch / dtype/op 编码 / `build_all` / `demo_add_args`；CLI：
  `python3 tools/xmnpu_kernels_tile.py build [--out DIR]`、`... list`。
- `tools/xmnpu_kernels_tile_test.py`：真机自测（14 个内核 + `--bench`）→ `artifacts/xmnpu/tile/results/selftest.json`。
- `artifacts/xmnpu/tile/elfs/`：14 个自建内核 ELF（f32/f16/u8 × add/mul/min/max/copy，u8 mul 除外）。
- `artifacts/xmnpu/tile/results/`：`selftest.json`、`validate_ops.json`（512/512 逐元素验证记录）。
- `artifacts/xmnpu/tile/probes/`：差分探针脚本存档（`harness.py`、`patch.py`、`tilelib.py`、`scan_b4.py`、
  `probe_sem.py`、`probe_low.py`、`low_scan*.py`、`unary_test.py`、`u8_test.py`、`f16_test*.py`、`validate_ops.py` 等；内部沿用 `/tmp/kc-tiler/tile` 路径）。
- 复现命令：
  ```
  python3 tools/xmnpu_kernels_tile.py build --out artifacts/xmnpu/tile/elfs
  python3 tools/xmnpu_kernels_tile_test.py --serial 192.168.233.158:5555 --bench
  ```
- 设备端执行模板（脚本内部同）：
  ```
  adb -s 192.168.233.158:5555 shell 'su -c "({ flock -x 0; cd /data/local/tmp/fsr4_npu/tile; \
    export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; \
    timeout 12 /data/local/tmp/fsr4_npu/xmnpu/xmnpu_elf_run --elf <elf> <args>; } 0< /data/local/tmp/fsr4_npu/.devlock)"'
  ```

---

## 7.1 勘误与更新（2026-12-17 15:55，kc-multiblock；详见 `notes/xmnpu-multiblock.md`）

- 本笔记 §0 第 4 点、§4 表、§7 第 1 条中“单 dispatch tile 上限固定 / `--dispatch>1` 各 block 重复同一
  tile / 更大数据只能靠 stock unary 多 tile 循环 / 多 block 需要 block 索引指令”的说法**已被推翻**：
  硬件原生支持多 block——**TMA 描述符 P1={W,R,1}、P2={W,R,1,1}、P3={W,1,1,1}（P3[1] 必须 1）+
  `dispatchDim[0]=R`**，R=16..8192（32KB..16MB）逐字节正确，8MB 稳态 1.65 ms（3-buffer ~15.3GB/s），
  无需 kernel 读 blockIdx。旧结论源于 runner 简写 `tma:...:WxR` 把 P3 也设成 {W,R,1,1}；
  应使用显式字段 `--arg tma:A:FMT:0:P1:P2:P3`（runner 已支持）。`.k_info` GridDimEn=0 所以 `--grid`
  不进 IB、无影响；interleave/traversal 亦无影响。
- u8 mul 已解决：`602/0e..0x11` → A×B mod 256（`b4=0x00` 在 u8 上输出 0，不是乘法）；u8 sub：
  `602/1a` → A−B mod 256（`602/01` + low bit22 → |A−B|）；f32/f16 减法：`602/600` 的 `b4=01` 且
  **low bit22**（`low=0x00402101`）→ A−B。u8 加减乘均无饱和（模 256 回绕）。
- 生成器 `tools/xmnpu_kernels_tile.py` 已更新为 18 ELF（6 op × 3 dtype），单 tile 自测 18/18、
  多 block 自测 `tools/xmnpu_multiblock_test.py` 17/17 PASS（结果在 `artifacts/xmnpu/multiblock/results/`）。
  本笔记 §7 余下条目中与多 tile 映射相关的（1/4/5/8）以 `notes/xmnpu-multiblock.md` 为准。
