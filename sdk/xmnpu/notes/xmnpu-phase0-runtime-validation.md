# xmnpu Phase 0 真机动态验证（copyKernel 改码实验）

日期：2026-12-17
设备：小米平板 9 Pro Max（yingtian），adb `192.168.233.158:5555`，测试需 `su -c`（KernelSU，root 才能 `midaDeviceGet`）。
工具：`tools/xmnpu_elf.py`（生成补丁 ELF）、`artifacts/mac-analysis/kernels/elf07_copyKernel.elf`（基线，md5 见下）、
设备运行器 `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_elf_run`（kc-device 构建，`--selftest` 6/6 PASS），
设备锁 `({ flock -x 0; ... } 0< /data/local/tmp/fsr4_npu/.devlock)`。

基线命令（copyKernel，`--arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300 --dispatch 1 --block 128 --traversal 1`）：
`fnv64=daa42181fdb068bb changed_vs_0x55=298`，前 300B 与输入模式 `(i*37+11)&0xff` 逐字节一致，耗时 ~1.0ms。

## 1. copyKernel 反汇编（32 word，`tools/xmnpu_isa.py`）

```
00: 70000f10 00000000
08: d2004f01 00000000
...
30: d2109f01 00000000
38: d2004f00 00000000
40: d2011f00 00000020
48: d200af01 ffffffff
50: d2003f00 00000000
58: 82000f30 01000802
60: 82000f30 01000802
68: d200af00 0000000c
70: d2007f02 00001080
78: d44f7f02 0000000d   ; 分支（基址待定）+13
80: d2006f01 00000001   ; MOVI s6, 1   （验证为循环步长）
88: 80000f30 01000802   ; VMEM（循环头）
90: d6000101 00000000   ; sync
98: 82000f30 01000800   ; VMEM
a0: d200bf00 0000000a
a8: d0204f06 0000a004
b0: d0200f06 00006000
b8: d0202f06 00006002
c0: d200cf00 00000007
c8: d200df00 00000007
d0: d02faf13 0000c004
d8: d4cfaf02 000ffff6   ; 回边分支 -10（PC 基址 → 88）
e0: d00f7f21 000080f7   ; epilogue
e8: d4000001 00000000   ; EXIT
f0: d4000000 00000000
f8: d4000000 00000000
```

注：exact 指令字以 `python3 tools/xmnpu_isa.py --kernel copyKernel --elf artifacts/mac-analysis/kernels/elf07_copyKernel.elf` 为准；上面省略号处（0x08–0x2f）见该输出。

## 2. 实验结果

| 实验 | 补丁 | 结果 | 结论 |
|---|---|---|---|
| exit_nop | `0xe8 EXIT→NOP` | StreamSync=14/DeviceSync=14，~3482.6ms 超时；输出保持 0x55 | **落出 .k_text 末尾不会正常结束，会挂起（超时）**；EXIT 必须保留（至少在 copyKernel 形态下） |
| br_d8_m9 | `0xd8 d4cfaf02 imm -10→-9` | 1.0ms，输出全 300B = 输入首字节 11，fnv `f308193b590d36bb` | 回边目标从 0x88 变为 0x90：跳过 0x88（循环头 VMEM），0x88 只在首次 fallthrough 执行一次 → 每轮复用首字节 |
| br_d8_m11 | `imm -11` | 与基线逐字节一致 | PC 基址下目标 = 0x80（MOVI s6,1 幂等），重新执行不影响结果 |
| br_d8_imm2 | `imm +2` | 1.037ms 正常退出，输出几乎未写（仅 out[0]=11），fnv `844dbe58656153dd` | PC 基址下目标 = 0xe8 EXIT；若为 next-PC 基址则目标 0xf0 NOP→落出末尾→应超时，未发生 → **`d4c b4=02` 分支 = PC 基址确认** |
| br_78_12 | `0x78 imm 13→12`（len=300） | 与基线一致 | len=300 时 0x78 分支未触发（或目标路径等价） |
| br_78_14 | `0x78 imm 13→14`（len=0/1） | 与基线一致（len=1 拷 1 字节，正常退出，未超时） | 与 `d44=PC 基址`（目标 0xe8 EXIT）一致；若 next-PC 基址目标 0xf0 落出末尾应超时 → 支持 d44=PC 基址（与静态回归的 next-PC 假设相反，需进一步确认） |
| br_78_imm0 | `0x78 imm=0`（len=0 或 1） | StreamSync=10/DeviceSync=10，~3.8s 超时，输出未写 | 分支触发时目标 0x78 自环 → 支持 d44=PC 基址（但 next-PC 基址落到 0x80/0x88 循环也可能挂起，非唯一） |
| nop88 | `0x88 NOP` | 输出全 0（changed 300），fnv `5dc22e7e8f4065cf` | 0x88 的 VMEM 负责取数/初始化；跳过则得到 0 值 |
| nop90 | `0x90 NOP` | 超时 3482ms | sync 指令必需 |
| nop88_90 | 两者 NOP | 与 nop88 相同（全 0） | — |
| movi80_0/2/3 | `0x80 d2006f01 imm` = 0/2/3 | stride 0：仅拷首字节（其余 0x55 未写）；stride 2：拷偶数下标；stride 3：拷 0,3,6,9… | **`0xd20 b4=01` = MOVI sreg, imm32，0x80 处 s6=循环步长/起始偏移**；`reg = (b6l<<4)|b5h`（b6l=6,b5h=f → r=0x6f→低 7 位? 实测对应 s6，与脚本 reg 计算一致） |

## 3. 结论与待验证

- `d4c b4=02`：**PC 基址**（`target = pc + s20(imm)*8`）已由动态实验确认。
- `d44 b4=02`：动态实验倾向 **PC 基址**，与 `notes/xmnpu-isa-draft.md` §5.2 的静态回归（next-PC）矛盾；需要：换一个 d44 分支（非 0x78）或换 kernel（unaryABSFloat 0x40/0x348）做同类实验。
- `d20 b4=01` = MOVI sreg, imm32 已由动态实验确认（s6=step）。
- NOP/EXIT：EXIT 不可随意移除；落出 text 末尾会挂起（至少 copyKernel 路径）。
- 下一步：
  1. 由零拼装最小 copy kernel（`tools/xmnpu_asm.py`）：复刻 copyKernel 指令序列 → 真机逐字节一致；
  2. 解算 0x800/0x820 VMEM 字段（b5l/b6l/low 偏移）与 0xd00/0x602/0x512 算术/地址指令，支撑 fill/add/quant 内核；
  3. 进一步确认 d44 基址与 `d54` 结尾路径（234 个 kernel 以 d54 结尾且无显式 EXIT 的现象）。
