# xmnpu 汇编器与自写内核（kc-asm）

日期：2026-12-17  时间线：tree-ac58dd6671a9e29b
任务：kc-asm-builder / kc-phase0-gate（已达成）/ kc-kernels-simple（已完成：含 addU8/subU8）/ kc-isa-simple（ALU 内核集，见 notes/xmnpu-kernels-alu.md）
状态：Phase 0 门禁达成（自写汇编器 + 全新 ELF + DSL 自指令流，copyKernel 与 elf07 逐字节等价）；
自写内核 15 个真机验证通过，含 f16/f32 类型化拷贝、显式地址 memov、标签分支验证、
向量一元运算（f32 ABS / u8 NOT）、向量二元 ALU（602/14 int ADD、1a int SUB、01/00 f32 ADD/MUL）、
len 动态边界扫描（40/40 PASS）；另有独立 ALU 内核集 **23 个 `asm_alu.elf`（23/23 PASS）**：
i32/f16/f32 二元 ALU（ADD/SUB/MUL/MIN/MAX）、u8 clamp/relu/mul、relu/relu6/clamp f32、relu6F16、
f16/i16 SUB、f32→f16x2 pack、低16打包、f16 ABS（详见 `notes/xmnpu-kernels-alu.md`）；
运行期标量参数 ABI 打通：**3 个参数化内核 `asm_param.elf`（7/7 PASS）**，含 f32 FMA
（runtime scale+bias）、u64 scale、clamp FMA（详见 `notes/xmnpu-param-abi.md`）。

## 交付物

| 文件 | 说明 |
|---|---|
| `tools/xmnpu_asm.py` | xmnpu 汇编 DSL + 指令构造器 + ELF 构建封装（配合 `xmnpu_elf.py`）。`python3 tools/xmnpu_asm.py` 自检（copyKernel 32 words 与 `artifacts/mac-analysis/kernels/elf07_copyKernel.elf` 逐字节一致；d44/d54 标签 PC 基址；f16/f32 编码；`vec_unary/vec_binary`） |
| `tools/xmnpu_kernels.py` | 自写内核集合 + `KERNEL_META` 真机元数据 + 构建 + 自检。`python3 tools/xmnpu_kernels.py` / `--selftest` / `--meta` |
| `tools/verify_kernels.py` | **真机对拍脚本**：build → adb push → flock/su -c/timeout 12 运行 → 拉回 out → fnv64/md5/逐字节校验 + KERNEL_META 对照。`python3 tools/verify_kernels.py`（全量 40 用例） |
| `artifacts/xmnpu/kernels/asm_copyKernel.elf` | 1560 B，md5 `90a5bb88047dd26c43515efb58b6c4c0`，仅 copyKernel（module `xmnpu_asm_copy.mida`） |
| `artifacts/xmnpu/kernels/asm_kernels.elf` | 11968 B，md5 `699459ef9b433bfb035e6c22820161fe`，15 个内核（zero/fillAB/fillA5/stride2/stride3/branch/copyF32/copyF16/memov/absF32/notU8/addU8/subU8/addF32/mulF32） |
| `artifacts/xmnpu/kernels/asm_{filltest,argtest,argtest2,vtest,vtest2,vtest3,stride,copy4test,slottest}.elf` | 早期实验探针（保留作证据）；未改动 `artifacts/mac-analysis/kernels/*` 原文件 |
| `tools/xmnpu_kernels_alu.py` | 独立向量 ALU 内核集（23 个，不与 kc-tiler 的 `tools/xmnpu_kernels_tile.py` 重叠）：i32/f16/f32 二元 ALU（含无硬件 SUB 的翻符号配方）、u8 clamp/relu/mul、relu6/clamp f32/f16、pack、f16 ABS；`--selftest` / `--build` / `--verify`（flock+su+timeout 12+逐字节对拍） |
| `artifacts/xmnpu/kernels/asm_alu.elf` | 19120 B，md5 `0573e5a529e4c8e98a418921324bf86d`，23 个 ALU 内核，真机 **23/23 PASS**（见 `notes/xmnpu-kernels-alu.md`） |
| `tools/xmnpu_kernels_param.py` | 运行期标量参数内核（3 个）：`fmaF32Kernel`（out=in*scale+bias，u32 scale@slot6/bias@slot7）、`scaleF32U64Kernel`（u64 scale@slot6）、`clampFmaF32Kernel`（同上 + clamp[0,6]）；`--selftest` / `--build` / `--verify`（7 用例逐字节对拍） |
| `artifacts/xmnpu/kernels/asm_param.elf` | 3456 B，md5 `ae89d10615f1b544d40493d0e11aab40`，3 个参数内核，真机 **7/7 PASS**（见 `notes/xmnpu-param-abi.md`） |
| `notes/xmnpu-param-abi.md` | 运行期标量 ABI：硬件预载 s0..s7 按 .k_arg slot、slot≥8 不预载、pre_prologue 转存配方、len 必须 u64@slot4（64-bit 循环计数）、slot6/7 标量、失败布局与未决问题 |

## 快速开始

```bash
cd "…/小米Pad项目"
python3 tools/xmnpu_asm.py                 # 汇编器自检 (copyKernel word-exact 等)
python3 tools/xmnpu_kernels.py             # 生成 asm_copyKernel.elf / asm_kernels.elf
python3 tools/xmnpu_kernels.py --meta      # 打印真机验证元数据表
python3 tools/verify_kernels.py            # 一键 build+push+真机对拍 40 用例 (最推荐)
python3 tools/verify_kernels.py --only copyKernel,memovKernel   # 只跑部分
python3 tools/xmnpu_kernels_alu.py --selftest   # ALU 内核编码/布局自检
python3 tools/xmnpu_kernels_alu.py --verify     # 构建 asm_alu.elf 并真机对拍 23 个 ALU 内核
python3 tools/xmnpu_kernels_param.py --selftest # 参数内核自检
python3 tools/xmnpu_kernels_param.py --verify   # 构建 asm_param.elf 并真机对拍 7 用例
```

`verify_kernels.py` 内部即统一模板（设备 `192.168.233.158:5555`，目录 `/data/local/tmp/fsr4_npu/xmnpu`，锁 `/data/local/tmp/fsr4_npu/.devlock`）：

```bash
adb -s 192.168.233.158:5555 shell 'su -c "({ flock -x 0;
  cd /data/local/tmp/fsr4_npu/xmnpu;
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64;
  timeout 12 ./xmnpu_elf_run --elf asm_kernels.elf --kernel fillKernelAB \
    --arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300 \
    --dispatch 1 --block 128 --traversal 1 --out-file out:kc_fillAB.bin;
} 0< /data/local/tmp/fsr4_npu/.devlock)"'
```

- 注意 `--out-file` 必须带 `out:` 前缀（`out:文件名`，文件写在设备 cwd）；写成裸文件名会报 `error: bad file spec`。
- runner buffer 初始化：`in` = `byte[i]=(i*37+11)&0xff`；`out` = 0x55 哨兵；`buf out ... fnv64=... changed_vs_0x55=...`。
- 取回输出：`adb -s … exec-out su -c "cat /data/local/tmp/fsr4_npu/xmnpu/xxx.bin" > xxx.bin`（或 `adb pull`）。

## DSL 速查（`tools/xmnpu_asm.py`）

指令字布局（`word()`）：`b7|b6|b5|b4|low32`，`b7=(op>>4)&0xff`，`b6h=op&0xf`，
`b6l=reg>>4`，`b5h=reg&0xf`，`b5l=低半字节`，`b4` 字节，`low` 低 32 位；
`reg=(b6l<<4)|b5h`（bits 51:48 + 47:44）；`op` 为 12-bit 家族号。

```python
from xmnpu_asm import Asm, make_arg, kernel_def, write_elf

a = Asm()
a.label("loop")
a.vmem_load(0, sreg=2, b4=0x30)     # 0x800 b4=0x30: v0 <- [s2] (1B)
a.sync()                            # 0xd60 b4=01 low=0 reg=0 b5l=1
a.vmem_store(0, sreg=0, b4=0x30)    # 0x820 b4=0x30: [s0] <- v0
a.br_d4c("loop", base="pc")         # 0xd4c 循环分支, 默认 PC 基址, 标签自动回填
a.exit()                            # 0xd400000100000000
a.nop()                             # 0xd400000000000000

kd = kernel_def("myKernel", a, sreg=16, vreg=2,
                arg=make_arg([0, 2, 4], dtype=3))   # out,in,len (u64)
write_elf("out.elf", [kd], module_name="x.my.mida") # 自动 128B NOP 填充
```

- `Asm.emit(w)` / `op_(op, b4, low, reg=, b5l=, b6l=, b5h=)`：发射任意指令字（raw 转义）。
- `Asm.label(name)` 记录 word 下标；`br_d44/br_d4c/br_d54` 默认 **base="pc"**（真机确认三者的目标都是
  `pc_word_idx + imm`，s20 有符号）；传 `target="label"` 自动回填，或 `imm=` 直接给位移。
- `Asm.bytes(align=128, pad_word=NOP_WORD)`：resolve 分支后用 NOP 填充到 `align` 倍数。
- `movi_s(reg, imm32)`（0xd20/01，**仅普通 sreg ≤0x2e**；写 0xf0+ 特殊 sreg 无效）；
  `movi_s_short(reg, imm8)`（0xd20/00，可写特殊 sreg 0xf7/0xfa/0xfb 等）；
  `movi_v(reg, imm32, b4=0x02)`（0x702/02，每 lane 广播；b4=01 非 MOVI，已 assert 禁用）；
  `vec_unary(b4, reg=, src=)`（0x702 一元向量运算，low=`0x100|src`；已验证 b4=0x0a ABS / 0x05 NOT，按 32-bit lane 作用）；
  `sync(b4=0x01, low=0, reg=0, b5l=1)`；`vmem_addr(sreg, b4)`；`vmem_load(reg, sreg=, b4=, b5l=0xF)`；
  `vmem_store(reg, sreg=, b4=, b5l=0xF)`；`branch_d44_imm/branch_d4c_imm/branch_d54_imm`；`control_exit`。
- `vmem_addr(sreg, b4)` 按 b4 自动填 low b3/b1：`b4=0x30→b3=1`、`0x50→2`、`0x00→4`，b1 恒 `0x08`，
  b2=0。u8 low=`0x01000800|sreg`，f16=`0x02000800|sreg`，f32=`0x04000800|sreg`。
- `copykernel_asm(pre_store=(), replace_load=None, post_sync=(), stride=None, elem_bytes=1,
  load_sreg=2, store_sreg=0, branch_test=False)`：从零拼出 copyKernel（默认 32 word 逐字节等于 elf07）。
  - `stride` = **s6 的值**（参数指针流字节步长），默认 = `elem_bytes`；u8 连续=1、f16 连续=2、f32 连续=4；
    u8 跳采用 2/3。
  - `elem_bytes` ∈ {1,2,4} → VMEM b4=0x30/0x50/0x00。
  - `load_sreg/store_sreg`（旧名 `load_slot/store_slot` 仍兼容）= VMEM low byte0 的**地址 sreg 号**。
  - `branch_test=True`：d44 用标签、sync 后插入 `d54 -> store` 跳过一条 NOP，验证 PC 基址回填。
  - **0x78 的 d44 现在始终用标签 `epilogue` 回填**（默认 imm=13 与 elf07 一致；插入额外 word 时目标自动顺移）。
  - `pre_prologue=(word,...)`（新增，默认空）：在 prologue 之前、循环外只执行一次的 word 序列。
    用于运行期标量参数：硬件按 `.k_arg` word slot 把 inline 参数预载进 s0..s7，prologue 会覆盖
    s6/s7/s8，所以在 pre_prologue 里 `movi_v(15,0); sync(); 602/14 mode=0 reg=dst srcA=slot srcB=15; sync()`
    把 sreg 转存到 vreg（`v[dst]=s[slot]+0`）。len 必须 u64@slot4（word4/5 是 64-bit 循环计数）；
    剩余运行期标量仅 slot6/slot7（u32）。详见 `notes/xmnpu-param-abi.md` 与 `tools/xmnpu_kernels_param.py`。
    `vec_binary(b4, reg, src_a, src_b, mode=1)`：low=`(srcB<<12)|(mode<<8)|srcA`；mode=0 时 srcA=sreg 号。
- ELF 构建：`make_arg(slots, dtype=3, mode=0)`（slot=内联参数 32-bit 字偏移：out=0,in=2,len=4；
  dtype 0..3=1/2/4/8B）；`make_abi(sreg, vreg, dsmem)`；`make_info(word2=0x404)`；
  `kernel_def(..., sreg, vreg, arg, control_raw=0x2620, mode_raw=0x18, align=128)`；
  `build_elf/kernels, module_name`、`write_elf(path, ...)`。

## 真机已验证的指令语义（综合 kc-isa2 修正）

| 编码 | 语义 | 证据 |
|---|---|---|
| `0x702 b4=02 reg=v low=imm32` | **MOVI vreg, imm32**（每 lane 广播；1B store 取低字节） | fill 内核 imm=0/0xab/0x11223344 → out 全 0/0xAB/0x44 |
| `0x702 b4=01 low=0` | **不是 MOVI**：读元素索引（low=0 → i&0xff；low=0xab → StreamSync=14）；已 assert 禁用 | 早期实验 |
| `0x702 b4=0x0a reg=d low=0x100\|src` | **向量 ABS**（f32 lane 清符号位；u8/f16 模式下高字节为 0 故输出不变） | absF32Kernel 真机 1200B 逐字节符合（fnv `2a3229433f730fa3`）；kc-isa2 静态映射一致 |
| `0x702 b4=0x05 reg=d low=0x100\|src` | **向量按位 NOT**（32-bit lane；u8 模式写回低字节 ~in[i]） | notU8Kernel 真机 300B 逐字节符合（fnv `fd505db6f3a5c1df`）；f32 探针 fnv `cc85c8b0deca8ea3` |
| `0x602 b4=0x14..0x19 low=(srcB<<12)\|(1<<8)\|srcA reg=dst` | **向量二元 int ADD**（low[7:0]=srcA、low[11:8]=mode(1 正常)、low[15:12]=srcB、dst=vreg） | addU8Kernel 真机：out[i]=(in[i]+1)&0xff，fnv `426530cf3b83f833` changed 299；kc-isa2 p28 表 |
| `0x602 b4=0x1a low=...` | **向量二元 int SUB**（srcA - srcB） | subU8Kernel 真机：out[i]=(in[i]-1)&0xff，fnv `1580ee9577a2015f` changed 299；kc-isa2 p28：10-20=-10 |
| `0x602 b4=0x01 / 0x00 low=...` | **向量二元 f32 ADD / f32 MUL** | addF32Kernel 2.0+3.0=5.0f（fnv `2dee6bba8f58c573` changed 1200）；mulF32Kernel 2.0*3.0=6.0f（fnv `53f81860d67b7a73` changed 1200）；kc-isa2 p28 |
| `0x602 b4=0x02 / 0x03` | 向量二元 f32 MIN / MAX（kc-isa2 p28 真机） | 2.0/3.0 → 2.0/3.0；0x0e..0x11 int MUL；**0x1c=U32 MIN、0x1d=S32 MIN、0x1e=U32 MAX、0x1f=S32 MAX**（probe3/4 修正：0x1b 恒返回 srcA，不是 MIN） |
| `0x602 b4=0x0a low=(srcB<<12)\|(1<<8)\|srcA` | **f32→f16x2 pack**：`(f16(srcB)<<16)\|f16(srcA)` | packF32F16Kernel：2.0f/3.0f→0x42004000 ✓ |
| `0x602 b4=0x0c low=...` | **低16打包**：`(srcB[15:0]<<16)\|srcA[15:0]` | packLow16Kernel 0x44442222 ✓ |
| `0x602 b4=0x30 / 0x31` | `v[dst]=v[srcA]` / `v[dst]=v[srcB]`（pass-through） | kc-isa2 §10.3 |
| `0x602 b4=0x1a` | **int32 SUB**（srcA - srcB） | 10-20=-10 ✓；f16 打包对应 `0x600/1a`（0x4000-0x4200=0xFE00 ✓） |
| `0x602 b4=0x1c / 0x1e`（u32 mode） | **U32 MIN / U32 MAX**；u8 加载零扩展后可直接用于 clamp/relu，取低 8 位写回 | clampU8Kernel/reluU8Kernel 300B 逐字节 ✓ |
| `0x600 b4=0x00/0x01/0x02/0x03`（elem=2,b4mem=0x50,s6=2） | **f16 二元 MUL / ADD / MIN / MAX**（字段布局同 602） | f16Add/Mul/Min/MaxKernel ✓；0x600/1a=int16 SUB、0x600/30/31=pass（kc-isa2 §10.2） |
| `0x700 b4=0x0a reg=d low=0x100\|src` | **f16 向量 ABS**（清每个 16-bit lane 符号位） | absF16Kernel 600B 逐字节 ✓（fnv `61339f81747d34a3`） |
| `0x512/0x524 b4=00 low=(srcB<<12)...` | **vreg→vreg 搬运/选择**（不是二元 ALU）：512 源=low[15:12]，524 源=low[7:0]，dst=reg；low[31:16] 作用未测 | kc-isa2 p28 §9.3；0x4c2 语义仍未解 |
| `0x800 b4=0x30 reg=v low=0x01000800\|sreg` | **VMEM load**：vreg ← [sreg 指向的 VA]；单条只搬 1 个元素，不自动递增 | copyKernel 0x88；memovKernel（s7=0x2000 → in[0]）；kc-isa2 probe5 |
| `0x820 b4=0x30 reg=v low=0x01000800\|sreg` | **VMEM store**：[sreg] ← vreg；b4 与 low b3 严格配对；b1 必须 0x08；b5l=0xF | copyKernel 0x98；fill/zero/stride；b1=0x09 失败 (probe8/9) |
| VMEM 类型 | b4=0x30→1B(b3=1)，0x50→2B(b3=2)，0x00→4B(b3=4) | f32/f16 内核真机通过；b4=00 在 s6=1 或 b1 错时 StreamSync=14 |
| `0xd20 b4=01 reg=s low=imm32` | MOVI sreg, imm32（普通 sreg，语料 ≤0x2e） | stride 改 s6=2/3；movi_s s0=0x1000/s7=0x2000 生效 |
| `0xd20 b4=00 reg=s low=imm8` | MOVI sreg, imm8（可写特殊 sreg 0xf7/0xfa/0xfb/...） | copyKernel 0x30/0x60/0x70/0xa0/0xc0/0xc8；probe6 中 d20/01 写 s247 无效 |
| `0xd60 b4=01 low=0 reg=0 b5l=1` | **sync/屏障**：vector 写（movi_v 或 load）之后、store 之前必须有一条 | 无 sync → store 读旧 v0；fill 需要第二条 sync |
| `0xd44 b4=02 reg=0xf7` | 条件分支（s247，prologue 计算；len==0 时跳）；**基址=PC** | probe7 d44x；copyKernel 0x78 imm=13→idx28 epilogue |
| `0xd4c b4=02 reg=0xfa` | 循环条件分支（s250）；**基址=PC** | lead 补丁 + copyKernel 0xd8 imm=-10→0x88；len=0 → 不进入循环 |
| `0xd54 b4=02 reg=0` | **无条件跳转**；**基址=PC** | kc-isa2 probe5/probe7；branchKernel 标签回填真机通过 |
| `0xd40 b4=00` / `0xd40 b4=01` | NOP `0xd400000000000000` / EXIT `0xd400000100000000`；落在 NOP/越界会挂起 | lead EXIT/NOP 超时实验；每个 kernel 恰 1 条 EXIT |
| s6（0x80 的 `d20/01 s6,imm`） | **参数指针流字节步长** = 元素字节数 × 每轮元素数；u8 跳采 s6=2/3，f16 连续=2，f32 连续=4；错配 StreamSync=14 | probe8/9；本会话 f32/f16 内核通过；len=300 输出长度 1200/600 |
| 参数指针流 `d02/06 r, low=0x6000/0x6002` | 每轮重读 out/in 指针（按 s6 推进）；prologue `d02/13 0xc004` 读循环计数 | copyKernel 0xb0/0xb8；loop 内额外多读一次流会挂 (probe4) |

补充（kc-isa2 §9，真机修正；表格见 `notes/xmnpu-isa-vmem-alu.md` §9）：
- **0x602 二元 ALU 配方**：`v0 ← op(v0, v1)` 需 `[load]; movi_v(1,const); sync; 602 b4 low=(1<<12)|(1<<8)|0 reg=0; sync; store`
  （v1 装载后要先 sync，op 后要再 sync；`vec_binary()` 已封装）。已验证子操作：f32 0x00 MUL / 0x01 ADD / 0x02 MIN / 0x03 MAX；
  int 0x0e..0x11 MUL / 0x14..0x19 ADD / 0x1a SUB / **0x1c U32 MIN / 0x1d S32 MIN / 0x1e U32 MAX / 0x1f S32 MAX**
  （0x1b 在 6 组输入对上恒返回 srcA，不是 MIN；见 `notes/xmnpu-kernels-alu.md` §2）。f32 SUB 未找到（0x04..0x09 输出 0）。
- **vreg 声明数陷阱（probe2）**：`kernel_def(..., vreg=2)` 时 v2 不可用，`602 ... srcB=2`（low[15:12]=2）会 **StreamSync=14 且不生效**；
  把 `vreg` 提到 16 后同一指令正常（`q_clamp_sb2` 通过）。用到 vN 的内核须声明 `vreg > N`；`xmnpu_kernels_alu.py` 统一 `vreg=16`。
- **sreg 存储陷阱（重要，真机 p24–p27）**：在 `movi_s(1, x≠0)` 之后经地址 sreg 0 的 `820/00` store 静默失效
  （`movi_s(1,0)` 可恢复）；`movi_s(7, x≠0)` 之后经 s6 的 store 失效（s6==s7 时恢复）；s10/s12/s14 作地址失效；
  s16+ 越界 → StreamSync=14。**自写内核地址只用 s0/s2/s3/s4/s5/s8/s9，store 前别 movi_s 到 1/6/7/10/12/14。**
  **本会话新增（probe_m0e 31 例，copyKernel 骨架 pre_store 写 sreg 矩阵）**：循环基础设施隐性占用
  **s0**(out 地址，写后 store 静默丢)、**s2**(in 地址，load 后才写)、**s4:s5**(循环计数/流状态：
  `movi_s(4,1)`→只写首元素即退出且 StreamSync=0；`movi_s(4,0)`→挂死 5.48s；`movi_s(5,非0)`→挂死；
  `movi_s(5,0)`→正常)、**s6**(stride；写 1→StreamSync=14 或只写 1 元素)、**s7**/**s10**(写入即挂死)、
  **s1**(写入→StreamSync=10 3.8s)。**在 copyKernel 骨架内安全可写的 sreg：s3、s8、s9、s11–s15**（首选 s3）。
  结论：**模式 0（sreg 源）常量在 copyKernel 内核里一律改用模式 1（movi_v v1/v2 + 602/600），完全不写 sreg**；
  kc-isa2 `recipe_relu6_f32` 默认 sreg_zero=3/sreg_six=5 放进 copyKernel 骨架会因写 s5 挂死（其自带 prologue 探针内核另论），
  在 copyKernel 骨架里请用 s3+s8 或 mode=1。
  （注意上面旧句“地址只用 s0/s2/s3/s4/s5/s8/s9”中 **s4/s5 不可用于此骨架**，保留作历史记录。）
  **load 后 `movi_v(0,const)` 不覆盖 v0（load 结果胜出）**：常量内核须 `replace_load=A.movi_v(0,const)`
  直接顶替 0x88 load 字，否则首个/整段输出为原输入（本会话首轮 6 个内核因此失败）。`movi_v(1,const)` 等其它寄存器不受影响。
  **sync 纪律**：movi_v 装入 src 后到 602 前、602 后到 store 前、连续两个 602 之间都要 `sync()`。
  **pack 陷阱**：602/0a dst 写入目标由 `reg` 决定，store 读 v0 → 用 `reg=0, src_a=0, src_b=1`。
  本会话 copyKernel 骨架只在 loop 头 `movi_s(6, stride)` 写 s6，但 store 用 s0、load 用 s2，故不受影响；
  往 s1/s7 写地址做显式寻址实验时须留意（memovKernel 用 s7 + store 地址 s0，store 通过 s0 读，s7 仅作 load 地址，真机已验证）。
- **loop/sync 纪律**：body 内不要再放 `A.exit_()`（d44 目标由 `epilogue` 标签自动回填；多余 exit 会让早退 imm 多 1 落到 NOP 区挂起 ~3.5s）。
  若自建 mk 助手，必须先跑 prologue 再进 body（缺 prologue 直接跑会全错）。
- 早期“sreg=s6 是 arg slot”说法作废：VMEM low byte0 是地址 sreg 号；s0/s2 由 `d02/06` 从 `0x6000/0x6002` 每轮载入。
- 0x512/0x524 是 vreg 搬运；0x4c2、0xd00 标量族仍未解（详见 kc-isa2 §9.3–9.4）。

补充：copyKernel prologue（`602/30/31/20` 等）对 u8/f16/f32 通用，旧说法“f32 需改 prologue”作废；
`0x78` 早退分支必须指向真正的 epilogue（若在 body 插入 word 而 d44 imm 仍为 13，len==0 会落进错误
下标导致死循环——本会话 fillKernelAB/len0 实测 `StreamSync=10 3805ms`，改为标签回填后通过）。

## 自写内核清单与真机结果

统一参数：`--arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300 --dispatch 1 --block 128 --traversal 1`
（全部 `LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`，约 0.9–1.2 ms；逐字节校验：前 N 字节符合预期、其余保持 0x55）

| 内核 | 语义 | fnv64（len=300） | changed | out md5（4096B） |
|---|---|---|---|---|
| `copyKernel` | out[i]=in[i]（u8, s6=1） | `daa42181fdb068bb` | 298 | `a5c002e7cf590a6916989b179bc1c3be` |
| `zeroKernel` | out[i]=0（load→NOP） | `5dc22e7e8f4065cf` | 300 | `0a83dcb003cbe89e4760cbcb6ec8038d` |
| `fillKernelAB` | out[i]=0xAB（NOP+movi_v+sync） | `69cba90516ad7dfb` | 300 | `47bd7709470472e27201dd02b6e2c856` |
| `fillKernelA5` | out[i]=0xA5 | `210a35793c9fc6e3` | 300 | `33c96b8c644a77348ae6cb5145ce49b3` |
| `stride2Kernel` | out[k*2]=in[k*2], k<len（s6=2） | `f90f850d46fbe8db` | 297 | `5df4f80c9af3a27266933e115c675f57` |
| `stride3Kernel` | out[k*3]=in[k*3], k<len（s6=3） | `d744ad7177b7cf5f` | 299 | `6d73cd7c2398671642e32434331a23a4` |
| `branchKernel` | 同 copyKernel；d44→epilogue、d54→store 均标签回填 | `daa42181fdb068bb` | 298 | `a5c002e7cf590a6916989b179bc1c3be` |
| `copyF32Kernel` | f32 连续拷贝 out[0:len*4]（b4=0x00,b3=4,s6=4） | `e73698511e0e15a3` | 1195 | `5abdf359225385cb056f26ff40f54a8d` |
| `copyF16Kernel` | f16 连续拷贝 out[0:len*2]（b4=0x50,b3=2,s6=2） | `1fdbc923495c4ea3` | 597 | `93592967249c381b75db7634ac1ecfa2` |
| `memovKernel` | out[0]=in[0]（显式 s0=0x1000 / s7=0x2000；naive 分配器专用） | `844dbe58656153dd` | 1 | `ec63480ee199c37fced4be7d57dc866d` |
| `absF32Kernel` | f32 绝对值 out[i]=fabsf(in[i])（702/0a 清符号位，len*4 字节） | `2a3229433f730fa3` | 1195 | `3178c4ee7f1b0523b9d60e9ef9aa42b1` |
| `notU8Kernel` | u8 按位取反 out[i]=~in[i]（702/05，len 字节） | `fd505db6f3a5c1df` | 299 | `bea8b5870efa0a992168f8dba1ac8deb` |

小 len / 动态边界（`verify_kernels.py` 自动对拍全部 PASS）：
- len=0（早退，d44 生效，out 全 0x55）：fnv `ea59bb4ae786d383` changed 0 md5 `993f7e8f07ab6d50a78bd7484c3c3423`
  —— copyKernel/zeroKernel/fillKernelAB/branchKernel/copyF32Kernel/memovKernel 均验证。
- copyKernel len=1：`844dbe58656153dd` / 1；len=8：`74dc77e159476143` / 7。
- fillKernelAB len=8：`ca0396b076f3a7f3` / 8；stride2Kernel len=8：`2353d066de8a1a73` / 7（index 0,2,...,14）。
- copyF32Kernel len=8（32B）：`b8397e6a72b5e103` / 31；copyF16Kernel len=8（16B）：`3aea7a028e766aa3` / 15。
- absF32Kernel len=8（32B）：`e6d83b46418f8703` / 31；notU8Kernel len=8：`eabee123b3a77023` / 8；两者 len=0 均早退全 0x55。
- 固定长度（完全忽略 len 的展开循环）未构造：循环计数/流机制（`d00/29`、`d00/20`、`d02/13 s250`）
  未逐条解出，且 loop 内额外读参数流会挂起（kc-isa2 probe4）；目前“固定长度”通过传入字面 len 实现。

## 实验记录 / 已知死路与教训

1. **d44 早退目标必须随插入 word 更新**：fill 内核在 sync 后插入 `movi_v+sync` 2 词，epilogue 移到 idx30；
   若 d44 仍写 imm=13（旧目标 idx28），len=0 时落入 `d02/13`/`d4c` 循环 → `StreamSync=10 3805ms`。
   修复：`copykernel_asm` 的 d44 统一用 `br_d44("epilogue", base="pc")`；默认仍 imm=13（逐字节等于 elf07）。
2. **`--out-file` 要写 `out:name`**：裸 `name` 报 `error: bad file spec`。
3. **arg 顺序错误/流配额**：把指针当 len 会超时（5.5s，StreamSync=14）；loop 内额外读 `[0x6002]/[0x6006]`
   挂起（probe4）；4 参数 ABI 本身可用（copy4Test），但 slot6 地址流暂不可寻址（kc-isa2 结论）。
4. **b4=01 非 MOVI**：`702/b4=01 low=0` 给出元素索引 i&0xff；low=0xab → StreamSync=14 且全 0x86。已禁用。
5. **4 参 slot6 失败原因**：不是 arg slot 而是 sreg 号；s6 被 stride 的 `movi_s(6,*)` 覆盖。
6. **`.k_arg` slot** 是内联参数区 32-bit 字偏移（u64 占 2 槽）；VMEM low byte0 是 sreg 号——两者不要混淆。
7. **向量 ALU 探针（未解但已缩小范围）**：`0x402/0x442/0x4c2/0x502/0x512/0x524` 在 copyKernel 骨架里
   以 `reg=0,b4=0,low=(b3<<24)|(b1<<8)|b0`（b0=0=src1 槽、b3=1=src2 槽、b5l=0xF）探测：
   仅 `b1=0x11` 可执行且输出=in（对 v0 无可见作用）；`b1=0x21/0x31/.../0xf1` 全部 `StreamSync=14`
   （~1.8–2.2ms，输出仍显示 in 拷贝，说明 launch 报错但 d44 之前的 prologue/copy 行为不可靠）。
   **后记（16:00 已解）**：真正的二元向量 ALU 是 **0x602/0x600**（非 402 等）；512/524 是 vreg→vreg 搬运
   （512 源 low[15:12]、524 源 low[7:0]），kc-isa2 §9 已确认。402/442/4c2/502 的字段仍未解（本会话未再投入）。
   0x702 一元数学候选 b4=0x12/0x14/0x15/0x16/0x18/0x1a/0x1b 在 f32 上输出=输入（identity），
   zero 输入也输出 0（不是 1.0/0.5）→ 静态一元映射 EXP/SIGMOID/... 未被真机证实；b4=0x0b 行为怪异
   （极小值归零、个别 1 ULP 变化；f32 探针 fnv `9d6bf16b2e07d41a`）。

## 未决问题（交给后续）

1. **二元 vector ALU**：已解并落地——**0x602/0x600 家族**（字段 `low=(srcB<<12)|(mode<<8)|srcA`，mode=1 vreg 操作数；
   f32 ADD/MUL/MIN/MAX=01/00/02/03，int ADD/SUB/MUL=14/1a/0e（…19=ADD），U32/S32 MIN/MAX=1c/1d/1e/1f，1b 恒返回 srcA；
   f16 600/00–03；pack 0a/0c；pass 30/31）。`0x402/0x442/0x4c2/0x502/0x512/0x524` 的 b1 不是子操作码（512/524 是 vreg 搬运），
   `notes/xmnpu-isa-alu.md` 未出现，kc-isa2 §10 已覆盖。**无硬件 f32 SUB**（用 602/14 翻符号+602/01/602/14 配方；f16 用 600/00 乘 -1.0h+600/01）。
   仍需 4 参 ABI 才能做两输入 `add_u8` 通用内核（当前 `addU8Kernel` 为 in[i]+1；slot6 寻址未解）。
2. **第 4 参数 / 运行期标量**：已解——inline 参数按 .k_arg slot 由硬件预载进 s0..s7（slot≥8 不预载），
   经 `pre_prologue` 的 `602/14 mode=0` 转存 vreg 可用；但 len 必须 u64@slot4 占 word4/5（64-bit 循环计数），
   只剩 slot6/7 可放运行期标量（见 `notes/xmnpu-param-abi.md`）。两输入 `add_u8` 仍缺第二个指针参数
   （指针需 u64@slot6 → word6/7 被占，slot8 不预载；param 窗口 `0x6000+slot` 读取未解）。
3. **特殊 sreg（s247/s250 等）条件链**：d44/d4c 条件由 prologue `d00/29`、`d00/20`、`d02/13` 计算，未逐条解出；
   只能复用 copyKernel prologue。
4. **固定长度循环 / 无参数流地址推进**：需解 `d02/06` 流语义或 d00 标量运算（add）以显式递增 sreg。
5. **sync 作用域**（b4=0/1/2、b5l=1/3/4/7/15）、VMEM b1/b2/b5l 细字段、`d34/d36/d22/700/10` 语义未解。
6. `memovKernel` 依赖 naive 分配器固定 VA（out=0x1000/in=0x2000），非通用接口；通用内核请用指针流模式。

## 安全提示

- 一切真机运行走 `flock -x 0 … 0< /data/local/tmp/fsr4_npu/.devlock` + `su -c` + `timeout 12`。
- 只运行本仓库自写极简内核（loop 次数、指针/len 槽位均由脚本固定）；参数语义不明的内核不要跑。
- 不改系统分区；新产物只写 `artifacts/xmnpu/kernels/`、`/tmp/kc-asm*` 与设备 `fsr4_npu/xmnpu/`。
