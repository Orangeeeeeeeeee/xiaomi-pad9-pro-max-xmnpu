# xmnpu `.mida` 内核 ELF 格式（玄戒 O3 NPU）

来源：`libxnnl.so` 内嵌 65 个 `.mida` 内核模块（`artifacts/mac-analysis/kernels/elf*.elf`，其中 64 个非空、`elf00_nokernel.elf` 为空模块）。
工具：`tools/xmnpu_elf.py`（解析/重建/补丁/新建）、`tools/kernel_abi.py`（k_abi/k_info/k_arg 解码）、`tools/npu/xmnpu_elf_run.cpp`（真机 raw mida loader + kernel node runner）。
验证：全部 64 个非空模块 `parse()` → `build()` 与原文件**逐字节一致**；用 builder 新建的单 kernel ELF 见 `/tmp/lead_xmnpu_test/single_copyKernel.elf`（结构经 readelf 核对）。

## 1. ELF 头与程序头

- ELF64 小端，ET_EXEC，`e_machine = 0x120`（288，XRING/xmnpu），`e_flags = 1`，`e_entry = 0`，`e_version = 1`。
- 节头表在文件末尾；shstrtab 索引 1（`.text` 起），`.strtab` 在 shstrtab 之后。
- 程序头固定 4 个（有 DSMEM 时 4 个；无 DSMEM 时 3 个：PHDR + LOAD R + GNU_STACK）：
  1. `PT_PHDR` off=0x40 vaddr=0x10040，size=56*phnum，R，align 8。
  2. `PT_LOAD` R：off=0，vaddr=0x10000，size=64+56*phnum（ELF 头+程序头）。
  3. `PT_LOAD` R|E：off=`align128(hdrend)`（`.text` 非空）否则 `hdrend`；vaddr=`0x11000+off`；size=rx 区间；align 0x1000。包含 `.text`（LLVM 辅助函数，如 `__fdiv_rn`、C++ thunk，自身对齐 128）与被引用内核的 `.k_text.*` 节（按符号顺序、每个 align 128）。
  4. （当存在 DSMEM）`PT_LOAD` RW：**尚未在原始模块中出现过独立 RW LOAD**——DSMEM 的 `.bss` 为 NOBITS，不占文件；本工具按 LLD 布局把 `.bss` 放在 rx 末尾后的页面对齐地址（见 §2）。
  5. `PT_GNU_STACK` RW。
  - 注：更准确地说，原始模块 phnum 由 `1 + (R) + (RX) + (DSMEM? 1:0) + 1(GNU_STACK)` 组成；`xmnpu_elf.py` 已按此重建并与 64/64 原文件一致。`.bss` 位于 RX 段之后的虚拟地址空间（`sh_addr`），不在 LOAD 文件大小中。

## 2. 段/节布局

节顺序（原始模块）：
1. `.text`（PROGBITS, AX, align 4 或 128，可为空）。
2. `.k_text.<kernel>`（PROGBITS, AX, align 128），每个 kernel 一个；func 符号指向节首，大小 = 代码字节数（16 的倍数）。
3. `.k_abi.<kernel>`（SHT `0x70000030`，12B，非 alloc）。
4. `.k_info.<kernel>`（SHT `0x70000031`，12B，非 alloc；实际可能 8B/12B）。
5. `.k_arg.<kernel>`（SHT `0x70000032`，2B/参数，非 alloc）。
6. `.comment`：`"Linker: LLD 16.0.6\0"`。
7. `.symtab`（SYMTAB，LOCAL 在前 GLOBAL 在后；含 null、FILE `<module>.mida`、`.text` locals、`.bss` locals `llvm.xmnpu.kernel.<k>.dsmem`、每个 kernel 的 GLOBAL FUNC）。
8. `.shstrtab`、`.strtab`、节头表。

DSMEM（`.bss`）：
- 仅当模块中有 kernel 的 `.dsmem` 符号时存在。
- `.bss` VA = `align512(rx_end)` + （若 rx_end 非 0x1000 对齐则再 +0x1000，取下一个页边界；否则 0）——详见 `xmnpu_elf.py::_layout`。
- 每个 DSMEM kernel 在 `.bss` 内有一个 `llvm.xmnpu.kernel.<name>.dsmem` 的 LOCAL OBJECT 符号：`value = bss_va + running offset`，`size = k_abi.resource.dsmem << 7`（即 dsmem 以 128B 为单位）。
- 对齐：多数模块每个 kernel dsmem 按 512 对齐；少数模块（LayerNorm/RMSNorm 等）非均匀（0x80、0x44 等按符号对齐）。解析时保留原始符号值；新建内核统一按 512B 对齐。
- `.k_abi/.k_info/.k_arg` 的文件偏移从 `.bss` 的文件偏移（即使 `.bss` 是 NOBITS 也有对齐后的 file offset）开始顺序排列。

ELF 节头 flags：`.k_text` 为 AX；`.k_*` 元数据非 alloc；`.text` 为 AX。

## 3. 内核元数据（详见 `tools/kernel_abi.py`）

### .k_abi.<name>（u32[3]，12B）
- word0 `KernelResource`（KernelImpl +0x3c）：`sreg = bits[0:8]`，`vreg = bits[8:17]`（9 位），`dsmem = bits[17:28]`（11 位，单位 128B）。
- word1 `KernelControl`（+0x44）：`f0 = bits[0:2]`，`f1 = bits[2:9]`，`f2..f8 = bits[9..16]`（逐位；语义待定，可能为 cache/atomic/分块属性）。
- word2 `KernelMode`（+0x40）：4 个字段（详见 kernel_abi.py `decode_mode`）。注：word2 对应 +0x40、word1 对应 +0x44（Load 处 `stp w10,w8,[x9,#0x40]`：word2→+0x40、word1→+0x44）。

### .k_info.<name>（u32[3]，12B 或更短）
- word0 `StackSize`（+0x54），Load 时向上取整到 0x200 倍数。
- word1 `GridDimEn` 位域（+0x48）：bits0..2 GridDimEn[3]，bits3..5 DispatchDimEn[3]，bits6..8 BaseThdblkIdEn[3]，bit9 PrintBufEn。
- word2 `KernelCacheInfo`（+0x4c）：bit0 tma_ld_en，bit1 tma_st_en，bits2..9 load cache flags（ldkp_*），bits10..16 store cache flags（stkp_*）；`InsertCache[0] = (word2 & 0x4c)!=0`，`InsertCache[1] = (word2 & 0x4c00)!=0`。
- word2 仅在 section size >= 9 时被读取。

### .k_arg.<name>（u16[nparams]）
- 低 8 位 `slot`：mode 0（inline）时是 runtime 放置 IB 立即数到参数寄存器的槽位（0,2,4…，每个 u64 占 2 槽）；mode 1（mem）时恒为 0（按声明顺序打包进连续参数内存，对齐 = 参数大小）。
- bits[8:12] `dtype`：0=1B、1=2B、2=4B、3=8B（大小=1<<dtype）；>3 视为特殊（结构体/TMA，解析器标 `?`）。
- bits[12:16] `mode`：0=inline（IB 立即数流），1=mem（连续参数内存，struct type==1 复制到单独区域，参数保存偏移）。
- 校验（来自 libxnumd `ParamsCheck`）：kernel 注册的参数个数/大小必须与 .k_arg 推算一致。
- 示例：`scatter_nd.mida::copyKernel`：`.k_arg = [0x0300, 0x0302, 0x0304]` → 3 个 u64 inline 参数（slot 0/2/4），`k_abi = sreg=16, vreg=2, dsmem=0`，`k_info` stack size 0（0x200 取整）等。

## 4. 工具用法

```bash
# 解析并打印
python3 tools/xmnpu_elf.py info artifacts/mac-analysis/kernels/elf07_copyKernel.elf
# 验证 round-trip（64/64 字节一致）
python3 tools/xmnpu_elf.py verify 'artifacts/mac-analysis/kernels/elf*.elf'
# 新建单 kernel ELF（从原模块提取 kernel code/元数据）
python3 - <<'EOF'
import sys; sys.path.insert(0,'tools'); import xmnpu_elf as X
m = X.MidaElf.load('artifacts/mac-analysis/kernels/elf07_copyKernel.elf')
k = [k for k in m.kernels if k.name=='copyKernel'][0]
n = X.MidaElf(module_name='scatter_nd.mida')
n.syms=[X.Sym('',0,0,'undef',0,0), X.Sym('scatter_nd.mida',0x04,0,'abs',0,0)]
n.kernels=[X.Kernel(name='copyKernel', text=k.text, abi=k.abi, info=k.info, arg=k.arg, dsmem=0)]
n.syms.append(X.Sym('copyKernel',0x12,0,'ktext:copyKernel',0,len(k.text)))
open('/tmp/x.elf','wb').write(n.build())
EOF
```

## 5. 与加载器/真机验证状态

- `midaModuleLoadData` 解析 ELF 由 libxnumd `ModuleImpl::Load @0x9363c` 完成；loader 是否接受自建 ELF 正在由 kc-device（`xmnpu_elf_run`）与 kc-loader 静态分析确认中（见 `notes/xmnpu-loader.md` / 后续更新）。
- 符号表顺序、`.text` 处理（LLVM 辅助函数）、`.bss` 布局规则均已按 64 个模块实证；新模块只需提供 kernel 的 `.text`+k_abi/k_info/k_arg。
