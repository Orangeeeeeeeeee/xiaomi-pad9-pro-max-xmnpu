# xmnpu Loader / ABI 规则（libxnumd.so 静态逆向）

日期：2026-12-17
作者：kc-loader（Phase 0，主机静态分析，未碰真机）
对象：`rom/vendor_root/lib64/libxnumd.so`（1,008,128 B，AArch64 ELF，stripped 但保留 `npu::umd::*` 符号）
范围：回答「自建 `.mida` ELF 如何被 `midaModuleLoadData` 加载、`midaModuleGetFunction` 取函数、作为 raw kernel node 执行」的 A–D 四组问题。
证据：`artifacts/xmnpu/xnumd_loader_disasm.txt`（本次整理的关键函数完整反汇编，含地址）；`artifacts/xnnl/xnumd_*.txt`（前期资料）。下文 `0x…` 均为 `libxnumd.so` 内 vaddr（亦可直接当文件偏移，前 3 个 PT_LOAD 的 vaddr==file offset）。

**可信度**：全部结论来自 AArch64 反汇编逐条阅读；尚无真机 IB dump 校核（标注为「静态推断」）。已有真机事实（`notes/xmnpu-runner.md`）可作为交叉验证：自建 `single_copyKernel.elf`（1552 B）被 `midaModuleLoadData` 接受并跑出与 `elf07_copyKernel.elf` 逐字节一致的结果。

---

## 0. 地址速查

| 地址 | 符号 | 作用 |
|---|---|---|
| 0x91da4 | `midaFunctionGetAttributes` | 导出：取 dsmem/stack/numArgs |
| 0x91ecc | `midaModuleLoadData` | 导出：加载整块 ELF 字节 |
| 0x92344 | `midaModuleGetFunction` | 导出：按名取 KernelImpl* |
| 0x923c0 / 0x92428 | `KernelPara::SetParamsNum` / `SetParams` | 把 `midaKernelParams` 拷入 24B 条目 |
| 0x925ec | `KernelPara::Copy` | 由 `midaKernelNodeParams` 建参数表（N×24B） |
| 0x926f8 | `KernelImpl::ctor` | 0x98 字节；字段清零 |
| 0x92804 | `KernelImpl::PrintInfo` | 打印 resource/control/mode/stack/dims/cache/k_arg |
| 0x92c64 | `KernelImpl::GetConstantBufSize` | mem 参数缓冲大小与占用字数 |
| 0x92db4 | `KernelImpl::ParamsCheck` | 参数大小/type/资源配额校验 |
| 0x93028 | `KernelImpl::GetStructBufSize` | 结构体参数总大小 |
| 0x930a8 | `KernelImpl::GetAttributes` | 给 `midaFunctionGetAttributes` |
| 0x930d8 | `KernelImpl::ArgsSort` | 按 `.k_arg` 低字节排序（另有内联副本） |
| 0x931c8 | `ModuleImpl::ctor` | 存 6 个节名前缀/长度 |
| 0x9363c | `ModuleImpl::Load(void const*, u32)` | 节解析、文本打包、入口地址赋值 |
| 0x94e3c | `ModuleImpl::Load(char const*)` | 读文件后调用上一重载 |
| 0x950dc | `ModuleImpl::GetKernel` | map 查内核 |
| 0x95b80 | `IBCommand::GetKernelIBSize` | 计算 IB 字节数 |
| 0x96124 | `IBCommand::PrepareKernel` | 生成 16 个头部字 + 参数 + 维/打印缓冲 + 结束字 + cache |
| 0x96a58/0x96ab4/0x96bac | `InsertStoreCacheCmd`/`InsertLoadCacheCmd`/`InsertCacheCmd` | cache 指令辅助 |
| 0x979dc | `ElfReader::Load` | ELF 头/节表/shstrtab 解析 |
| 0x5f5a8 | `midaSubgraphAddKernelNode` | 导出：子图加 kernel 节点 |
| 0x65d64 | `SubgraphImpl::AddKernelNode` | ParamsCheck → 建节点（0x98 B） |
| 0x8788c | `GraphImpl::AddKernelNode` | 图版同样流程 |
| 0x892b8 | `midaGraphAddKernelNode` | 导出：图加 kernel 节点 |
| 0x63098 / 0x630e4 | `KernelNodeImpl::Init` / `SetParams` | 节点保存 func/参数 |
| 0x69098 | `KernelNodeExecImpl::PrepareIB` | 分配栈/参数缓冲尺寸 + 调 `PrepareKernel` |
| 0x6930c | `KernelNodeExecImpl::SetParams` | 运行期改参（再走 ParamsCheck + PrepareKernel 更新） |

---

## 1. 结论速览

1. **没有任何完整性/签名/校验和/重定位/符号表检查**。`ElfReader::Load` 只检查 `e_ident[0]==0x7f && e_ident[1]=='E'`，然后直接信任 `e_shoff/e_shnum/e_shstrndx` 读节表与节名字符串表；不看 `e_machine/e_type/e_entry/e_phoff/e_phnum/sh_addr/sh_addralign/sh_flags`，**不读 `.symtab/.strtab/.dynsym`**。整个加载过程只做「按节名/节类型分发 → 解析 `.k_*` 节 → 把 `.text`+`.k_text.*` 字节按节表顺序拼成一块设备文本区」。
2. 内核识别/函数解析**只依赖节名**：`.k_text.<kernel>`、`.k_abi.<kernel>`、`.k_info.<kernel>`、`.k_arg.<kernel>`。`midaModuleGetFunction` 按 `<kernel>` 名称精确匹配（`std::unordered_map<string,KernelImpl*>`），无大小写/通配处理，且**不会懒创建**。
3. **执行入口** = 模块文本区设备 VA + 该内核的 `.k_text.<kernel>` 在文本区中的字节偏移。`e_entry`、sh_addr、函数符号地址全部无关。所以自建 ELF 只需让目标指令位于对应 `.k_text.<name>` 第 0 字节。
4. 唯一与「地址」有关的硬规则：**文本区是连续拼接的，按节表顺序**；`.k_text.*` 段的起始偏移必须是 128 B 的倍数（否则 Load 返回 8）。`.text` 段不要求 128 对齐，但其长度若不是 128 的倍数，会**破坏其后** `.k_text.*` 的对齐；因此模板应让 `.text` 长度=0 或为 128 倍数，或把 `.text` 放在所有 `.k_text.*` 之后。
5. 参数打包由 `.k_arg`（每参 2 B）驱动：`mode=1`（低 nibble `0x1000`）走**设备参数缓冲**（`GetConstantBufSize`/`GetStructBufSize` 布局，`PrepareKernel` 写入并生成 `StaticStructParamsInfo`）；否则走 **inline IB 立即数**（`0x1002`/`0x1102` 之类的参数指令字）。打包规则只取决于 `.k_arg`/`.k_abi`/`.k_info` 和运行期 `midaKernelParams{data,size,type}`。
6. 会「卡住」自制 ELF 的只有 **ABI 一致性**（N 个参数必须提供、每参 size 必须匹配 dtype、type=2 不支持、寄存器配额、文本对齐、总文本非 0、`.k_text` 必须存在），**没有代码签名/SHA/节内容哈希**之类不可绕过的机制。可以任意改 `.k_text` 指令字节（长度变了只要 ABI 节一致即可；但注意栈/寄存器配额与探测器见 §5）。

---

## 2. A. ELF 校验规则

### 2.1 `midaModuleLoadData` 调用链（0x91ecc）

签名：`midaStatus midaModuleLoadData(midaModule_t* out, midaDevice_t dev, const void* data, uint32_t size)`

行为（逐条）：
- `dev==0 || size==0` → 返回 1，`*out` 不写。
- `new ModuleImpl(dev)`（0x110 B）→ `ModuleImpl::Load(data,size)`。
- Load 失败：析构+delete，`*out=NULL`，返回 Load 的错误码。
- 成功：`*out=mod`，`DeviceImpl::AddModule(dev,mod)`，返回 0。
- 注意：**没有 memcpy 输入缓冲**，Load 期间直接读调用者的 `data` 指针；输入缓冲需在 Load 返回前保持有效。

`ModuleImpl::Load(void const*, u32)`（0x9363c）先构造 `ElfReader` 调 `Load(data)`；失败时记录一行日志（源文件/行号，非实质校验）并返回 **8**。

### 2.2 `ElfReader::Load`（0x979dc）实际读取的字段

```asm
97a08: cbz  x1, 0x97aa0            ; ptr==NULL -> return 1
97a0c: ldrb w8,[x1]                ; e_ident[0]
97a10: cmp  w8,#0x7f
97a14: b.ne 0x97a98                ; -> return 8
97a18: ldrb w8,[x1,#1]             ; e_ident[1]
97a1c: cmp  w8,#0x45               ; 'E'
97a20: b.ne 0x97a98                ; -> return 8
97a24: ldrh w8,[x1,#0x3c]          ; e_shnum
...
97a44: ldr  x8,[x19,#0x28]         ; e_shoff
97a50: add  x1,x19,x8; bl memcpy   ; 直接拷贝 e_shnum*64 字节节表（无边界检查）
97a68: ldrh w8,[x19,#0x3e]         ; e_shstrndx
97a70: add  x8,x21,x8,lsl #6       ; shdr[e_shstrndx]
97a74: ldr  x2,[x8,#0x20]          ; sh_size of shstrtab
97a78: add  x10,x2,#0xf; and x10,#~0xf  ; alloca(round16)
...   memcpy(shstrtab, elf + shdr[e_shstrndx].sh_offset, sh_size)
```

结论字段表（ELF64 小端布局；`ElfReader` 硬编码按 64 位节表 64 B 解析）：

| 字段 | 偏移 | 是否读取/规则 |
|---|---|---|
| `e_ident[0]` | 0 | **必须 0x7f** |
| `e_ident[1]` | 1 | **必须 'E' (0x45)** |
| `e_ident[2..15]`（CLASS/DATA/VERSION/OSABI） | 2 | 不读（但后续按 64 位小端解析，实际请用 ELF64 LE） |
| `e_type` | 0x10 | 不读（ET_EXEC/ET_DYN/ET_REL 都接受） |
| `e_machine` | 0x12 | 不读（0x120 等任意值） |
| `e_version` | 0x14 | 不读 |
| `e_entry` | 0x18 | **不读** |
| `e_phoff/e_shoff` | 0x20 / 0x28 | 只读 `e_shoff`；无程序头解析 |
| `e_phentsize/e_phnum` | 0x36 / 0x38 | 不读 |
| `e_shentsize` | 0x3a | 不读（硬编码 64） |
| `e_shnum` | 0x3c (u16) | 读；节表项数 |
| `e_shstrndx` | 0x3e (u16) | 读；索引到 shstrtab 节 |
| `sh_name` | +0x00 | 读；作为 shstrtab 内偏移取 C 字符串（无长度检查） |
| `sh_type` | +0x04 | 读（u32）；用来识别 `0x70000030/31/32` 特殊节 |
| `sh_flags` | +0x08 | **不读** |
| `sh_addr` | +0x10 | **不读** |
| `sh_offset` | +0x18 | 读；节数据指针 = `elf_base + sh_offset`（无越界检查） |
| `sh_size` | +0x20 | 读（64 位；多处截断为 u32 使用） |
| `sh_link/sh_info` | +0x28/+0x2c | 不读 |
| `sh_addralign` | +0x30 | **不读**（128 对齐只作用于文本运行偏移，见 2.3） |
| `sh_entsize` | +0x38 | 不读 |

`ElfSection` 结构（构造于 0x97808）：`{void* data@0, u32 type@8, u32 size@0x10, std::string name@0x18}`，大小 0x30。`get_name` 返回 name 的副本。

`ElfReader::Load` 返回值：`ptr==0 → 1`；magic 不符 → 8；成功 → 0。**不做任何 `sh_offset+sh_size <= input_size` 检查**（越界读风险由调用者保证；正常 LLD 产物/自建 ELF 只要内部自洽即可）。

### 2.3 `ModuleImpl::Load` 节分发表（0x9363c）

`ModuleImpl::ctor`（0x931c8）预存 6 组前缀（`std::string` + 长度，长度在 `module+0xb0..0xc4`）：

| module 字段 | 前缀 | 长度 | 含义 |
|---|---|---|---|
| +0x20 | `.k_text.` | 8 | 内核文本节 |
| +0x38 | `.text` | 5 | 设备公共文本节 |
| +0x50 | `.k_abi.` | 7 | 内核 ABI |
| +0x68 | `.k_info.` | 8 | 内核配置 |
| +0x80 | `.k_arg.` | 7 | 参数描述 |
| +0x98 | `.rodata` | 7 | 模块名节（已证：内容即模块名） |

循环处理**每一个**节（含 section 0；节名匹配为「name 长度 ≥ 前缀长度 且 memcmp 前缀相等」，suffix=`name.substr(prefix_len)`）：

1. **`type==SHT_PROGBITS(1)` 且 name 前缀 `.k_text.`** → 内核文本
   - 记 `off = 模块当前运行文本偏移 [sp+0x3c]`（初值 0）。
   - `if (off & 0x7f) != 0`：日志 `"kernel text size not align to 128B\n"`（字符串 @0x40858，level 4，行号 373）→ **Load 返回 8**（路径 0x93a48→0x93a80→0x9379c→0x94988→0x936d0 `mov w20,#8`）。
   - `aligned = (size + 0x7f) & ~0x7f`；若 `aligned <= 0x800000`：`[k+0x38] = aligned >> 7`（单位 128 B 的块数，进 IB 头 word12 的高字节区）。
   - `[k+0x90] = off`（该内核在模块文本区中的字节偏移）；`[k+0x30] = size`（原始节大小，字节）。
   - 追加文本描述符 `{u32 off@0, u32 size@4, void* data@8}` 到 `module+0xf8` 的 vector；`off += aligned`。
   - 内核按 suffix（`name.substr(8)`）在 `module+0xc8` 的 `unordered_map<string,KernelImpl*>` 中查找或新建；**内核条目只会在这里/其他 `.k_*` 分支首次出现时创建**。
   - 注意：若 `aligned > 0x800000`（单内核对齐后 >8 MiB），`[k+0x38]` 保持 ctor 的 0（IB word12 blocks=0），但不报错。自建内核保持远小于 8 MiB。
2. **`type==SHT_PROGBITS(1)` 且 name 前缀 `.text`（前 5 字节）** → 设备公共文本
   - `if (size % 128) != 0`：日志 `"device text size not align to 128B\n"`（字符串 @0x29df5，level 3，行 388），**仅警告继续**。
   - 追加同样的描述符 `{off, size, data}`；`off += size`（**不向上取整**）。
   - 不创建内核、不写 KernelImpl 字段。
   - 关键副作用：若 `.text` 在某个 `.k_text.*` 之前且其 size 不是 128 倍数，则后面的 `.k_text.*` 会因 `off&0x7f != 0` 返回 8。**stock ELF 的 `.text` 都在 `.k_text.*` 之前且 size 以 128 对齐（或为 0）**。
3. **`type==0x70000030` 或 name 前缀 `.k_abi.`** → ABI（0x93db8–0x93ef4）
   - suffix = `name.substr(7)`；查/建 KernelImpl；**不检查 sh_size**，直接按 3×u32 读节数据前 12 字节：
     - `[k+0x3c] = w0`（KernelResource：sreg=w0[0..7]，vreg=w0[8..16]，dsmem=w0[17..27]）
     - `[k+0x40] = (w2 & 0xfff807ff) | 0x3f800`（KernelMode；低 11 位与 19..26 位被清，bits 11..18 强制 `0x7f`；stock raw w2=0x18 → 存储值 **0x3f818**）
     - `[k+0x44] = w1`（KernelControl，原样拷贝）
   - 若写 `mode` 相关位：`raw w2` 的 bits 3..4 是 mode1 字段（stock=3），bits 11..18 被 Load 覆盖为 0x7f，写什么都会被改。
4. **`type==0x70000032` 或 name 前缀 `.k_arg.`** → 参数描述（0x94040–0x94244）
   - suffix=`substr(7)`；`N = size >> 1`；`[k+0x7c]=N`；
   - `[k+0x68] = new u8[2N]`，拷贝节数据前 2N 字节（**奇数长度时最后 1 字节被丢弃，不报错**）；
   - `[k+0x70] = new u32[N]`，初始 `idx[i]=i`，插入排序，键 = `k_arg[idx][低字节]`（u16 的 bit0..7；即 inline 模式的 slot 或 mem 模式的 0）；若发生交换 `[k+0x78]=1`（ArgsSorted 标志；PrepareKernel/GetConstantBufSize 总是用 `[k+0x70]` 的排序索引遍历）。
   - 排序稳定；对 stock/自建 ELF 只要低字节单调就保持声明顺序。
5. **`type==0x70000031` 或 name 前缀 `.k_info.`** → 配置（0x94394–0x9453c）
   - suffix=`substr(8)`；查/建内核；
   - `w0`：`[k+0x54] = (w0 + 0x1ff) & ~0x1ff`（StackSize，**loader 负责按 512 向上取整**；原始值不必对齐）；
   - `w1`：`[k+0x48] = w1`（GridDimEn 位图）
   - 仅当 `sh_size >= 9`（`cmp x8,#9; blo`，**不是 >=12**）才读 `w2`：`[k+0x4c]=w2`（KernelCacheInfo）；`(w2 & 0x4c)!=0 → [k+0x50]=1`；`(w2 & 0x4c00)!=0 → [k+0x51]=1`（InsertCache[0]/[1]）。
   - 若 `sh_size < 8` 会越界读垃圾值；模板固定 12 B。
6. **name 前缀 `.rodata`**（任意 type，实际 stock 无此节）→ 模块名（0x9453c–0x947bc）
   - 节**内容**（`sh_size` 字节）整体作为 `std::string` 赋给 `module+0x08`（模块名）；前缀后缀被忽略。**可选**。
   - 模块名只用于 `[k+0x28]` 的 C 字符串（日志/分析字段）与 `midaModuleGetFunction` 日志；不影响执行。stock 65 个 ELF 都没有 `.rodata*`，模块名来自 `STT_FILE` 符号——但 **loader 不读任何符号，所以 `STT_FILE` 只是给工具/反汇编用的**。
7. **其余节**（`.bss` SHT_NOBITS、`.symtab`、`.strtab`、`.shstrtab`、`.comment`、`.note.*`、`.dsmem` 等）→ 完全忽略：不拷贝、不校验、不解析。`.bss` 不分配/不清零：内核不能依赖链接期静态变量初值（运行时状态用栈或参数）。
8. `.k_text.` 分支的「先对齐检查后创建内核」：若 `.k_abi/.k_arg/.k_info` 先于对应 `.k_text.` 出现，它们也会先创建 KernelImpl，之后 `.k_text.` 再填 `textOffset/textSize/blocks`。所以 `.k_*` 节之间顺序自由；**只有 `.text` 与 `.k_text.*` 的相对顺序影响文本偏移与对齐**。

### 2.4 加载收尾：文本打包与入口地址（0x947c4–0x94df8）

- 若运行文本偏移 `off == 0`（没有任何 `.text`/`.k_text.*` 字节）→ 日志 `"module no kernel\n"`（@0x2aedb，level 3，行 428），**返回 11**，加载失败。注意判据是「文本总字节数」而非内核数：只有 `.k_text` 但没有（大小>0）方法的极端情况不常见；只有 `.text` 无内核则会成功返回但 0 内核。
- 否则：
  - `new MemoryImpl(device, false, true)` → `module+0xf0`；
  - `MemoryImpl::Alloc(off, flags=5, 0, "NPU_KernelCmd")`（字符串 @0x2e73b）→ 得到 host 指针 `mem+0x10` 与设备 VA `mem+0x18`；
  - `memset(host, 0, off)`，把每个描述符 `memcpy(host+desc.off, desc.data, desc.size)`；
  - 遍历内核 map：`k=[node+0x28]`；`off_k=[k+0x90]`；`[k+0x80] = devVA + off_k`（**执行入口设备 VA**）；`[k+0x88] = host + off_k`；若模块名非空写 `[k+0x28]=模块名 C 串`；
  - 之后 `MemoryImpl::CacheEnd()`（设备 cache 同步；不影响 ELF 规则）。

**关于入口/地址的最终结论**：
- 执行入口只由 `[k+0x80] = 文本区设备 VA + [k+0x90]` 决定，`[k+0x90]` 是该 `.k_text.<name>` 在拼接文本区中的偏移。函数符号的 st_value、`e_entry`、`sh_addr` 全部不参与。
- 没有任何重定位处理（SHT_REL/SHT_RELA 被当普通节忽略）：`.k_text` 中不能依赖链接期绝对地址；必须位置无关（stock 内核即如此）。若自写汇编，只能用 PC 相对寻址/参数传地址。
- `sh_addralign` 不读；但请注意 stock ELF 的 `.k_text` sh_addralign=128 只是链接器习惯，loader 的 128 检查在运行偏移上（§2.3 第 1 条）。
- 没有任何 checksum/SHA/signature/build-id/节内容一致性检查；`.k_abi/.k_info/.k_arg` 的数值也不与 `.k_text` 交叉核对。

### 2.5 容易踩的坑（均来自代码）

- `.k_arg` 长度为奇数：`N=floor(size/2)`，末尾字节被忽略不报错 → 参数个数悄悄少 1。
- `.k_info` 长度 9..11 时 `w2` 会被读出（按 12 B 读），8 字节则跳过 w2；`.k_abi` 无视 size 总读 12 B。
- 多个同名内核的同类节（如两个 `.k_info.foo`）会互相覆盖字段；只有一份 `.k_text.foo` 决定入口偏移，但若出现两份 `.k_text.foo` 会各自创建/复用同一条目，后者的 `[k+0x90]/[k+0x30]/[k+0x38]` 覆盖前者，而描述符两份都进文本区——别这么做。
- 前缀必须完整且带后缀：节名恰好是 `.k_abi`（长度 6）不匹配（长度必须 ≥7）；`.k_textX` 之类不匹配。`.rodata` 是 7 字符前缀，任意名字前缀 `.rodata` 均可（如 `.rodata.anything`）。
- 节名/`sh_name` 偏移指向的字符串必须在 shstrtab 内以 `\0` 结尾（`std::string` 构造按 C 串读）。
- 调用者缓冲：`ElfReader` 在 `Load` 内只做 `memcpy` 节表、alloca 拷贝 shstrtab；节数据在解析 `.k_*` 时按 `elf_base + sh_offset` 直接读原始输入缓冲 → 加载结束后内核参数原始值已拷贝到堆（`[k+0x68]` 等），但文本描述符仅存指针，**到文本区 `memcpy` 完成前（Load 返回前）输入 ELF 缓冲必须保持有效**（`midaModuleLoadData` 的调用约定要求）。

---

## 3. B. 内核查找、节点创建与参数打包

### 3.1 `midaModuleGetFunction`（0x92344）

签名：`midaStatus midaModuleGetFunction(midaFunction_t* out, midaModule_t mod, const char* name)`
- `mod==0` → 返回 1（`*out` 不动）。
- 调 `ModuleImpl::GetKernel(&local, name)`（0x950dc）：在 `module+0xc8` 的 `unordered_map<std::string,KernelImpl*>` 查找；未命中日志 `"can't find the kernel: %s"`（@0x3458e）并返回 1。
- 命中：`*out=KernelImpl*`，返回 0（`midaFunction_t` 实际是 `KernelImpl*`，执行/属性 API 直接接收它）。
- 名字=`.k_text.<name>`/`.k_abi.<name>`/… 的 suffix，**精确、区分大小写**。不查符号表，不做懒加载。

`midaFunctionGetAttributes(f, out)`（0x91da4 → `KernelImpl::GetAttributes` @0x930a8）：`out[0]=control&3`，`out[4]=stackSize(已 512 取整)`，`out[8]=(resource>>17)&0x7ff`（dsmem），`out[0xc]=N`。

### 3.2 节点创建入口与 `midaKernelNodeParams`

`midaSubgraphAddKernelNode` / `midaGraphAddKernelNode` 最终进入 `SubgraphImpl::AddKernelNode` / `GraphImpl::AddKernelNode`，**第一步就是 `KernelImpl::ParamsCheck(P->func, P)`**，失败记日志返回 1（节点不创建）。`KernelNodeImpl::Init` 只负责保存 `func`→节点+0x28、`KernelPara::Copy`→节点+0x30、`nodeIndex`/flags；`KernelNodeImpl::SetParams`（0x630e4）也会重跑 `ParamsCheck`（失败日志 `"midaKernelNodeParams set error\n"` @0x3e86b）。

`midaKernelNodeParams`（由 `KernelNodeImpl::PrintInfo` @0x63168 与 `Copy` 交叉确认）：

| 偏移 | 类型 | 字段 |
|---|---|---|
| +0x00 | u32[3] | `dispatchDim[3]` |
| +0x0c | u32[3] | `thdblkDim[3]`（thread block 尺寸） |
| +0x18 | u32[3] | `baseThdblkId[3]` |
| +0x24 | u32[3] | `gridDim[3]` |
| +0x30 | u32 | `sharedMemBytes`（准备 IB 时传给 `PrepareKernel` 的 `stack` 无关；见下） |
| +0x34 | u32 | 保留/填充 |
| +0x38 | `KernelImpl*` | `func`（`midaFunction_t` 即此指针） |
| +0x40 | `midaKernelParams*` | `params` 数组（每项 16 B：`void* data@0, u32 size@8, u32 type@0xc`） |
| +0x48 | u32 | `subGridId`（进 IB 结束字 bits8..15） |
| +0x4c | u32 | `gridId`（进 IB word0 高半字） |
| +0x50 | u32 | `interleave`（进 IB word0） |
| +0x54 | u32 | `traversal`（IB 头里未直接体现；`PrepareKernel` 的 word0 只用了 +0x4c/+0x50，见 §4.2） |

**没有 numParams 字段**：参数个数固定取 `KernelImpl` 的 `N = .k_arg size/2`；调用者必须提供至少 N 项（`KernelPara::Copy` 分配 `N*24` 并逐项 `SetParams`，少给会越界读 `params` 数组）。
`midaKernelParams`：`{void* data; uint32_t size; uint32_t type;}`（16 B）。`type`：0=内联标量/指针（`data` 指向的值按 size 拷贝），1=结构体/描述符（`data` 指向 size 字节，被单独拷到堆/struct 区），2=已废弃的 tensor sharp（ParamsCheck 直接拒绝）。

### 3.3 `ParamsCheck`（0x92db4）规则

`Check(kernel, P)`：`N=[k+0x7c]`；`params=P+0x40`；按**声明顺序** `i=0..N-1` 读 `raw=k_arg[i]`，`dtype=(raw>>8)&0xf`，`size=[params+i*16+8]`，`type=[params+i*16+0xc]`：

| dtype（`1<<dtype`） | size 要求 | 其它 |
|---|---|---|
| 0（u8） | 必须 1 | `type==2` 拒绝 |
| 1（u16） | 必须 2 | 同上 |
| 2（u32） | 必须 4 | 同上 |
| 3（u64） | 必须 8，**或** `size!=8` 且 `type!=0`（即 type=1 结构体大小任意）；大小不符且 type==0 → 拒 | `type==2` 拒 |
| >3 | 记日志 `"error: unsupported args datatype \n"` @0x3eb80 **但继续**（仍拒绝 type==2）；实际到 `PrepareKernel` 才返回 1 | — |

- 任何参数 `type==2` → 日志 `"tensor sharp params %d set error\n"` @0x2dbad，返回 0。
- size 不符 → 日志 `"kernel params %d set error, datatype:%d size:%d paratype%d\n"` @0x4081c，返回 0。
- 所有参数通过后做**资源配额**校验：`warps = (thdblk[0]*thdblk[1]*thdblk[2]) >> 5`（乘积先做 32 位整数、再逻辑右移 5，等价整除 32）；`sreg=resource&0xff`，`vreg=(resource>>8)&0x1ff`；`pu = *(u32*)(device+0x160)`（device 来自 `[k+0x18]`）：
  - `pu==1`：`sreg*warps <= 4096` 且 `vreg*warps <= 1024`，否则失败；
  - 否则：`sreg*warps <= 8192` 且 `vreg*warps <= 2048`，否则失败。
  - 注意 `warps` 是移位结果；`thdblk` 乘积 <32 时 warps=0 → 配额检查恒过（spawn 配置仍需设备接受，见 runner/硬件侧）。自建内核一般仍填合理 sreg/vreg。
- 返回 1 表示通过（`tbz w0,#0` 判失败）。

### 3.4 `KernelPara::Copy`（0x925ec）与 `SetParams`（0x92428）

- Copy：拷贝 geometry/shared/ids/func 等；按 `N*24 B` 分配条目并清零（entry：`data@0, value@8(u64), size@0x10, type@0x14`）；循环 `i=0..N-1` 调 `SetParams(&params[i])`。
- SetParams：`entry.size = pm.size`；`entry.type = pm.type`；然后：
  - `type==0`：`memcpy(entry+8, pm.data, pm.size)`（值直接内联在 8 字节槽）
  - `type==1`：`p=new char[size]; memcpy(p, pm.data, size); entry+0=p`（堆拷贝）
  - `type==2`：额外置 `para+0x60=1`（tensor 标记）、`para+0x64=当前索引`，并做与 type1 同样的堆拷贝
  - 其他 type：不拷贝（entry 保持全 0）
- 所以运行期 `midaKernelParams.data` 指向的缓冲只需在 `AddKernelNode/SetParams` 调用期间有效（type1 被拷走，type0 值被拷走；但 `KernelPara` 条目里 `entry+0` 用堆指针，安全）。

### 3.5 `ArgsSort`（0x930d8，另有内联副本 0x94194）

- 按 `raw` 的**低字节**升序插入排序，生成索引数组 `[k+0x70]`；`[k+0x78]` 记录是否重排。
- inline 模式下低字节是 **32-bit 参数槽位**（0,2,4,...）；mem 模式下 stock 全为 0（排序保持声明顺序）。
- `GetConstantBufSize`/`PrepareKernel` 都用排序后的 idx 遍历；`ParamsCheck`/`GetStructBufSize` 用声明顺序。也就是说**参数数组 `params[]` 必须按 `.k_arg` 的声明顺序提供**，排序只影响 IB/参数缓冲的填充顺序。
- 对自建内核：`.k_arg` 低字节是给 UMD 的「槽位」指令（inline）或占位（mem），按声明顺序递增即可（inline u64 步进 2）。

### 3.6 `GetConstantBufSize`（0x92c64）语义

`u32 GetConstantBufSize(u32* usedWords)`：非 NULL 时计算并缓存 `[k+0x58]`，把「inline 等价字数」写入 `*usedWords`；若 `usedWords==NULL` 仅返回已缓存的 `[k+0x58]`（未计算过则为 0）。

计算（按排序后的 `[k+0x70]` 遍历，`off` 字节游标初值 0，`cnt` 字数初值 0）：
- dtype0：`off += 1; cnt += 1`
- dtype1：`off = align2(off); off += 2; cnt += 1`
- dtype2：`off = align4(off); off += 4; cnt += 1`
- dtype3：`off = align4(off); off += 8; cnt = align2(cnt); cnt += 2`（每 u64 记 2 字）
- 其它 dtype：记 `"unsupported args datatype \n"`（@0x41030c，level 1）跳过。

循环结束后看**声明顺序第一项** `k_arg[0]`：若其 mode nibble `(raw & 0xf000) == 0x1000`（mem 模式）→ `[k+0x58] = align16(off)` 并缓存；否则 `[k+0x58]` 保持 0（inline 内核常量区为 0）。`*usedWords = cnt`（无论 mode）。
- 因此：**mem 内核的常量/参数缓冲大小 = 按上面规则对 dtype 序列排布后向上取 16 B**；inline 内核 `GetConstantBufSize` 返回 0，但 `usedWords` 用于 IB 尺寸。
- 若 N==0：直接返回 0（不写 `[k+0x58]`、不写 `*usedWords`）。
- 混合 mode 的 `.k_arg` 行为不一致（第一项 mode 决定常量缓冲大小；每项自己的 mode 决定打包），stock 686 内核无混合；自建不要混用。

### 3.7 `GetStructBufSize`（0x93028）语义

`u32 GetStructBufSize(KernelPara* para)`：若 `[k+0x60]` 缓存标志已置则返回 `[k+0x5c]`；否则按**声明顺序**遍历 `N` 项：当 `raw & 0xf00 == 0x300`（dtype3）且 `para entry.type == 1` 时，`total += align16(size)`（`[k+0x5c] += (size+15)&~15`）；最后置 `[k+0x60]=1` 并返回 total。
- 结构体区位于参数缓冲之后：`GetStructBufSize` 的总量与 `constBufSize` 相加得到 `PrepareIB` 的总参数缓冲大小 `[this+0x2c] = constBufSize + structBufSize`；实际 host/device 结构体区基址 = 参数缓冲基址 + constBufSize（constBufSize 已 16 对齐；每结构体再按 16 对齐逐个排布）。
- 因此 `.k_info/.k_arg` 本身不决定 struct 大小；由运行时 `xparam.type`（1 的结构体参数）与 `.k_arg` dtype3 决定。`copyKernel` 全 type0 → struct 区 0；DemoAdd/TMA 描述符（type1, 64 B）在 mem 内核里占 64 B 且 16 对齐。

### 3.8 mode=0（inline）与 mode=1（mem）打包规则（`PrepareKernel`）

判定：每个参数的 `raw` 中 `mode = raw & 0xf000`；**恰好 `0x1000` 走 mem**，其他值（含 0）走 inline。整核头部是否带常量缓冲地址字由 `k_arg[0]` 的 mode 决定（`GetConstantBufSize()!=0`）。

**inline（mode=0）**：写进 IB 的参数指令字（每字 64 位；低 32 位 = 指令，高 32 位 = 立即数/值半部）。**注意：IB 字的低 32 位里并不编码 dtype**——`(0x1002 + (raw<<8)) & 0xfffe` 这个 64 位 `and x9,x9,#0xfffe` 会把 raw 里的 dtype 位（bits16+）清掉，只保留槽号：
- 通用槽位公式：`slot_word(slot) = 2 | (slot << 8)`（即 bit1 置位，槽号在 bits8..）。`.k_arg` 低字节 `s` 是相对参数区基址的偏移，硬件参数槽号 = `0x10 + s`。
- dtype 0/1/2（1/2/4 B）：1 个 IB 字，`low = 0x1002 + (s<<8)`（= `slot_word(0x10+s)`）；高 32 位 = 值（零扩展到 u32；byte/half/word 取决于 dtype，分别取自 `entry+8` 的 1/2/4 字节）。
- dtype 3（8 B）：占 **2 个连续 IB 字**：
  - 字 A：`low = 2 | ((0x10+s)<<8)`（= `0x1002 + (s<<8)`），高 32 位 = 值低 32 位（`entry+8`）；
  - 字 B：`low = 0x1102 + (s<<8)`（= `slot_word(0x11+s)`），高 32 位 = 值高 32 位（`entry+0xc`）；
  - 若进入该参数前槽位跟踪器 `w20` 为奇数，先在 A 前插 1 个填充字 `low = 2 | (w20<<8)`、高 32 位 = 0（stock 无此情况）。
- 槽位跟踪：初值 `0x10`；dtype≤2 后 `w20 = s + 0x11`，dtype3 后 `w20 = s + 0x12`；`w25 = max(w25, w20)`（用于最终对齐填充与 `GetKernelIBSize` 估算）。stock 的 slot 为 0,2,4,... / 8,9,10,11 时无填充、步进一致。
- 例：`copyKernel` 的 `.k_arg = [0x0300, 0x0302, 0x0304]`（3×u64 inline slot 0/2/4）→ 6 个 IB 字（无填充）：
  - arg0 (s=0)：A low=0x1002 (high=v0_lo)，B low=0x1102 (high=v0_hi)
  - arg1 (s=2)：A low=0x1202 (high=v1_lo)，B low=0x1302 (high=v1_hi)
  - arg2 (s=4)：A low=0x1402 (high=v2_lo)，B low=0x1502 (high=v2_hi)
  - 即槽 0x10/0x11（arg0 低/高半）、0x12/0x13（arg1）、0x14/0x15（arg2）。16 个头字之后参数区 6 字，dims 扩展 0 字，`(6+pad2)` 补齐到 8 字（插 2 个填充字 `0x1602`,`0x1702`），再结束字 `0x3`；有 cache 块（stock copyKernel `k_info w2=0x404` → `w2&0x4c00` 非 0）再 +4 字 → 共 29 字（脚本 `--dump-ib` 实测 29）。
- inline type=1（结构体）罕见：代码仍会把结构体拷进结构体区（同 mem 路径的 host/device 结构体基址），A/B 两字的高 32 位填的是**结构体设备 VA**（低/高 32）而不是内联值，并写入 `StaticStructParamsInfo`（`{devVA@0, paramOffset@8, ibWordIndex@0x10}`）；stock 内联内核未出现 type1。

**mem（mode=1）**：参数写入调用者提供的**设备参数缓冲**（`PrepareKernel` 的 arg3=host 基址，arg4=设备 VA；`MemoryImpl` 由上层分配），IB 里只放两个头字：
- word16 = `0x1002 | ((devParamVA & 0xffffffff) << 32)`
- word17 = `0x1102 | ((devParamVA >> 32) << 32)`（高 32 位放 VA 高 32 位；`devParamVA` 是参数缓冲设备地址）
- 参数缓冲内排布（`w28` 字节游标从 0 起，与 `GetConstantBufSize` 完全一致；host 缓冲 `x16` 与设备地址按同偏移对应）：
  - dtype0：字节写，`cursor+1`
  - dtype1：`align2(cursor)`，写 2 B，`+2`
  - dtype2：`align4(cursor)`，写 4 B，`+4`
  - dtype3、type!=1（标量 u64）：`align4(cursor)`（注意是 **4 字节对齐**，不是 8），写 8 B，`+8`
  - dtype3、type==1（结构体）：结构体内容 memcpy 到**结构体区**（host 基址 = 参数缓冲 host 基址 + constBufSize，设备基址同理；位置按 `align16` 递增；`structBufSize = Σ align16(size)`）；参数缓冲里在 `align4(cursor)` 处写 **8 字节结构体设备 VA**（即设备结构体区地址），`cursor` 步进 8；同时在 `StaticStructParamsInfo` 数组（N_struct×24 B）里记录 `{structDevVA@0, paramOffset@8}`（`+0x10` 字段另有用途），数组指针与个数回写 `PreparePara`/`IBCommand`。
  - 参数缓冲的 `constBufSize` 取 `align16(cursor)`（所以结构体区起点 16 对齐）；总参数缓冲大小 = `constBufSize + structBufSize`。
  - 这就是 `.k_arg` 里 mem 模式的 `[7:0]` 低字节在 stock 中恒 0 的原因：偏移由 dtype 序列与顺序决定，不来自 `.k_arg`。
- **内核如何读参数**：UMD 只负责把参数放到 `slot`（inline，经 IB 参数指令）或设备参数缓冲（mem，基址由 IB 头 word16/17 给出；具体常量寄存器/加载约定由内核 ISA 代码决定）。因此自建内核必须用与 `.k_arg` 选择一致的读取方式；stock 编译器生成的方式（内核开头从常量缓冲/参数槽加载）需与 ISA 语义一致。对纯手写汇编，建议先用已知可用的 stock 内核字节修改来验证参数读取约定。

### 3.9 `midaKernelNodeParams` 字段到 `.k_*` 的映射小结

| 运行时字段 | 来源 |
|---|---|
| `func` | `midaModuleGetFunction` 返回的 `KernelImpl*` |
| `thdblkDim[3]` | 调用者给出；参与 warps 配额与 IB word10，以及 `ParamsCheck` |
| `dispatchDim[3]` / `gridDim[3]` / `baseThdblkId[3]` | 调用者给出；是否写进 IB 取决于 `.k_info w1`（GridDimEn）对应位 |
| `sharedMemBytes` | 调用者给出；`KernelNodeExecImpl` 仅存储（+0x34?），PrepareKernel 未用其值（`arg8` 实际上传的是 `[this+0x34]` 给 PrintBuf 块） |
| `subGridId`/`gridId`/`interleave` | 调用者给出；进 IB word1/word0/结束字（traversal 未进） |
| 参数个数 N / 类型 / 打包方式 | **`.k_arg.<name>`** |
| 栈大小 | **`.k_info w0`**（loader 512 取整；PrepareIB 分配 `MemoryImpl::Alloc(stackSize, 5, 0, "NPU_KernelStack")` + memset0 + CacheEnd） |
| 网格/维度是否上线 | **`.k_info w1`** 位图（bit0-2 gridDim[0..2]，bit3-5 dispatchDim[0..2]，bit6-8 baseThdblkId[0..2]，bit9 printBuf） |
| cache 指令块 | **`.k_info w2`**（bit0/1 tma，2..16 各类；`(w2&0x4c00)!=0` 触发 IB 末尾 32B cache 块） |
| sreg/vreg/dsmem | **`.k_abi w0`** 位域（也是 `midaFunctionGetAttributes` 的 dsmem 来源；ELF 符号 `.dsmem` 不被 loader 读取） |
| control/mode | **`.k_abi w1` / w2**（mode 被 loader 改写后 = `(w2 & 0xfff807ff)|0x3f800`） |
| 入口地址/文本块数 | 文本区设备 VA + `.k_text` 偏移；块数=`align128(size)/128` |

---

## 3.10 stock 统计（`artifacts/mac-analysis/kernels/elf*.elf`，脚本 `tools/xmnpu_loader.py` 扫描结果）

- 66 个文件中 64 个是有效 kernel 模块（rc=0）；`elf00_nokernel.elf` 文本为 0 → rc=11；`xnumd_elf_rel.elf` 不是 mida 模块（节表越界，loader 会崩，非样例）。
- 共 **686** 个内核；**0** 个 `.text` 非 128 对齐警告（stock `.text` 均为 128 倍数，放在 `.k_text.*` 之前，所以 `.k_text` 起始偏移=`.text` 大小=128 倍数）。
- `GridDimEn`：`0`×542、`1`×19、`2`×108、`7`×14、`3`×3；**无 bit9**（PrintBuf 块从不触发），bit3..8 从未使用。自建模板 w1 取 0 或 bit0..2 即可。
- `KernelCacheInfo`：`0x7`×418、`0x407`×144、`0x404`×112、`0x406`×3、`0x6`×8、`0x0`×1。`w2&0x4c00` 非 0（→ IB 末尾 4 字 cache 块）的有 0x404/0x406/0x407（共 259 个内核）；`w2&0x4c` 非 0 的几乎所有。
- 参数模式：全 inline（`mode=0`）284 个内核，全 mem（`mode=0x1000`）402 个内核，**无混合**。`KernelControl` 最常见 `0x3e10/0x2e10/0x2620/0x2640/0x2610/0x6640/0x6610/0x7a10`。`KernelMode` raw 在抽样中恒 0x18。
- 仅 1 个内核的 `ArgsSorted` 标志被置位（`.k_arg` 低字节非单调，插入排序改变了顺序）；其余 685 个声明顺序即排序顺序。
- 典型模块 `elf07_copyKernel.elf`：`.text`=0 B；8 个 scatternd 内核各 768 B（均 128 对齐）依次排列，copyKernel 在 textOffset=6144，textSize=256 → blocks=2；`.k_abi` sreg=16 vreg=2 dsmem=0 control=0x2620 mode raw=0x18；`.k_info` stack=0 GridDimEn=0 cache=0x404；`.k_arg` 3×u64 inline slot 0/2/4。`--dump-ib` 预测 29 个 64-bit 字（16 头 + 6 参数字 + 2 填充 + 结束字 + 4 cache 字），与 `GetKernelIBSize`=232 B 的保守分配相容。

---

## 4. C. `KernelNodeExecImpl::PrepareIB` 与 IB 指令格式

### 4.1 PrepareIB（0x69098）

符号签名：`PrepareIB(bool sizeOnly, PreparePara& prep)`。要点：
- `sizeOnly==true`（`w1 bit0=1`）：
  - `GetKernelIBSize(kernel, para, prep+0x40)` → `[this+0x28]`（IB 字节数；`prep+0x40` 字段作为 bool 传出？见代码 `ldrb w3,[x20,#0x40]`）。
  - 若 `[this+0x48]==1`（更新/特殊模式）则 `[this+0x28] += 8` 并复制 `prep+0x28/0x30/0x38 → this+0x50/0x58`。
  - `GetConstantBufSize(kernel, NULL)` → `constBufSize`；`GetStructBufSize(kernel, para)` → `structBufSize`；`[this+0x2c] = 两者之和`；`[this+0x30] = kernel stackSize [k+0x54]`；若 `GridDimEn bit9`（printBuf）则 `[this+0x34] = [prep+0x64]`，返回 0。
- `sizeOnly==false`：
  - 若 `[this+0x30]`（stackSize）非 0：当 `[prep+0x60]==1` 时 `new MemoryImpl(device,true,true)` → `Alloc(stackSize, 5, 0, "NPU_KernelStack")`、memset 0、CacheEnd，取 `deviceVA`；否则用 `[prep+0x48]` 预分配栈 VA；存入 `[this+0x80]`（stack VA）。若 stackSize==0 用已有 `[this+0x80]`。
  - 调用 `IBCommand::PrepareKernel(x0=this+0x10, x1=kernel=[this+0x70], x2=para, x3=[prep+0x20](host 参数缓冲), x4=[prep+0x10](设备参数缓冲 VA), x5=&IBptr, w6=[prep+0x40], x7=stackVA, w9=[this+0x34], stack: w9, [prep+0x50], &this+0xa0(StaticKernelInfo*), &this+0xf8(StaticStructParamsInfo*&))`。
    - `IBptr` 初值来自 `[prep+0x18]`（IB 基址/游标）；返回后写回。
  - `[this+0x48]==1` 时再调 `PrepareFenceWrite`（附加 fence 写命令）。
  - 最后拷贝 `prep+0x18/0x8/0x20/0x10/0x50/0x58` 到 `this+0x18/0x20/0x38/0x40/0x88/0x90`。
- 卡片小结：**IB 总量/参数缓冲量在 sizeOnly 阶段算；真正写 IB 在 PrepareKernel；栈缓冲由 PrepareIB 分配并清零；参数缓冲（host+dev）由上层按 `[this+0x2c]` 大小分配后经 PreparePara 传入**。

### 4.2 `IBCommand::PrepareKernel`（0x96124）生成的 IB 格式

参数（寄存器）：`x0=this(IBCommand, 仅含基址等), x1=kernel, x2=KernelPara, x3=host param base, x4=device param VA, x5=&IBptr, w6=?, x7=stackVA, w9=?, [sp]=w9, [sp+8]=[prep+0x50], [sp+0x10]=&StaticKernelInfo*, [sp+0x18]=&StaticStructParamsInfo*&`。
写入顺序（`x26` 为 IB 基址，`w23` 为 32-bit 字游标，初值 16）：

**固定 16 字头**（每字 64 位：低 32 位命令码，高 32 位字段值）：

| 索引 | 低 32 位 | 高 32 位 | 说明 |
|---|---|---|---|
| 0 | `0x2` | `(gridId \| (interleave<<3))`（仅低 16 位扩散到 bit48） | 实际：`2 \| ((gridId \| interleave<<3)<<48)`；`gridId=[para+0x4c]`, `interleave=[para+0x50]` |
| 1 | `0x102` | `subGridId=[para+0x48]` | |
| 2 | `0x202` | 0 | |
| 3 | `0x302` | `resource=[k+0x3c]` | sreg/vreg/dsmem |
| 4 | `0x402` | `baseThdblkId[0]=[para+0x18]` | |
| 5 | `0x502` | `baseThdblkId[1]=[para+0x1c]` | |
| 6 | `0x602` | `baseThdblkId[2]=[para+0x20]` | |
| 7 | `0x702` | `dispatchDim[0]=[para+0x00]` | |
| 8 | `0x802` | `dispatchDim[1]=[para+0x04]` | |
| 9 | `0x902` | `dispatchDim[2]=[para+0x08]` | |
| 10 | `0xa02` | `thdblkDim[0] \| thdblkDim[1]<<12 \| thdblkDim[2]<<24` | 每维 12 位打包 |
| 11 | `0xb02` | `entryVA \| (entryVA>>32)<<...` 实际：低 32 位 = `[k+0x80]` 低 32 位 | 高 32 位放 entryVA 低 32 |
| 12 | `0xc02` | `(entryVA>>32 & 0xff) \| (blocks<<8)`（`blocks=[k+0x38]`） | entryVA 高 8 位 + 文本块数（128B 单位） |
| 13 | `0xd02` | `control=[k+0x44]` | |
| 14 | `0xe02` | `mode=[k+0x40]`（如 0x3f818） | |
| 15 | `0xf02` | `(stackVA >> 9)`（低 32 位） | 栈地址以 512B 为单位；stackVA 来自 PrepareIB |

**常量/参数区**：
- 若 `GetConstantBufSize()!=0`（mem 内核）：追加
  - 字16 = `0x1002 | (devParamVA低32 << 32)`
  - 字17 = `0x1102 | (devParamVA高32 << 32)`
  - **关键**：kernel 从 IB 头拿到参数缓冲设备地址；标量/指针直接位于缓冲内固定偏移；结构体参数则在缓冲里放结构体设备 VA。
- 若 inline 内核：头后直接按 §3.8 发每个参数的 1~2 个字（`0x1002`/`0x1102`/`0x1202` 等 + 值高 32）；u64 占 2 字；奇数槽位前插填充字。
- 参数按排序后的 `[k+0x70]` 顺序遍历；`params[]` 条目按声明顺序存放（`entry.data`）。

**维度/打印缓冲扩展字**（取决于 `GridDimEn=[k+0x48]`）：
对位 `b=0..8`，若置位则发 1 字：`low = (2 | (slotTracker<<8)) & 0xfffe`，`high =` 对应字段；`slotTracker` 从 0x10 起、每字 +1：
- b0→`gridDim[0]=[para+0x24]`；b1→`gridDim[1]=[para+0x28]`；b2→`gridDim[2]=[para+0x2c]`
- b3→`dispatchDim[0]=[para+0]`；b4→`dispatchDim[1]=[para+4]`；b5→`dispatchDim[2]=[para+8]`
- b6→`baseThdblkId[0]=[para+0x18]`；b7→`[para+0x1c]`；b8→`[para+0x20]`
- b9（`0x200`）：进入 PrintBuf 块（0x96818）：用 `[x29+0x68]`/`[x29+0x60]`（即入参堆栈的 arg8/arg9）写 `StaticKernelInfo+0x20` 等，并追加多字（stock 686 内核 GridDimEn bit9 从未置位，可忽略；自建内核建议保持 bit9=0）。
- stock `k_info.w1` 常见值：0/1/2/3/7（bit0..2 维度开关）→ 对应 0..3 个扩展字，且此时实际写入 `gridDim[0..2]` 字段。

**对齐填充**（0x9689c）：在结束字前把「头之外的字数」补到 4 字倍数：
- 设 `m = slotTracker - 0x10`（头后已发字数；dense slot 假设下即字数），填充数 `pad = (4 - (m & 3)) & 3`；每字 `low = (2 | ((slotTracker+i)<<8)) & 0xfffe`，high=0。IB 字游标相应推进。**注意**：填充数按 slotTracker（槽位）而非实际 `w23` 计算；stock/自建参数槽连续时二者一致。

**结束字**（0x96910）：`low = 3 | ((subGridId & 0xff) << 8)`，high=0；写到当前游标位置；IB 指针推进 `(索引+1)*8`。这就是 `(0x3 | subGridId<<8)` 的 `3` 结束指令。

**cache 块**（0x96930）：仅当 `.k_info w2` 使 `[k+0x51]!=0`（`w2 & 0x4c00` 非 0）。在结束字之后追加 4 个 64-bit 字（0x20 B），并 `IBptr += 0x20`：
- qword0 = `7 | (hi<<32)`，其中 `hi = 0x2214` 若 `(w2 & 0x4400)!=0`；否则 `hi=0x2010` 若 `(w2 & 0x800)==0`；否则 `hi=0`
- qword1 = `0x107`
- qword2 = `0x207`
- qword3 = `0x8`
（q0 的常量来自 libxnumd rodata：0x440f0 = `{0x107,0,0x207,0}`，高半字常量 0x2010/0x2214。）
- 该块与 `InsertCacheCmd`/`InsertStoreCacheCmd`/`InsertLoadCacheCmd`（0x96bac/0x96a58/0x96ab4）同族；对自建 ELF：若要缓存控制，可给 `.k_info w2` 相应位；否则 w2=0 即无块。

**返回**：`0` 成功；遇到 dtype>3 的参数 → 日志 `"error, unsupported args datatype \n"` @0x2aeed，返回 1。`StaticKernelInfo` 写出：`+0x18`=devParamVA（mem）、`+0x38`=stackVA、`+0x40`=textOffset、`+0x48`=textBlocks、`+0x50`=structCount、`+0x20`=arg9 等。

**IB 尺寸计算 `GetKernelIBSize`（0x95b80）**（仅用于分配）：
- `w8 = N==0 ? 0 : (constBufSize!=0 ? 2 : usedWords)`
- 加上维度位计数（内联 SIMD 计算：`popcount(GridDimEn & 0x17f)`，但按反汇编 bits: bit0、**bit1 被计两次**（v2 的 lane1 与 v2.s[2]=w9<<30 &1 都是 bit1）、bit2、bit3..6、bit8；bit7/9 未计入），再加 `[k+0x51]!=0 ? 21 : 17`（17=16 头+1 结束字；21=再+4 字 cache 块? 21-17=4 字=32 B，与 qword 块一致）
- 若 `w8` 为奇数：`w8 += 4`；最后 `w8 = (w8+3)&~3`；总字节 = `(w8 + base)*8`。
- 该公式只是**保守分配**（含对齐/padding 与上述 quirk）；真正写出的词数由 `PrepareKernel` 的游标决定（`16 + roundup4(头后字数) + 1 + (cache? 8 字:0)`；注意 cache 块在 `GetKernelIBSize` 中按 `+4 字`? 实测代码 base 21 vs 17 差 4 字=32B? 4 字*8=32B，但块是 0x20=32 B，对；即 4 个 64-bit 字——qword 是 64 位，qword0..3 共 4 字，与我上面「4 个 64-bit 字」一致，not 8 words）。**修正**：cache 块 = 4 个 64-bit 字（32 B），GetKernelIBSize 的 21-17=4 字正好对应。

### 4.3 执行时如何把入口/资源/网格写进命令（汇总）

- 入口：IB word11/12 携带 `[k+0x80]`（模块文本设备 VA + `.k_text` 偏移）及高字节、`blocks=[k+0x38]`（128B 块数）。
- 资源：word3 高 32 位 = `.k_abi w0`（sreg/vreg/dsmem）；word13/14 = control/mode；word15 = 栈设备 VA（以 512B 为单位，来自 `PrepareIB` 分配的 `"NPU_KernelStack"`，loader 里按 `.k_info w0` 取整 512）。
- 网格/线程块：word10 打包 thdblkDim；word4..6 = baseThdblkId；word7..9 = dispatchDim；`.k_info w1` 置位时把 gridDim/dispatchDim/baseThdblkId 作为扩展字随 IB 发（stock 常见 bit0..2 → gridDim[0..2]）。
- 参数：inline 直接 immediate 字；mem 经 word16/17 给出设备参数缓冲 VA，参数值/结构体重排写入该缓冲。
- 节点执行：`KernelNodeExecImpl::PrepareIB` 两次调用（sizeOnly 与写入）由上层 graph exec 驱动；`midaSubgraphInstantiate`/stream launch 负责 IB 缓冲的分配/提交（非本任务范围）。

---

## 5. D. 对「改 `.k_text` 字节 / 自制 ELF」的阻碍机制

**结论：没有**签名、SHA/CRC、build-id、节内容哈希、节内容与 `.k_*` 一致性校验、重定位检查、符号名检查。loader 只按节名/type 读取并拷贝字节。真正约束自建 ELF 的是 ABI 合同与少数错退路径：

| # | 机制/条件 | 代码位置 | 影响与对策 |
|---|---|---|---|
| 1 | ELF magic 至少 2 字节 `7f 45` | 0x97a0c | 否则 rc=8 |
| 2 | 节表（`e_shoff`, `e_shnum`）与 shstrtab 可读、节名 C 串合法 | 0x97a24–0x97c | 否则越界/异常；按普通 ELF64 构造即可 |
| 3 | **文本总字节必须非 0** | 0x947c4 / @0x2aedb | 否则 `module no kernel` rc=11 |
| 4 | **每个 `.k_text.<name>` 起始运行偏移 %128==0** | 0x93a44–0x93a80 / @0x40858 | 否则 rc=8。规则作用于拼接偏移：`.text` 必须长度 0、128 倍数，或放在所有 `.k_text.*` 之后 |
| 5 | `.text` 长度非 128 倍数只告警，但会破坏后续 `.k_text.*` 对齐 | 0x939?? / @0x29df5 | 建议 `.text` 长度=0 或 128 倍数 |
| 6 | 单内核对齐后大小 >8 MiB → blocks 字段=0（不报错但 IB word12 块数=0，可能执行异常） | 0x93a94 | 保持单内核 <8 MiB |
| 7 | 内核必须至少有 `.k_text.<name>`；否则 `GetFunction` 查不到（若只在 `.k_abi` 等节出现会建内核但 textOffset=0，执行会跳到文本区起始） | 0x93ac0 / 0x950dc | 每个内核都给 `.k_text`，且入口指令在节首 |
| 8 | 参数个数/大小：N=`.k_arg` 长度/2（奇数长度截断）；ParamsCheck 按 dtype 强制 size（dtype3 例外见 §3.3）；`type==2` 一律拒；参数数组至少 N 项（无边界检查） | 0x92db4 | 保证 `.k_arg` 与 `midaKernelParams[]` 一一对应；type 只用 0/1 |
| 9 | 寄存器配额：`warps=(thdblk[0]*thdblk[1]*thdblk[2])>>5`；`pu==1` 时 sreg*warps≤4096、vreg*warps≤1024；否则 ≤8192/≤2048 | 0x92db4 尾部 | 调小 sreg/vreg 或让 thdblk 乘积 <32 可绕过（但不推荐依赖） |
| 10 | dtype>3 在 ParamsCheck 只告警，但 `PrepareKernel` 报错返回 1（启动失败） | 0x96a08 | 只用 dtype 0..3 |
| 11 | mem/inline 混用：`GetConstantBufSize` 只看 `k_arg[0]` mode 决定是否发 word16/17；每参各自 mode 决定打包 | 0x92d6c / 0x964fc | 整核统一 mode |
| 12 | 结构体参数（type1）与 dtype3 绑定：type1 在 inline 下也按 u64 立即数编码（罕见）；mem 下结构体 16B 对齐 + 参数缓冲里放设备 VA | 0x96458–0x965c0 | 用 type1 时确保 `.k_arg` 对应项 dtype3、size 为结构体大小 |
| 13 | 位置相关代码：无重定位处理；文本区设备 VA 由 `MemoryImpl::Alloc` 决定，随分配变化 | 无重定位代码 | `.k_text` 必须 PIC；不要依赖 `e_entry`/链接地址/符号绝对地址 |
| 14 | 无符号表检查：`llvm.xmnpu.kernel.<name>.dsmem` 等符号不被 loader 读 | `ElfReader` 只解析节 | dsmem 由 `.k_abi w0` bits17..27 决定；符号仅工具用 |
| 15 | `.bss`/`.data` 不被加载（SHT_NOBITS 忽略） | 0x937b4 分发 | 不依赖静态变量初值；用栈/参数 |
| 16 | `k_arg[0]` 声明顺序第一项的 mode 决定 constBufSize 是否缓存（GetConstantBufSize）；若 N=0 则 constBufSize=0 | 0x92c64/0x92d6c | N=0 的 mem 内核退化成 inline 头（无 word16/17） |
| 17 | `.k_info`/`.k_abi` 大小不足会读越界；`.k_arg` 奇数长度静默少一参 | 0x93dd8/0x944a8/0x9415c | 固定 12B/偶数 |
| 18 | `.text` 与 `.k_text` 的**节表顺序**决定文本拼接顺序；`.symtab` 等的位置随意但通常 LLD 放后面 | 0x937b4 顺序遍历 | 自制 ELF 可只保留 `.text`(空或后置)+`.k_text.*`+`.k_abi.*`+`.k_info.*`+`.k_arg.*`（`.shstrtab` 必需） |
| 19 | `ElfReader` 对节表/shstrtab 无边界检查，坏值可导致越界读/崩溃 | 0x97a24–0x97c | 保证 `e_shoff+#sections*64`、`e_shstrndx`、各 `sh_offset+sh_size` 在输入缓冲内 |

**补充**：`midaModuleLoadData` 只把输入字节当「可读缓冲」，后续执行用 loader 内部分配的文本拷贝和设备内存，**不依赖原 ELF 缓冲存活**（但 Load 期间必须有效）。硬件/驱动侧是否还有对签名的检查？本任务范围内 libxnumd 没有；设备固件是否校验代码段（如 NPU 固件的 secure boot/region 权限）不在 libxnumd 可见范围，属未知（实测自建 copyKernel ELF 能跑通，说明至少该路径未在驱动/固件侧被拦截）。

---

## 6. 自建 ELF 最小模板要求（给 builder 的 checklist）

**必需（loader 角度）**
1. ELF64 LE 容器；`e_ident[0..1]=7f 45`；`e_shoff`、`e_shnum`、`e_shstrndx` 正确；节表 64B/项；`.shstrtab` 节包含所有节名并 NUL 结尾。`e_entry=0`、`e_machine=0x120`、`e_type=ET_EXEC` 等随意（建议保留以兼容工具）。
2. 每个内核 `K` 至少：
   - `.k_text.K`：SHT_PROGBITS；**运行偏移 128 对齐**；内容=机器码，入口在节首；建议补零到 128 倍数（loader 会按 128 对齐推进，但显式补齐更直观）。
   - `.k_abi.K`：SHT `0x70000030`，12 B：`w0=resource`（sreg 0..7 / vreg 8..16 / dsmem 17..27），`w1=control`，`w2=mode raw`（stock 0x18；loader 会改写为 `0x3f818`）。
   - `.k_info.K`：SHT `0x70000031`，12 B：`w0=stackSize raw`（loader 512 取整）；`w1=GridDimEn`（stock 0 或 7；bit0-2=gridDim[0..2] 等，bit9 保持 0）；`w2=KernelCacheInfo`（0 或 0x7/0x404 等）。
   - `.k_arg.K`：SHT `0x70000032`，`2*N` B；每项 u16 = `(mode<<12)|(dtype<<8)|slot_or_0`；`mode=0`（inline）时低字节=slot（u32 每 1 槽、u64 每 2 槽步进，stock 从 0 递增）；`mode=1` 时低字节=0（偏移由 dtype 顺序推导）。**dtype 要与内核读取参数的宽度一致。**
3. 文本拼接顺序：把 `.text`（若放）放在所有 `.k_text.*` **之后**，或保证其 `sh_size` 为 128 的倍数/0；所有 `.k_text.*` 在节表中的顺序决定入口偏移（第一个为 0，第二个为 align128(size1)，...）。
4. `.k_abi/.k_info/.k_arg` 的节表位置相对任意；但若同内核有多个同名 `.k_*` 节，后出现的覆盖字段（别重复）。
5. 输入缓冲在 `midaModuleLoadData` 返回前保持有效；`midaModuleLoadData` 的设备参数须为有效 device（`midaDeviceCreate` 后）。
6. 调用 `midaModuleGetFunction(&func, mod, "K")` 用与 `.k_text.K` 相同的名字；随后 `midaKernelNodeParams` 必须提供 N 项 `xparam{data,size,type}`，dtype/size/type 满足 §3.3，`thdblkDim`/`gridDim`/`dispatchDim` 等按 §4.2 需要填写（若 `.k_info w1` 对应位=1 则这些维度会进 IB）。
7. 内核代码必须 PIC（无重定位），入口在 `.k_text` 节首。

**可选/可省**
- `.rodata`（模块名；可不给，`midaModuleGetFunction` 不需要）；`.symtab/.strtab/.comment/.note/.bss` 全部不需要（loader 忽略；给工具链保留无妨）。
- 程序头（PT_LOAD 等）、`.text`、`.dynsym` 可全无。
- 目标节名可自定（如 `my.elf`），但内部节名必须是上述前缀+内核名。

**验证现有实例**：`notes/xmnpu-runner.md` 记录 `/tmp/lead_xmnpu_test/single_copyKernel.elf`（1552 B，含 `.text/.k_text.copyKernel/.k_abi/.k_info/.k_arg`+symtab 等）被 `midaModuleLoadData` 接受（rc=0），`midaModuleGetFunction("copyKernel")` rc=0，执行结果与 `elf07_copyKernel.elf` 逐字节一致（fnv64=daa42181fdb068bb）——与本笔记规则一致（`.k_text.copyKernel` 为 3×u64 inline slot0/2/4；`.k_abi` sreg=16,vreg=2,dsmem=0,control=0x2620,mode raw=0x18；`.k_info` stack=0,GridDimEn=0,cache=0x404；脚本仿真 rc=0、textTotal=256、blocks=2、IB 预测 29 字）。注意 runner 笔记里「只依赖内核 section 与符号表」的表述应更精确为「**不依赖符号表**，只依赖节名/节类型/节内容」。

**工具建议**：`tools/xmnpu_loader.py`（本次新增）按本笔记逐条仿真 `ModuleImpl::Load` + `GetConstantBufSize`/`GetStructBufSize`/`GetKernelIBSize`，对任意 `.mida`/自建 ELF 输出：python3 tools/xmnpu_loader.py <elf> [--json] → 每个内核的 textOffset/textSize/blocks、N、arg 解码（dtype/mode/slot 或 mem 偏移）、constBufSize/structBufSize（struct 按全 type0 假设）、预计 IB 字节数、以及 loader 错误/警告清单（可直接用于 builder 自检）。

---

## 7. 风险与未知点

1. **静态推断未经真机 IB dump 校核**：IB 头部字段语义（gridId/interleave/traversal 映射、word0 高半字布局、entryVA 高 8 位、blocks 编码、dims 扩展字段 bit6..8 的字段归属）来自反汇编逐条推导；已与 `notes/xnnl-reverse.md` §1.3 的 inline 编码实测一致，但 **word0 的 traversal 是否被使用**、`GetKernelIBSize` 中 bit1 被计两次的 quirk 需真机 IB 抓取验证。对「自制 ELF 跑起来」影响有限（这些由 UMD 生成，自建 ELF 只影响 `.k_info` 值和内核代码）。
2. **内核参数读取约定（ISA 侧）**：本笔记确认 UMD 侧如何打包（inline slot / mem buffer 布局 / 结构体设备 VA），但内核机器码如何从 slot/常量缓冲读参数由 ISA 与编译器 ABI 决定（例如 `copyKernel` 3×u64 inline slot 0/2/4 的二进制读法）。自制汇编需逆向/复用该约定，或用已验证的 stock 内核二进制修改（先验证改字节可行）。
3. **硬件事务/固件校验未知**：libxnumd 无签名校验；NPU 固件或内核驱动是否在启动/命令提交时校验代码段未可知。已有真机实验（自建 ELF 跑通）表明至少 raw kernel 路径未被拦截；更大/更多内核或不同 sreg/vreg 配置下是否触发固件限制未知。
4. **资源配额与 thdblk 依赖**：`ParamsCheck` 用 `thdblk` 乘积计算 warps；若自建内核在 `AddKernelNode` 之前未设置 thdblk 或设得很大，配额可能拒绝（需按 `.k_abi sreg/vreg` 反向调参，或设小 thdblk）。`pu` 字段（device+0x160）决定 4096/8192 阈值，O3 设备对应哪一档未实测（静态看由 device 初始化填写）。
5. **`.rodata` 模块名节**：结论「节内容即模块名」来自 Load 分支的反汇编（字符串 compare 用 module+0x98 前缀，随后把节内容赋给 module+0x08）；未在 stock 中找到实例验证。若需要模块名，可加 `.rodata.X` 内容 `"mymod.mida\0"`（含 NUL 的 sh_size）并测试。
6. **`.k_text` 128 对齐规则的精确触发**：`.text` 后接 `.k_text` 的非对齐报错路径已确认返回 8；但若节表顺序把 `.k_text.foo` 放在 `.text` 前（offset=0 对齐）则合法——stock 与 lead 的 `single_copyKernel.elf` 可能把 `.text` 放在 `.k_text` 前（其 `.text` 大小若为 128 倍数则无问题）。自建模板按 §6.3 放置即可。
7. **`.k_info`/`.k_abi` 读取大小**：`.k_info` size 9..11 也会读 w2（12 B 越界读 3 字节，可能读到下一节数据）；模板务必 12 B。`.k_abi` 无视 size 读 12 B。
8. **KernelImpl 字段偏移**：`+0x58` constBufSize、`+0x5c` structBufSize、`+0x60` cached、`+0x80` npuVA、`+0x88` hostVA、`+0x90` textOffset 等来自反汇编/PrintInfo；KernelImpl 真实 C++ 类型（stripped）不可见，重建 C 头时按这些偏移即可（`midaKernelNodeParams` 只把 `func` 当不透明指针）。
9. **节点的 `sharedMemBytes`/traversal 作用**：`sharedMemBytes` 在 `PrepareKernel` 中没有直接进 IB 头（可能经 PrintBuf/其他节点类型使用）；若自建内核需要 shared memory，需先用 stock 内核对比/真机验证。
10. **cache 块常量**（0x2010/0x2214/0x107/0x207/8）：来自 `PrepareKernel` 与 rodata 0x440f0 的直接常量；若 kernel `.k_info w2` 触发 `w2&0x4c00`，IB 末尾会多 32B 并带这些值；自建内核可用 w2=0 规避，或用 stock 值验证。

---

## 附：关键证据片段（摘自 `artifacts/xmnpu/xnumd_loader_disasm.txt`）

- `ElfReader::Load` magic 检查：`0x97a0c ldrb w8,[x1]; 0x97a10 cmp w8,#0x7f; 0x97a18 ldrb w8,[x1,#1]; 0x97a1c cmp w8,#0x45`；随后 `0x97a24 ldrh w8,[x1,#0x3c]`（e_shnum）、`0x97a44 ldr x8,[x19,#0x28]`（e_shoff）、`0x97a54 memcpy`。
- `.k_text.` 对齐与字段写入：`0x93a44 ldr w8,[sp,#0x3c]; 0x93a48 ands w24,w8,#0x7f; 0x93a4c b.eq 0x93a88`；对齐路径 `0x93a88 ldr w8,[x23,#0x10]; 0x93a8c add w22,w8,#0x7f; 0x93a90 and w20,w22,#0xffffff80; 0x93a94 cmp w20,#0x800000`；`0x93ae4 str w22,[x8,#0x90]`（textOffset），`0x93ae8 str w9,[x8,#0x30]`（textSize），`0x93b08 add w22,w20,w22`（offset+=aligned）。
- `.k_abi.` 存储：`0x93eec stp w10,w8,[x9,#0x40]`（`[k+0x40]=(w2&0xfff807ff)|0x3f800`, `[k+0x44]=w1`），`0x93e?? str w0,[k+0x3c]`。
- `.k_info.` 存储：`0x944a8 add w10,w10,#0x1ff; and w10,w10,#~0x1ff; str w10,[x9,#0x54]`（栈），`ldr w8,[data+4]; str w8,[x9,#0x48]`（GridDimEn）；`0x944e4` 起 `w2` 处理 `[k+0x4c]/[k+0x50]/[k+0x51]`。
- `ParamsCheck` dtype3 大小例外：`0x92e??` `cmp w25,#8; ... ldr w8,[x8,#0xc]; cbz w8`（type==0 且 size!=8 拒）；`0x92f20 cmp w25,#2; b.eq 0x92f88`。
- `GetKernelIBSize`：`0x95bb0 bl GetConstantBufSize`、`0x95bbc cmp w0,#0; csel w8,w8,#2,eq`；`0x95c3c–0x95c60` 对齐与 `*8`。
- `PrepareKernel` 头字写入：`0x961a8 ldr x26,[x26]`（IB 基址）；`0x961bc stp x10,x8,[x26,#8]`（word1/2）；`0x961c8 str x9,[x26]`（word0）；`0x961d4`–`0x96244`（word3..12）；`0x96254/0x9625c`（StaticKernelInfo+0x40/0x48）；`0x962ac–0x962cc`（word16/17 + devParamVA 低/高）；`0x962d4`（inline w25=0x10）；`0x963fc ldrh w27,[x19,x22,lsl #1]`（raw）；`0x96400 ubfx w8,w27,#8,#4`（dtype）；`0x96458–0x964e0`（dtype3 struct/mem）；`0x9656c–0x965b8`（mem 写 8B/struct）；`0x965c4–0x96670`（inline dtype3 两字 + 填充）；`0x96678–0x96898`（dims 扩展 + PrintBuf）；`0x9689c–0x96908`（4 字对齐填充）；`0x96910–0x9692c`（结束字 `3|(subGridId<<8)` + IBptr 推进）；`0x96930–0x96988`（cache 4 字块）。
- `PrepareIB`：`0x690d4 bl GetKernelIBSize`、`0x69118 bl GetConstantBufSize(kernel,NULL)`、`0x69134 bl GetStructBufSize`、`0x69170 new MemoryImpl`、`0x691ac bl MemoryImpl::Alloc(...,"NPU_KernelStack")`、`0x69234 bl PrepareKernel`。

（完）
