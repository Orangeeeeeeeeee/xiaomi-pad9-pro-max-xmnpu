# xmnpu tile / block / traversal / 共享内存 / 缓存 配置笔记（kc-tiler 工作稿）

更新时间：2026-12-17 14:45（tree=tree-ac58dd6671a9e29b，任务 kc-tiler-mem；最终交付将合并到 `notes/xmnpu-isa-tile-smem.md`）

设备：`adb -s 192.168.233.158:5555`，runner `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_elf_run`，
锁 `/data/local/tmp/fsr4_npu/.devlock`（flock -x 0），自建内核每个 `timeout 12`。
设备实验 harness：`/tmp/kc-tiler/tile/harness.py`（push + flock 运行 + pullout，`out/` 下保留产物）。
测试后须恢复 CPU 440MHz 与 GPU top 238740000（见 §5 待办）。

---

## 1. 已确认：tile（TMA/块搬运）工作配方（DemoAddKernel，elf22）

DemoAddKernel（112 words，`.k_arg` = 3×8B inline(TMA desc, slot 0/2/4) + 3×u32 inline(6/7/8)，
`.k_abi` sreg=32 vreg=3 dsmem=128KB，`.k_info` word2=7）在真机以
`--arg tma:A:3:0:512x1 --arg tma:B:3:1:512x1 --arg tma:C:3:2:512x1 --arg u32:0 ×3 --dispatch 1 --block 512 --shared 0x20000 --traversal 0`
运行输出 C == A+B（逐 bit PASS，selftest_demoadd 与我自己用通用 --buf/--arg 跑的都通过）。

### 1.1 一条 2KB tile 拷贝的最小可用子序列（已真机验证）

把 DemoAdd 的向量加法指令（w62 `602/01`）NOP 掉后，C == A 完全相等（2048 B）：
**这是一个 4 指令的 2KB TMA 块拷贝内核**（load desc0→vreg1, sync, store vreg1→desc2, sync）。
- w57 `a00/00 reg=1 low=0x04100000`：tile load（A 的 TMA 描述符槽 0x800+0，写入 vreg1）。
- w61 `d60/01 b5l=4 low=0x7000`：load 后的同步（**缺则未验证**；b5l=4 出现在每 tile load 之后）。
- w65 `a20/00 reg=1 low=0x04100000`：tile store（写 C 的描述符槽）。
- w66 `d60/01 b5l=7 low=0x7000`：store 侧/循环边界同步。
- 描述符槽由成对 `c00` 设置（w14/w15, w36/w37, w74/w75）：
  - `c00/50 reg=0x10 low=0x800+slot`（slot=0/2/4，与 [arg0, arg1, arg2] 的 inline 8B 槽对应）
  - `c00/20 reg=k low=0x20800+slot`（k=0,1,2 对应 3 个描述符的“另一个引用槽”）
  - 推论：`0x800+slot` 是 inline 参数寄存器/描述符区的槽地址；`0x20800+slot` 是 kernel 侧 TMA 描述符表（同 slot 索引）的槽。二者成对出现（先 /50 后 /20）。
- 用法约束：`--shared` 需给 0x20000（DemoAdd/runner 默认）；`--traversal 0` 用于 DemoAdd；`--block 512`（xnnl 原值）。
- 吞吐实测（`--iters N` 的 Launch+StreamSync 平均）：见 §4。

### 1.2 已验证的否定结果
- **单个 a20 的 low16=0x2000 不合法**：备份 a00/a20 的 low16 从 0 改成 0x2000 时 `StreamSync=14`（运行异常，非死机，2.2ms 返回），说明 a00/a20 的 low16 不是可自由偏移的 dsmem 字节地址（至少不能脱离配套配置单独改）。
- **改变 TMA 描述符 W/R 不改变搬运量**：把 3 个描述符改为 W=1024,R=1（4KB 缓冲）后，launch OK，但只写了前 2048 B（C[0:2048]=A[0:2048]，后 2048 B 垃圾；changed 4088/4096）。⇒ 搬运量 2KB 由 **kernel 侧配置**（或 TMA tile 上限）固定，不由描述符 W 缩放。
- **`movi_v` 只写 tile 第一个元素（4B）**：P3 把 `702/02 r1=0xABABABAB`，A 全 0x55、B 全 0x55、输出 C 仅前 4B=ABABABAB，其余 2044B 非 0x55（且非法）。⇒ `702/02` 写 vreg 是标量/单元素语义（vreg 是 32-bit 标量？或 tile 首元素），不是 tile 广播。
- **0x800/0x820 不经 dsmem**：VMEM 地址来自 sreg 的值（全局 VA），不是 dsmem 偏移；未发现 VMEM 直接访问 dsmem 的证据（见 notes/xmnpu-isa-vmem-alu.md §6）。
- `/proc`、`su` 等不可用；读设备输出须用 `--out-file NAME:file`（在 runner cwd 生成）+ `adb exec-out su -c cat`。

---

## 2. 指令字段（静态统计 + 真机交叉）

### 2.1 a00 / a20（TMA tile load / store 到 vreg）
- `b4` = dtype 类，与 `low>>24 (b3)` 严格配对：
  | b4 | b3 | 元素字节 | 语料次数（a00） |
  |---|---|---|---|
  | 0x00 | 0x04 | 4 (f32) | 1701（b2=0x10） |
  | 0x50 | 0x02 | 2 (f16) | 1442 |
  | 0x30 | 0x01 | 1 (u8/i8) | 少量 |
  | 0x10 | 0x08 | 8 | 111 |
  | 0x20 | 0x10 | 16 | 104 |
- `b2` 常见 0x10（也有 0x00/0x02/0x01）；`b5l` 常见 0（另有 0xf/1/2）；`reg` = vreg 号（0..0x1f）。
- `low[15:0]`：合法值多为 0x0000/0x2000/0x4000/0x8000/0x1000/0x9000 等（步长 0x1000，疑似 tile 槽或 dsmem 行号/区段）；unary 中 low16 与 tile 序号线性相关（0,0x2000..0x8000）但 **不随 dtype 减半**（f16 的 a00 low16 与 f32 相同），故它不像纯字节偏移（更像描述符内 tile 行地址，待证实）。
- 常与 `702/02 rX=移位/步长`、`602/14 rX low=(rX<<12)|0x100`、`602/33 r0 low=0x1100` 等配置指令配对出现。
- `702/02 reg=1 low=2`（f32）/`=1`（f16）：疑似元素宽度码或 log2；`702/02 reg=k` 在 unary 中为 0x800 步进（tile 字节偏移），在 DemoAdd 为 0x2000/0x4000。

### 2.2 c00（TMA/共享侧地址/描述符槽生成）
- 语料 16175 次：b4=0x20(9384)、0x50(3700)、0x30(2974)。
- 配对规律（多个内核一致）：对每个 8B inline 参数槽 s（0,2,4…相邻参数槽步长 2）：
  - `c00/50 reg=Rs low=0x800+s`（Rs 为该 kernel 固定的 sreg 号，如 unary=12、DemoAdd=16、其它内核可为 14/10/6…）
  - `c00/20 reg=k low=0x20800+s`（k=0,1,2… 对应第几个描述符）
  - unary（2 描述符）：s=0,2 → (r12,0x800)/(r0,0x20800) 和 (r12,0x802)/(r1,0x20802)。
  - DemoAdd（3 描述符）：同上 s=0,2,4，r10/0x20800,0x802,0x804。
  - 成交叉验证：`elf59_pool2D_specialcase_c32x_k16`（2 个 TMA 描述符 8B + 1 个 4B）：low 正好 {0x800,0x802}，无 c00/20 配对缺失项。
- 推论：`c00/50` = 把 inline 参数槽 `0x800+s` 的 8B（TMA 描述符指针/描述符本身）载入 sreg Rs；`c00/20` = 为 vreg k 绑定/读取描述符表槽 `0x20800+s`。具体哪个是读还是设置，静态无法区分（真机需要单条 NOP 差分：NOP 掉 c00/50 或 c00/20 看 launch 是否仍正确/报错）。
- 其它 c00 小 low 规律见 `notes/xmnpu-isa-vmem-alu.md` 与 `artifacts/xmnpu/tile/` 探针记录。

### 2.3 602 / 700 / 702 相关
- `602/33 reg=0 low=0x1100`（DemoAdd w56，unary w36）：配置 tile load 通道（与 r1 的宽度码配套）。
- `602/14 reg=r low=(r<<12)|0x100`：tile 配置（每 tile 一条，r=2..8 等）。
- `602/01 reg=1 low=0x2101`：DemoAdd 中 v1+=v2 的向量加法（对 512 f32 全 tile，一条指令 = 2048B 运算）；NOP 掉后 C==A（证明其为加法）。
- `700/10 reg=0 low=8`：kernel 入口配置（copyKernel=0x08, rotate=0x0c, gather=0x04, unary=0x08, DemoAdd=0x0c），语义未解（疑为 grid/block/dsmem/参数数配置）。
- `710`：语料 0 次；`700` 出现于多数内核（b4=0x10 为主 738 次）。

### 2.4 d60（同步/屏障）观察
- `d60/01 low=0 b5l=1`：VMEM load→use→store 之间必须（kc-isa2 已验证）。
- DemoAdd/unary 中 `d60/01 b5l=4 low=0x7000`（tile load 后）、`d60/01 b5l=7 low=0x7000`、`d60/02 b5l=3`（循环尾）出现——证明 TMA tile load/store 与向量运算之间有同步点；具体哪个 b5l 管哪段未做删指令差分。
- `d60/00 low=0 b5l=3` 出现在 epilogue 尾。

---

## 3. block / traversal / grid / dispatch 配置（`xnode` 与 runner）

- xnode 字段（`midaGraphAddKernelNode`/runner）：`dispatchDim[3]`、`thdblkDim[3]`、`baseThdblkId[3]`、`gridDim[3]`、`sharedMemBytes`、`subGridId`、`gridId`、`interleave`、`traversal`。
- runner 选项：`--dispatch N[,N2,N3]`、`--block N[,N2,N3]`、`--grid N[,N2,N3]`、`--shared BYTES`、`--interleave N`、`--traversal N`、`--iters N`、`--mem-flag N`、`--tma-tflags N`。
- `.k_info word1 GridDimEn`：bits0..2 GridDimEn[3]，bits3..5 DispatchDimEn[3]，bits6..8 BaseThdblkIdEn[3]，bit9 PrintBufEn —— 即每个 kernel 声明自己启用哪些维度的 grid/dispatch 配置。DemoAdd word1=0x2620、copyKernel word1=0x2620? （以实际解码为准，`make_abi/make_info` 默认 word2=0x404）。
- 现有证据（静态）：DemoAdd 用 block=512、traversal=0、dispatch=1；copyKernel 用 block=128、traversal=1、dispatch=1；DequantAdd 用 block=128、traversal=1；xnnl 的 unary/其它内核一般 dispatch 数量是多少所需从 xnnl 调用记录确认。
- 多 block 并行：**尚未验证**（本会话将测 dispatch>1 / block≠512 对搬运量与输出的影响，见 §4）。
- 共享内存：`.k_abi.resource.dsmem`（11 位，单位 128B）→ 每 kernel 的 DSMEM 字节数（DemoAdd/unary=128KB=0x20000；copyKernel=0）；runner 固定 `sharedMemBytes=0x20000`；`.bss` 符号 `llvm.xmnpu.kernel.<name>.dsmem` 给出每 kernel 的 DSMEM 基址与大小（按 512B 对齐，部分原模块按 0x80/0x44）。
- `.k_arg` 模式：mode 0 = inline（IB 立即数放进参数寄存器，8B 参数占 2 槽）；mode 1 = mem（连续参数内存；struct type==1 复制到单独区域，参数保存偏移）。参数个数/大小须与 libxnumd `ParamsCheck` 一致。
  - padFloat/padHalf `.k_arg` 为 mode 1：2×8B + 12×4B；unary 为 mode 0：2×8B(slot 0/2) + 2×4B(slot 4/5)；DemoAdd 为 mode 0：3×8B + 3×4B。
- **L2B**：xnnl 层 `l2bMaxSize`（64KB 对齐）是图/子图层面的 L2B 分配；mida 有独立 `AddL2bAlloc/Read/Write/FreeNode`（显式 scratchpad DMA 节点，未在本项目真机验证）；内核 `.k_info word2 KernelCacheInfo` 的 bit0=tma_ld_en、bit1=tma_st_en、bits2..9 load cache flags（ldkp_*）、bits10..16 store cache flags（stkp_*）→ 是**每内核缓存/装载策略**，`.k_info` 缺失时按 0。`InsertCache[0]=(word2&0x4c)!=0`、`[1]=(word2&0x4c00)!=0`。DemoAdd/unary word2=7（tma_ld/st_en=1 + ld cache 位）。
- **共享内存/L2B 已确认的否定/限制结论**：xnnl 层扫 `XNNLFG_L2B` 64K–2M 无收益（notes/o3-npu-perf-*.md）；内核层 DSMEM 大小由 `.k_abi.resource.dsmem` 固定，运行时 `sharedMemBytes` 固定 0x20000；尚未找到从 DSMEM 直接读取到 sreg/vreg 的指令（800/820 是 VA 访存，c00/a00/a20 是 TMA 描述符通路）。

---

## 4. 待测/进行中实验（2026-12-17 下午）
1. DemoAdd P1 拷贝内核 `--iters` 吞吐（2KB/launch vs 标量 copyKernel 65KB/14ms）。
2. `--block` 128/256/1024 对 tile 搬运量的影响（是否 tile = blockDim×elem）。
3. `--dispatch` 2/8 多 block 并行：输出是否按 block 递增/重复（判定多 block 是否能处理大缓冲）。
4. VMEM `800/20`（16B 元素，b4=0x20 low=0x100008xx s6=16）拷贝配方是否可用（concatFloat_TMA_block_2 用 `800/20`+`702/04`，静态线索）。
5. 16B/f16 向量 copyKernel 与标量吞吐对比。
6. 设备时钟恢复（440MHz / GPU top 238740000）确认。

## 5. 交付物状态
- `notes/xmnpu-isa-tile-smem.md`：待写（汇总本笔记 + 最终实验数据）。
- `tools/xmnpu_kernels_tile.py`：待写（自建 tile 拷贝/填充内核生成）。
- `artifacts/xmnpu/tile/`：探针 ELF/输出。
- 探针脚本：`/tmp/kc-tiler/tile/harness.py`、`patch.py`（将复制到 artifacts）。

---

## 6. 交付状态（2026-12-17 15:15，已完成）
- **最终交付笔记**：`notes/xmnpu-isa-tile-smem.md`（含字段统计、布局公式、同步规则、可用/不可用配方、吞吐、未决项）。
- **工具**：`tools/xmnpu_kernels_tile.py`（DemoAdd 模板差分内核生成器）+ `tools/xmnpu_kernels_tile_test.py`（真机自测，`--bench`）。
- **产物**：`artifacts/xmnpu/tile/`（`elfs/` 14 个自建内核、`results/selftest.json` 14/14 PASS、`validate_ops.json`、`probes/`、`README.md`）。
- 关键补充：f16/u8 向量 ALU 已验证（f32/f16：add/mul/min/max/copy；u8：add/min/max/copy，u8 mul 异常输出 0）；
  stock unary 8-tile 路径 16KB/0.971ms = 16.9MB/s；`--dispatch>1`/`--block>512`/描述符 W/R 不扩展搬运量（单 tile = kernel 侧固定）；
  NOP 掉 unary 的 `702/0a` 会数据错位，不能当 copy；时钟未改动（核对当前状态：xres / 417792 / 2899200 / 440000000 / 238740000 均在）。

---

## 附：2026-12-17 15:55 更新（kc-multiblock）

多 block / 大缓冲问题已解决：TMA 描述符显式字段 P1={W,R,1}、P2={W,R,1,1}、P3={W,1,1,1}
（P3[1] 必须=1）+ `dispatchDim[0]=R`，R=16..8192 逐字节正确，8MB 稳态 1.65ms（~15.3GB/s）。
u8 mul（`602/0e`）与 f32/f16/u8 sub 编码也已补齐。详见 `notes/xmnpu-multiblock.md`；
自测 `tools/xmnpu_kernels_tile_test.py`（18/18）与 `tools/xmnpu_multiblock_test.py`（17/17）。
