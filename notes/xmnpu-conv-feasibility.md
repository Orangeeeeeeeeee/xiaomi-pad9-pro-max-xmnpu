# 玄戒 O3 卷积路线可行性：stock convSplitHW 参数 ABI + 自研 tile 软件卷积

状态：中间结论（静态逆向，未上真机）。作者：subagent kc-conv / 任务 kc-conv-soft（父 kc-kernel-compiler，tree-ac58dd6671a9e29b）。
范围：只用工作区文件与 ROM 反汇编产物（`rom/vendor_root/lib64/libxnnl.so`、`artifacts/xnnl/disasm/*`、`artifacts/mac-analysis/kernels/elf18_convSplitHW.elf`、`tools/xmnpu_decode.py`、`tools/kernel_abi.py`、既有 notes）。未改他人文件。
置信度标记：**[实测/硬证据]** = 设备行为或反汇编/字节级直接读出的常量与结构；**[高]** = 多条独立证据吻合的推断；**[中]** = 有依据但缺一环；**[待证]** = 假设，需真机或更多反汇编。

---

## 0. 结论摘要

1. **路线 1（stock conv kernel）**：设备侧已验证可用（`notes/xnnl-conv-abi.md`：fp16/int8、1x1/3x3、k2s2 等全部 bit-exact）。本次静态工作把 conv kernel node 的 **20 个参数结构**基本钉死：
   - host 侧（`xnnlConvCreateGraph` → 普通 conv 路径 `sub_588fc8`）打包 **20 个 xparam 条目**（每条 16 B：`void* data` + `u64 meta = (size, type)`）：
     **5 个 TMA 描述符结构体**（64 / 64 / 64 / 56 / 64 B，type=1） + **15 个 u32 标量**（4 B，type=0）。
   - kernel ABI（`elf18_convSplitHW.elf`，kernel `convSplitHW`）：20 个参数 = **5×u64 + 15×u32，全部 mode=1（mem 参数，slot 0）**；`sreg=44 / vreg=3 / dsmem=128`；text 416 words；TMA ld/st 均开启；grid flags `0/0/0x7`。
   - 反汇编 `convSplitHW`：**它不是向量 ALU 内核**——无 `a00/a20` TMA 指令、无 VMEM load/store、无 602/600 算术；全部计算由固定功能算子完成（`c00/50` + `c00/20` 绑定 5 个 TMA 描述符上下文、`OP4C`/`OP50`/`OP51`、`f00/f10`、`e00/e10`、`d4c` 分支 + 标量 `d00` 循环）。这解释了 20 参数里为什么只有 5 个"描述符"大结构 + 15 个标量配置。
   - 15 个 u32 的来源（ctx 字段 / 栈局部）已逐条映射，但**每个字段的语义名尚未全部确证**（见 §2.4 表）；5 个 TMA 结构体的角色（in/weight/out/tile 等）为 [中] 置信度。
   - 权重/偏置/scale 重排：`xnnlConvGetDataReorderSize@0x58a300`、`xnnlConvDataReorder@0x58a6a8` 产出的 weight blob 为**不透明布局**（实测大小表见 §2.5），本次**未**解出其内部排布；SDP 数据布局已有实测（64 B 头 + per-chn 数组）。
2. **路线 2（自研软件卷积）**：纸面可行但受限明显，**不建议作为生产 conv 主力**：
   - 缺口：**无 FMA**（每条 MAC 需 mul+add 两条 602，2 ops/512 MAC-lanes）；**无 gather/im2col、无跨 lane shuffle/reduce**；运行期标量只有 slot6/7；VMEM 只支持线性 + 固定 stride；int8→f32/s32 的 widening 与 f16→f32 转换缺失；TMA 一条 load/store 是 512-lane 满 tile。
   - 可行映射：**输出通道放在 512 lanes 上（OC ≤ 512）**，输入 x 通过广播（① TMA 零 stride 读出同值到 512 lanes —— **[待证]**；或 ② host 侧预展开/标量 slot 6/7 写入）乘上 host 预排好的 `[KH,KW,IC,OC]` 权重向量，`602` mul+add 累加；这样绕开"通道维规约"（跨 lane 规约不存在）。
   - 每 tap 代价：每 (kh,kw,ic) 约 1 次广播 load（或复用）+ 1 次权重 load（可跨空间 tile 复用）+ 2 条 ALU（mul+add）= 最低 2 ALU ops / 512 MAC；1x1 相当于 per-ic 的向量外积。
   - 最小可行子集（MVS）：f32 1x1/3x3 NHWC、OC≤512、output-channel-in-lanes、host 预排权重 + 输入广播（先探 TMA 零 stride）；padding 用预置零缓冲；bias 作累加器初值。**先做 §3.4 的 P0 探针（零 stride TMA / 指令吞吐 / OOB 行为）再决定投入**。
3. **判断**：生产路线继续走 **stock xnnl conv（路线 1）**；对 xnnl 不支持的形态（deconv、grouped、C/OC<16 等）当前用数学等价改写（分相 1x1、块对角权重等，见 `notes/xnnl-conv-abi.md` §6），路线 2 只适合研究/特殊融合/降级兜底。

---

## 1. 证据文件与工具

| 内容 | 路径 / 地址 |
|---|---|
| libxnnl 导出地址表 | `artifacts/xnnl/xnnl_exports_addr.txt`（`xnnlConvGetDataReorderSize 0x58a300` 816 B、`xnnlConvDataReorder 0x58a6a8` 4880 B、`xnnlConvCreateGraph 0x58ba2c` 1564 B） |
| conv 路径反汇编（objdump 风格） | `artifacts/xnnl/disasm/cr_conv_create.txt`、`cr_conv_plan.txt`（`0x587bf4`/`0x588950`/`0x588aec`/`0x588fc8`/`0x572f2c` 等）、`cr_conv_helpers.txt`、`conv_planner_0x58df00.txt`、`xnnlConvGetDataReorderSize.txt`、`xnnlConvDataReorder.txt` |
| xnumd 包装 | `artifacts/xnnl/disasm/kn_sub576df0.txt`、`kn_helper5765d8.txt`、`kn_helper5755d8.txt`、`kn_helper571e60.txt`、`xnumd_IBCommand_PrepareKernel.txt`、`xnumd_KernelPara_*.txt` |
| conv ELF | `artifacts/mac-analysis/kernels/elf18_convSplitHW.elf`（kernel 名 `convSplitHW`，`.k_text` 416 words = 3328 B） |
| 解码器 | `tools/xmnpu_decode.py`（已实跑）：本次解码输出 `/tmp/convsplithw_disasm.txt`；ABI 汇总 `artifacts/xnnl/kernel_abi_all.json`（65 项）、`tools/kernel_abi.py` |
| 既有 conv 结论（设备实测） | `notes/xnnl-conv-abi.md`、`notes/xnnl-reverse.md` §1.4/§3、`notes/xnnl-graph-api.md`、`notes/o3-npu-symbol-audit.md`、`notes/o3-npu-conv-fusion.md`、`notes/o3-npu-perf-apis.md`、`notes/o3-npu-v4-knobs.md` |
| 自研工具链能力 | `notes/xmnpu-toolchain-status.md`、`notes/xmnpu-compiler-architecture.md`、`notes/xmnpu-param-abi.md`、`notes/xmnpu-isa-quant.md`、`notes/xmnpu-isa-tile-smem.md`、`notes/xmnpu-isa-vmem-alu.md`、`notes/xmnpu-isa-draft.md`、`notes/xmnpu-runner.md`、`notes/xmnpu-tiler.md`、`notes/xmnpu-multiblock.md` |

> 注：`cr_conv_plan.txt` / `cr_conv_create.txt` 为 objdump 行（无 raw word），所以本文中的地址/常量均来自指令与 rodata 字节直读（已核对 `libxnnl.so` 段内容）。kernel 侧的行号/PC 来自 `/tmp/convsplithw_disasm.txt`。

---

## 2. 路线 1：stock convSplitHW 参数 ABI

### 2.1 主机调用链（xnnlConvCreateGraph @0x58ba2c）

- 入口写 context（栈上对象，含 `ctx+0x20=convDesc`、`ctx+0x28=inDesc`、`ctx+0x30=inDataVA`、…、`ctx+0xa0` 内核名等）后分派：
  - **normal conv**（`conv.cpp`）：`sub_587bf4`（参数校验/规划，失败跳 `0x58be68`） → `sub_588950`（调 `0x586910` 两次，计算/校验 split 相关尺寸） → `sub_588fc8`（**构建 kernel node 参数并提交**，失败跳 `0x58be68`）。
  - **depthwise**（`group>=2 && group==inDesc[+0xc]`，`dwconv.cpp`）：`sub_58caa0`（paramCheck） → `sub_58d13c`（policyFuncOptimal） → `sub_58e4b8`（createGraphOptimal；`stride==1 && C<0x81` → `dwConvOptiK1x1C128`，C 大 → `C256`，`stride!=1` → `Stride2`，否则 `dwConvGeneral`；内核名设置于 `0x586580`，`ctx+0xa0`）。
- `sub_588fc8` 内部顺序（普通 conv）：
  1. 从 `ctx+0x20` 取 `convDesc`，把 `[convDesc+0x10]` 两个 u32 取负写 `ctx+0xf8/+0xfc`，`[convDesc+0x18]` 写 `ctx+0x100/+0x104`；虚表调用。
  2. 多分支决定 SDP/epilogue 模式（`w20` 枚举 0..7、`sp+0x2c` 等）。
  3. 调 `sub_588aec` 多次（内部调 `sub_576df0` = wrapper+0x128 的 xnumd TMA 参数封装，对应 `MIBoxTmaLsArgsInit/Update`）生成 5 个 TMA 描述符结构体（写入栈局部 `sp+0x2e0/0x2f0/0x300/0x244/0x260/0x2a0` 区）。
  4. 调 `sub_572f2c` 三次（成功一次；失败重调并打点）——产出 20 参数中的标量配置（输出写到 `sp+0x4c..0x64/0x210..0x2a0` 等局部）。
  5. 调 `sub_56dc14`（返回全局 wrapper 单例，`0x848c58`）→ `sub_5765d8`（wrapper+0x120，按内核名取函数句柄；名字为 `ctx+0xa1` 的内联串或 `ctx+0xb0` 指针，由 `ctx+0xa0` 标志选择；失败走 `conv.cpp:0x3d9` 日志）→ 句柄非空检查（空则 `conv.cpp:0x409 "kernel == nullptr"`）→ `sub_5755d8`（wrapper+0x20 = `midaSubgraphAddKernelNode`，参数 `(wrapper, &out, sub=ctx+0x10, 0, &nodeParams)`）→ `sub_5762b8`（栅栏/barrier 节点）。
- 日志串佐证：`conv.cpp`、`dwconv.cpp`、`kernel name : %s`、`convDesc, kernelSize:%d group:%d`、SDP 相关 `sdp complex mode`/`sdpDequant: ...`/`sdp simple mode, use EW cast`/`SDPDataLength: %d`。
- 说明：`xnnlConvCreateGraph` 的 "12 参数" 是 API 层签名（见 `xnnl-conv-abi.md` §2）；本节的 "20 参数" 是 `convSplitHW` 的 kernel 参数，不要混淆。

### 2.2 kernel node 的 20 个 xparam（host 打包实测）

`sub_588fc8` 在栈上构建 node 参数结构（`x25 = sp+0x70`），xparam 数组从 `[x25+0x60]` 起，**20 条 × 16 B**，每条 `{void* data; u64 meta}`，meta 低 32 位 = size、高 32 位 = type。meta 常量从 libxnnl rodata 直接读出（[硬证据]）：
- `0x45aa0` = `(64, 1)`（字节 `40 00 00 00 01 00 00 00`）
- `0x45ab8` = `(56, 1)`（`38 00 00 00 01 00 00 00`）
- `0x45bd8` = `(4, 0)`（`04 00 00 00 00 00 00 00`）

| xparam 序号 | 类型 / size | data 指针（host 来源） | 备注 |
|---|---|---|---|
| e0 | struct, 64 B (type 1) | `x29-0x60`（栈局部，TMA 结构） | [高] TMA 描述符之一 |
| e1 | struct, 64 B (type 1) | 先 `x29-0xc0`，随后 `0x589d44` 改写为 `[ctx+0xd0]` | TMA 描述符之一 |
| e2 | struct, 64 B (type 1) | `sp+0x300` | TMA 描述符之一 |
| e3 | struct, 56 B (type 1) | `sp+0x260` | **56 B** 结构（与其余 64 B 不同，疑为 TMA-LS/小描述符） |
| e4 | struct, 64 B (type 1) | `sp+0x2a0` | TMA 描述符之一 |
| e5 | u32 (type 0) | `sp+0x64`（= `[ctx+0x120]`，由 `ldp w9,w10,[ctx+0x120]; stp w10,w9,[sp+0x60]`） | 标量 |
| e6 | u32 | `sp+0x60`（= `[ctx+0x124]`） | 标量 |
| e7 | u32 | `sp+0x5c` | 标量 |
| e8 | u32 | `ctx+0x110` | 标量 |
| e9 | u32 | `ctx+0x114` | 标量 |
| e10 | u32 | `x24 = ctx+0xe8`（`0x589288 mov x24,x19` + `ldr d0,[x24,#0xe8]!`） | 与 e11 成对，疑为某个 2D 尺寸 |
| e11 | u32 | `ctx+0xec`（`x24+4`） | 标量 |
| e12 | u32 | `x23`（序言 `mov x23,x0`，函数内未见重定义 → 若 x0=ctx，则指向 ctx 起始；**待复核**） | 疑点：可能 kernel 不读该参数，或我对 e12 的条目序有偏 |
| e13 | u32 | `ctx+0xfc`（由 `convDesc+0x10` 取负写入） | 标量 |
| e14 | u32 | `ctx+0x100`（由 `convDesc+0x18` 写入） | 标量 |
| e15 | u32 | `ctx+0x104`（同上） | 标量 |
| e16 | u32 | `sp+0x58`（来自 `ctx+0x98` 字节 与 `w11`，`stp w9,w11,[sp,#0x58]`） | 标量 |
| e17 | u32 | `sp+0x54` | 标量 |
| e18 | u32 | `sp+0x50`（`stp w20,w9,[sp,#0x50]`：`w20` 为 SDP/dtype 枚举、`w9`） | 标量 |
| e19 | u32 | `sp+0x4c`（`stp w10,w9,[sp,#0x2c]` 后 `str w10,[sp,#0x4c]`） | 标量 |

node 参数结构里的其他已见字段（同一结构）：`[x25+0x00] = [ctx+0xd0]`；`[x25+0x30] = 0`、`[x25+0x38] = 函数句柄`（`sub_5765d8` 写回的 `[sp+0x68]`）；`[x25+0x48..0x58] = q0`（rodata `0x452a0`：两 u64 `{0,1}` / u32 `{0,0,1,0}`，疑为 dispatch/dims 配置）；`[x25+0x60..0x1a0]` 为上述 20 条 xparam。注意 `sub_588fc8` 内有**两套**构建/提交序列（两处 `bl sub_572f2c`、两处 `bl sub_5765d8`、两处 `bl 0x5755d8`），上面是最终成功路径的那套。
> 复核建议：`0x589d44` 改写 e1 指针、`0x589c74` 存 `x23` 两点值得用更细的寄存器定义链/或直接真机 raw-node 探针确认。

### 2.3 convSplitHW 的 kernel ABI 与内核反汇编证据

**ABI（`elf18_convSplitHW.elf`，`tools/kernel_abi.py` / `kernel_abi_all.json`，[硬证据]）**
- 参数 20：`arg0..4 = u64`，`arg5..19 = u32`，**全部 mode=1、slot=0**（`.k_arg` 原始值：5×`0x1300` + 15×`0x1200`；bits[7:0]=slot、[11:8]=dtype（3=8B/2=4B）、[15:12]=mode（1=mem））。
- 资源：`sreg=44`、`vreg=3`、`dsmem=128`、stack=0；grid flags `0/0/0x7`；**TMA ld/st = 1/1**（`kernel_abi` 中 5 个关键字参数中前 5 项为 mem 指针/值，与 host 侧 5 个 TMA 结构体 + 15 标量一一对应）。
- `.k_text` = 416 words（`/tmp/convsplithw_disasm.txt`）。op 家族直方图：`d20/01`(98)、`d4c/02`(36)、`702/02`(32)、`d20/00`(26)、`702/04`(25)、`c00/20`(17)、`d00/13`(17)、`702/01`(15)、`512/00`(15)、`d60/02`(13)、`d40/00`(12)、`d00/20`(11)、`d00/23`(9)、`d54/02`(9)、`d00/21`(8)、`d00/15`(8)、`c00/50`(7)、`502/00`(7)、`d60/00`(7)、`d00/17`(6)、`c00/30`(5)、`d00/06`(4)、`d00/00`(4)、`d00/11`(4)、`f00/00`(3)、`d00/24`(3)、`d32/05`(2)、`e00/01`(2)、`700/10`(1)、`602/30`(1)、`4c2/00`(1)、`602/31`(1)、`602/20`(1)、`d44/02`(1)、`e00/00`(1)、`f10/00`(1)、`d60/01`(1)、`d4c/06`(1)、`d40/01`(1)。

**内核结构（每行 PC 为 `.k_text` 内偏移，来自 `/tmp/convsplithw_disasm.txt`）**
- 开场 0x00–0x30：`K_CFG`、`702/02 v1=0xfff`、`602/30`、`602/14` 等配置；`OP4C low=0x02002100`；`702/01 v1=0,v2=2`；`602/31/20`；标量 `d20/00 s2=0xc`、`d00/32 r3 low=0x3002` 与 `s247=3` → `BR.COND r247 target=0xc48`。
- 0x68–0x110（描述符绑定 + 标量读取）：13 条 `c00/20` 静态上下文 load，low = `0x800 + k*0x4000`（k ∈ {0, 2, 6, 10..14, 17..21}，即 `0x800,0x8800,0x18800,0x28800,0x2c800,0x30800,0x34800,0x38800,0x44800,0x48800,0x4c800,0x50800,0x54800`），随后 `sync d60/01` 与一组标量 `d00/06`/`d00/00`（low 形如 `0xd00f,0xc013,0x3006,0xb007,0x8003,0xa006,0x5012,0x9005`）。这些是固定功能引擎的上下文/配置读，不是常规内存访问。
- 0x120–0x300：**5 对 TMA 描述符绑定**（`c00/50` 取 sreg 句柄 + `c00/20` 低 `0x20000+句柄` 绑到 vreg）：
  - `low=0x820 → s24 / v7`（`0x120`,`0x1bc` 附近；配对 `c00/20 r7 low=0x20820`）
  - `low=0x810 → s24 / v6`（`0x20810`）
  - `low=0x80a → s24 / v9`（`0x2080a`）
  - `low=0x814`（`0x900/0xa00/0xae8` 处，`c00/50 r4`）
  - `low=0x818 → s26 / v0`（`0xb88`，`c00/20 r0 low=0x20818`）
  按 `low = 0x800 + 2*arg_index` 推得 kernel **显式引用的 arg 序号为 {5, 8, 10, 12, 16}**（均为 u32 标量参数）。若此式成立，则 5 个 64/56 B 结构体参数（arg0..4）不通过 `c00/50` 句柄显式引用，而是由固定功能上下文自动消费；**另一种解释**是 low 是 host 分配的 TMA 描述符 ID（而非参数下标），当前无法仅凭静态区分 —— 列为 [中]/待证。
- 0x2b8–0xc70：标量条件阶梯（大量 `BR.COND r247` 跳到 `0xc70/0xc48`、`c00/50 low=0x814` 在 0x900/0xa00/0xae8 重复、`d00/23/d00/20/d00/21 + 702/01/702/04 + OP50` 的配置块）：这是**按 split/tile 配置选择执行路径**的微码式调度，而非数据并行算术。
- 0x9b0–0xc70：主计算区，循环用 `BR.LOOP r250 target∈{0x9b0,0x498,0x3e0,0x398,0x390...}`（`d00/11`/`d00/15` 设 r250，`d4c/02` 跳回），其中穿插 `OP50/OP51`（低如 `0x0c001100,0x07001100,0x03001100,0x01001100`、`0x0f001101,...` 的 0x0f 高 nibble 变体）、`f00/00`（low `0x00024018,0x00013018,0x00016018`）、`f10/00 low=0x0000f01a`、`e00/01 low=0x00001804`、`e00/00 low=0x00000004`、`700/10 low=0x00007f30`、`MISC_E`。无任何 `a00/a20` TMA 指令、无 VMEM `b4=0x00/0x820` 指令、无 602/600 算术。
- 对比 `padFloat`（也是 mode=1/TMA 的 15 参内核）：同样大量 `c00/20` 上下文 load 与 `OP50/51`、`f00/f10`、`e00/e10`，说明 **mode=1 的大内核走的是同一种固定功能/TMA 微码路径**；`dwConvGeneral` 类似。
- 结论：路线 1 的 20 个参数语义**必须**从 host 侧 planner/kernel 语义（`sub_572f2c`、`sub_587bf4`、`sub_586910`）与真机差分探针得出；靠 kernel 的普通访存指令无法直接读出字段偏移（它没有普通访存）。

### 2.4 20 参数语义表（静态可得的最佳推断）

| # | 结构/类型（host） | kernel ABI | host 来源 | kernel 侧证据 | 语义推断（置信度） |
|---|---|---|---|---|---|
| 0 | TMA struct 64 B | u64 mode1 | `x29-0x60` | 被 `c00/20` 自动上下文消费 | 输入/输出类 TMA 描述符之一 **[中]** |
| 1 | TMA struct 64 B | u64 | `[ctx+0xd0]`（原 `x29-0xc0`） | 同上 | 权重/偏置类 TMA 描述符之一 **[中]**（被改写，疑为"LS 参数"指针） |
| 2 | TMA struct 64 B | u64 | `sp+0x300` | 同上 | TMA 描述符之一 **[中]** |
| 3 | TMA struct 56 B | u64 | `sp+0x260` | `sub_588aec` 调 `wrapper+0x128`（TMA 参数封装）产出 | **TMA-LS/小结构（56 B）** **[中]** |
| 4 | TMA struct 64 B | u64 | `sp+0x2a0` | 同上 | TMA 描述符之一 **[中]** |
| 5 | u32 | u32 mode1 | `[ctx+0x120]` | `c00/50 low=0x80a` 若按 2× 下标 → 本参数被当句柄引用 | TMA 句柄/标量配置 **[中]** |
| 6 | u32 | u32 | `[ctx+0x124]` | — | 标量配置 **[中]** |
| 7 | u32 | u32 | `sp+0x5c` | — | 标量配置（`sub_572f2c` 输出） **[中]** |
| 8 | u32 | u32 | `ctx+0x110` | `c00/50 low=0x810` → 引用 | TMA 句柄/配置 **[中]** |
| 9 | u32 | u32 | `ctx+0x114` | — | 配置 **[中]** |
| 10 | u32 | u32 | `ctx+0xe8` | `c00/50 low=0x814` → 引用 | 配置（与 e11 成对，或为 2D 尺寸） **[中]** |
| 11 | u32 | u32 | `ctx+0xec` | — | 配置 **[中]** |
| 12 | u32 | u32 | `x23`（疑 ctx；**待复核**） | `c00/50 low=0x818` → 引用 | 存疑 |
| 13 | u32 | u32 | `ctx+0xfc`（`convDesc+0x10` 取负） | — | stride/pad 相关 **[中]** |
| 14 | u32 | u32 | `ctx+0x100`（`convDesc+0x18`） | — | kernelSize/pad 相关 **[中]** |
| 15 | u32 | u32 | `ctx+0x104`（同上） | — | 相关 **[中]** |
| 16 | u32 | u32 | `sp+0x58` | `c00/50 low=0x820` → 引用 | 配置/句柄 **[中]** |
| 17 | u32 | u32 | `sp+0x54` | — | `sub_572f2c` 输出配置 **[中]** |
| 18 | u32 | u32 | `sp+0x50`（`w20`=dtype/SDP 枚举） | — | dtype/模式标志 **[中]** |
| 19 | u32 | u32 | `sp+0x4c` | — | 配置/标志 **[中]** |

> 尚未定名的原因：这些标量多由 `ctx` 规划字段赋值（`+0xf8..+0x104` 是 convDesc 的 stride/pad/kernel 字段变换；`+0x110..+0x124`、`+0xe8..+0xec`、`+0xd0` 由 `sub_587bf4`/`sub_588950`/`sub_572f2c` 填，未逐一反解）。参数表里"句柄 vs 尺寸"的区分依赖 `c00/50` low 的两种解释之一，需真机差分/raw-node 探针确认（§5 P1）。

### 2.5 权重/偏置/scale 重排格式

- 接口：`xnnlConvGetDataReorderSize(convDesc,inDesc,wDesc,outDesc,eplDesc,&weightSize,&sdpSize)`@`0x58a300`（内部调 `sub_587bf4` 与 `sub_586910`）；`xnnlConvDataReorder(...)`@`0x58a6a8`（产 weight blob 与 SDP blob；设备侧只需把两块原样上传，分别作为 `wDataVA` 与 `eplDataVA`）。
- **实测尺寸（来自 `notes/xnnl-conv-abi.md` §5，设备上由 API 输出）**：

| 形状 | weightSize | sdpSize |
|---|---|---|
| 3x3 16→16 | 3072 B | 64 / 192 B |
| 3x3 16→32 | 6144 B | 同上（OC=16 时 per-chn 192） |
| 3x3 32→32 | 9216 B | |
| 1x1 16→16 | 512 B | |
| 1x1 32→32 | 1024 B | |
| k2s2 16→16 | 1024 B | |
| 1x1 16→8 | 512 B | |

  观察：尺寸均为 512 B 的整数倍；与"每 16×16 通道块 + 512 B 对齐"的 tiled/swizzled 权重重排一致 **[中]**（例如 3x3 的块数随 IC+OC 增；1x1 的倍数不同），但**具体排布未解**——`sub_586910`/`sub_587bf4` 的公式未反解，且 DataReorder 是纯 host 操作，可直接在 PC 上调用/或在真机 dump 后做差分（§5 P1）。
- **SDP/epilogue blob（实测）**：头部 64 B = 16×float：`[xScale_perTensor, xBias, ewScale, ewBias, actScale, cScale, cBias, 0×9]`；之后按 per-channel 模式追加 `OC` 个 float 数组（每数组 64 B 对齐块）。`sdpSize=64`（全 per-tensor）或 `192`（OC=16 且 per-chn 时 = 64 头 + 64 xs 数组 + 64 保留）。xScale per-chn 时头部 xScale 置 0，有效值在 `xs[oc]`。数值公式与 bit-exact 结果见 `notes/xnnl-conv-abi.md` §4–§5。
- 偏置：`notes/xnnl-conv-abi.md` §6 记录 bias 语义（`xBias`/`cBias`）与 per-chn 布局**尚未完整测试**；本次静态分析未在 host 打包中看到 bias 指针（只有 5 个结构体 arg，其中 e1 疑与权重/描述符相关），推断 bias 走 epilogue/SDP 数组（xb/cb 模式）或 TMA 结构体内嵌 **[待证]**。
- 结论：**重排格式当前应视为不透明**。生产可用（原样上传即可，设备验证过）；若要用自研 kernel 复用 stock 权重 blob，需要先解权重排布（或自己重排权重——只受 kernel 布局约束，而 kernel 是固定功能微码，布局被其描述符参数控制，需要解 5 个结构体定义）。

---

## 3. 路线 2：自研 tile 软件卷积

### 3.1 可用能力与边界（引用既有 notes 的已验证结论）

- **tile path**：`a00/00`（TMA load → vreg）→ ALU → `a20/00`（TMA store），**512 lanes**；三种数据宽度元素：f32（b4=0/b3=4，2 KB/tile）、f16（0x50/0x02，1 KB）、u8（0x30/0x01，512 B）；8B/16B 搬运类型（0x10/0x08、0x20/0x10）。`DemoAdd` 单 tile 512 lanes 已验证 18/18 PASS。
- **TMA 描述符**：最多 5 维 box + global strides（`notes/xmnpu-runner.md` 的 64 B 描述符：`word0=(fmt&7)|(3<<3)|(gid<<5)|(1<<26)|(tflags&0x400000)`，`p1/p2/p3` 三维、通道/stride 位域，`VA` 打包在 word 21..26 等）；`--arg tma:BUF:FMT:GID:P1:P2:P3`。多块（multiblock）已验证：`P1={W,R,1}, P2={W,R,1,1}, P3={W,1,1,1}`（`P3[1]` 必须 1），`dispatchDim[0]=R`，R=16..8192，8 MB 稳态 ~1.65 ms（~15.3 GB/s），**无需读 blockIdx**；`notes/xmnpu-multiblock.md` 为准。
- **ALU（512-wide）**：`600/602` 家族支持 f32 add/mul/min/max/sub（缺 FMA，sub 用 bit22）、u8/i16 整型 mul/add/sub/min/max、f32 与整型的比较、`702/05` NOT 等；`602` 支持 vreg–vreg 或 vreg–sreg 标量模式（`mode=1` vreg，`mode=0` sreg）；**未发现跨 lane shuffle / reduce / gather / FMA**（`notes/xmnpu-isa-quant.md`、`notes/xmnpu-isa-vmem-alu.md`、`notes/xmnpu-isa-tile-smem.md`）。
- **VMEM**：4B load `low=0x04000802`、store `low=0x04000800`；宽度由 b4/b3 定（4B/2B/1B）；基址 sreg + **固定 stride 寄存器 s6**（字节）、长度元素数；线性、无自动递增；需 sync；无 gather。
- **转换/量化**：`756/0c`（f32→s32 rint）、`758/0b`（s32→f32）、`602/0a`（f32→f16x2）、`702/0a`/`700/0a` ABS、INT MIN/MAX（`1c..1f`）、打包/打包不再赘述；**无 i8→s32 widen、无 f16→f32 转换**（`notes/xmnpu-isa-quant.md` 表）。u8 乘异常（后以 `602/0e..0x11` 修正）等以 quant 笔记为准。
- **运行期标量**：`.k_arg` 只预载 slot0..7（u64=2 slot dtype3 / u32=1 slot dtype2）；运行期只有 **slot6/7** 可被 `d00/..` 等动态改写（`notes/xmnpu-param-abi.md`）；循环计数需放在 u64@slot4（`d02/13` 从 `0x6004/0xc004` 读）。
- **启动开销**：单 tile 单 dispatch launch 主导 ~0.75–0.87 ms；stock unary 16 KB/dispatch ~16.9 MB/s；但多块路径可摊薄（15.3 GB/s 稳态）→ 真正算力任务必须用多块（dispatchDim 覆盖 R 个 tile）。
- **向量宽度**：512 lanes；vreg 数：`k_abi vreg` 可申请 16（tile 内核用 v15；tile notes：vreg=16 才能用 v15）。

### 3.2 卷积映射：可行性与缺口

**核心矛盾**：卷积需要在"输出通道 × 输入通道 × kernel tap"上求和（跨 lane 规约），而 tile ALU 没有跨 lane 规约/shuffle/gather，也没有 FMA。两条出路：

**方案 A（推荐）：输出通道进 lanes（OC ≤ 512）**
- lane = oc（0..OC-1）。对每个输出像素 (n,h,w)、每个 (kh,kw,ic)：`acc[oc] += x[n,h+kh,w+kw,ic] * w[oc, kh, kw, ic]`。
  - 权重向量 `w_vec[oc]`：由 host（或一次预处理）预排成 `[KH,KW,IC,OC_pad]` 连续布局，用 TMA load 以 512 lanes/tile 读（OC<512 时补零，或每 tile 后用掩码；更优：把多个 `(kh,kw,ic)` 拼进一个 512-lane tile 以满载，但它们是不同 tap 需不同 x 标量——见下）。
  - 输入标量 x：需要进入 sreg 或广播到所有 lane。三种候选：
    1. **TMA 零 stride 广播 [待证]**：构造 TMA 描述符，使 W 维元素 stride=0（所有 lane 读同一地址），一次 TMA load 得 512 个相同 f32（x）。这是最干净的方案，但未验证硬件是否允许 stride 0 / 结果正确。
    2. **host/设备预展开**：把输入按 (pixel, tap, ic) 复制成 DDR 中 512-lane 对齐的广播向量（内存膨胀 ×OC_pad 或 ×tile/lane 数；例如 OCt=64 时每 (tap,ic) 数据 256 B），TMA load 即可。可行但内存带宽压力大（15.3 GB/s 下需精算）。
    3. **sreg 标量**：只有 slot6/7 两个运行期标量；且每 (tap,ic) 都需要新 x 值 → 要么 kernel 每处理一个 x 都重载，要么用 VMEM 读标量（需要 `d00` 类标量内存加载，现有 notes 未见通用标量 load 指令）。**先查 ISA**（`d00` 家族是否有标量 load from [sreg]；备注：`d00/06` 等当前只见到从固定寄存器/参数流读）。若存在标量 load，则方案 A 极简：x 标量 → sreg，权重向量 vreg（常驻 vreg 循环复用），mul+add（2 ops/512 MAC）。
- ALU 代价（无 FMA）：每 (tap,ic) 每 512 输出通道 = 2 条 602（mul+add）；累计 IC×KH×KW×2 条指令。以 OC=512 计：每像素 9×IC×2 条 602 完成 512 OC × 9×IC×512 MACs → 2 ops 完成 512×9×IC×512 MACs? 令统计规范化：**每个 602 = 512 MAC-lane**，无 FMA → 每 512 次乘加需 2 条 602 指令（512 lanes 满）。若 1 指令/cycle @ ~1–1.5 GHz，理论 256 MAC/cycle ≈ 0.5–0.8 TMAC/s（~1–1.5 TOPS）。**若 OC<512，lane 利用率 = OC/512**（OC=16 时仅 3.1%！）。
- **缓解 OC 小**：把 lanes 分给多输出像素 × OC：lane = (pixel p ∈ P, oc)。权重向量 `w[p][oc]` 对所有 p 相同（host 预排时逐 p 重复权重，一次 load 后跨空间 tile 复用）；输入向量 `x[p][oc] = x[pixel p 的对应 tap+ic]` 需对每个 p 广播到 OC 个 lane。这恰好可由 TMA 2D 描述符实现：inner 维 = OC（stride 0 广播），outer 维 = P（stride = pixel stride）→ **一个 TMA load 直接输出 (P×OC) 的广播 im2col 向量**（同样依赖零 stride 支持）。这样 lane 利用率可到 100%（P×OC=512，如 OC=16→P=32；OC=8→P=64；OC=32→P=16）。这是比方案 A 更好的通用映射（可称 A2），代价是每个 (tap,ic) 一条 TMA 512-lane load（2 KB f32）+ 一条权重 load（若权重跨 P 循环复用则可摊薄）+ 2 条 ALU。
- 3x3 的 9 个 tap：对同一输出 tile，9 次不同基址/stride 的 TMA load（每次取偏移 (kh,kw) 的窗口）；边界 pad：TMA 是否自动 OOB 补零未知 [待证] → 稳妥做法：为输入准备**预置零的 padded 缓冲**（H+2p, W+2p），padding 边框只在初始化时清零一次，每帧只覆盖内部（对固定 shape 的推理链尤其划算）；stride>1 由描述符 stride 支持；dilation 同理换步长。
- 累加器：属同一输出 tile（P×OC lanes），vreg 常驻，每 (tap,ic) 累加；最后加 bias（bias 广播向量一次 load/add）→ 可选量化 epilogue（f32→s32→乘 scale→clamp/转 u8）或直接 f32 写回（若要接 stock conv，接口要求 NHWC 与 16 倍数通道）。
- 1x1 conv：退化为 per-ic 的向量外积；同样适用（tap 数=1）。

**方案 B：空间/像素进 lanes + 跨 lane 规约** —— **不可行**（无 reduce/shuffle），除非用 VMEM 中转 + 标量循环做规约（极慢，每 lane 一次标量操作），否决。

**数据类型**：
- f32：最直接（输入/权重 f32、ALU f32、无精度问题）。若原始为 fp16，需 host 或设备转 f32；设备缺 f16→f32，f16 ALU 累加精度差；建议 host 侧直接 prepare f32 权重/输入（或先用 host 转换，接受带宽）。
- int8：设备无 i8→i32/f32 widen；u8/i16 整型 mul/add 会溢出（3x3 单 tap 127×127×IC 已超 16 bit），且无 i32 乘加；若走 f32：`i8` 值→f32 转换缺失（`758/0b` 是 s32→f32，需 i8→s32，也无）。变通：host 侧把 int8 输入/权重展开成 f32（内存 4×，带宽代价）后按 f32 精确累加；f32 精确表示整数直到 2^24：`9×IC×127×127 < 2^24 → IC ≤ 115`，故 C≤64 的 3x3 内层累加**完全精确**，之后再做 `×scale`、`rint`（756/0c）和 clamp 到 u8。也可把 int8 权重打包成 2×f16？无 f16→f32 也不便。**结论：软件 int8 conv 目前必须 host 侧预处理，性价比低**。
- f16：tile ALU 有 f16（b3=0x02）；累加用 f16 精度不可接受（大 IC 时），除非把 f16 转 f32（无转换指令，或用 756/758 间接/查 `xmnpu-cvt-f16.md` 的后续）；暂不推荐。

**吞吐估算（纯静态、需真机校准）**
- 每 512 MAC-lanes 需 2 ops（mul+add，无 FMA）。若 ALU 可持续 1 op/cycle（待测！）：
  - 3x3, C=64, OC=64, 64×64 输出（≈150.99 M MAC）：理论 ALU cycles = 150.99M/512×2 ≈ 590K cycles ≈ 0.39 ms @1.5 GHz（100% 利用率）；加上 TMA 载荷：每 (P×OC) tile（512 lanes）累加 9×64 个 (tap,ic) 周期，每个需 1 权重 load + 1 输入广播 load（各 2 KB/1 KB f16/f32）→ 载荷/ALU 比约 1:1（load 与 ALU 若不能完全并行则 ~2×）→ 约 0.8–1.5 ms/layer（假设）。
  - 对比：stock conv 吞吐未知（xnnl conv 走固定功能引擎，预期数倍于此），**软件路线不应作为性能主力**。
- 小层/单 dispatch：launch ~0.8 ms 主导；必须多块（dispatch 覆盖多 tile）或合并 layer（受 kernel 数/图结构限制）。
- 好处：可自定义融合（残差、bias、量化、特殊 shape/dilation/group/depthwise），路线 1 不支持的形态可以此兜底；也可作为精度参考。

### 3.3 最小可行子集（MVS）

1. tile kernel（基于 `tools/xmnpu_kernels_tile.py` 的 DemoAdd 模板）：多块 dispatch（`notes/xmnpu-multiblock.md` 的 R-tile 模式，1024 tiles/dispatch 级）。
2. **先验证零 stride TMA 广播**（P0 探针）：若支持 → 映射 A2（lane = (p,oc)，OCt×P=512，权重向量 host 预排 `[KH,KW,IC,OCt]` 并在 P 上重复、常驻/复用，输入广播向量由单个 2D 描述符 load（inner OCt stride 0，outer P stride=pixel_stride）得到）；若不支持 → 退路：host 预展开输入广播缓冲（内存膨胀 P×OCt/…），或 sreg 标量（若找到标量 load）。
3. ALU：仅用 f32 `602` mul + add（无 FMA）；累加器放 vreg，跨 (kh,kw,ic) 累加；循环计数用 u64@slot4 / `d02/13`，多块 R 用 `P1={W,R,1}, P2={W,R,1,1}, P3={W,1,1,1}`。
4. 数据流：输入/权重/输出 f32 NHWC（padding 用预置零缓冲；输出按 NHWC 写回）；bias 以广播向量加在累加器初值。
5. 边界情况：stride=1 先行；3x3 pad1、1x1；stride2/dilation 用描述符 stride/base offset；grouped/dw 用分通道 kernel 或块对角权重。
6. 集成：Android runner 走 raw mida node（`notes/xmnpu-runner.md`），与 CPU 参考比对；之后再看是否值得做 int8（需 host 预展开 f32）。

### 3.4 真机探针清单（按优先级）

**P0（决定路线 2 生死，1 个 DemoAdd 派生 kernel 即可测）**
1. **TMA 零 stride 广播**：构造 1D/2D TMA 描述符（inner 维 stride=0，box=512）+ TMA load → 检查 512 lanes 是否都等于同一源元素；同时测线性 stride 正常路径作对照。
2. **TMA OOB/边界行为**：加载超出 tensor 范围的 box，观察是补零、回绕还是 UB；决定 padding 方案（预置零缓冲 vs 依赖 OOB）。
3. **指令吞吐**：一个循环 1024 次 602 f32 mul（或 add）的 kernel，测 cycles/op、launch 开销、多块 vs 单块（`R=16/64/256/1024`，dispatchDim）；为吞吐估算校准。
4. **寄存器/描述符上限**：可用 vreg 数、同时绑定 TMA 描述符数、payload 描述符复用（同一描述符多次 load 不同 base？base offset 是运行时参数吗——决定 9 tap 能否共用描述符）。
5. **标量→sreg 路径**：查 `d00` 家族是否有从内存/VMEM 加载标量到 sreg 的指令（若方便可静态查 ISA 草稿后再探）；若有则方案 A 可用无广播。
6. **多块 + 2D/3D TMA 组合**：验证 (P,OCt) 2D 广播 tile 在多块 dispatch 下正确。

**P1（stock conv 参数语义/重排，可选但直接服务路线 1）**
7. `xnnlConvDataReorder` 输出差分：host/真机对 1x1 16→16、16→32、3x3 16→16 等，用唯一值权重 dump blob，反推权重重排映射（与 `sub_586910`/`sub_587bf4` 公式对照）；同时确认是否含 bias/scale 数据。
8. 空/零权重 + 单 hot 权重探针：验证 kernel 权重布局对应关系。
9. `xBias`/`cBias` 语义与 per-chn 数组布局（`notes/xnnl-conv-abi.md` §6 遗留）。
10. raw mida node 直接构建 `convSplitHW`：用已知的 20 xparam 结构（5×TMA 结构体 + 15 标量，若 libxnumd 的 TMA 结构体构造可复用 `xnuml`/`xnumd` 的 helper）逐参数扰动，对照 xnnl 输出定位各标量语义（尤其 5 个 `c00/50` 引用的标量是否即 TMA 描述符句柄）；顺便验证 e12=ctx 疑点。
11. fp16 以外的 dtype 支持（f32 conv? int8 16ch 已验）与 `convDesc` 校验边界（C/OC 非 16 倍数、stride/dilation/pad 上限）——已有部分结论（`o3-npu-symbol-audit.md`：NHWC、C/OC 16 倍数、group1、3x3、dilation1、padVal≤4），补全。

---

## 4. 两条路线判断

| 维度 | 路线 1：stock `convSplitHW` | 路线 2：自研 tile 卷积 |
|---|---|---|
| 可用性 | ✅ 设备实测可用（fp16/i8，1x1/3x3/k2s2） | ⚠️ 纸面可行，需真机验证 P0 |
| 性能 | 专用固定功能微码（TMA/OP50/51），预期高 | 无 FMA、2 ops/512 MAC；1 instr/cycle 悲观估 ~0.5–0.8 TMAC/s；带宽/launch 限制 |
| 形状覆盖 | group=1、C/OC 16 倍数、NHWC、dilation1、padVal≤4；deconv/grouped 需数学改写 | 任意（受 512 lanes 与内存）；可做 depthwise/grouped/deconv/特殊融合 |
| 精度 | i8 bit-exact（实测）；fp16 | f32 任意；i8 需 host 预处理 f32（C≤115 精确） |
| 工程量 | 低（API 已通）；权重/SDP 重排不透明但可原样用 | 高：需解/验 TMA 广播、多块调度、权重 prepack、边界、epilogue |
| 风险 | 低（既有验证）；未知：不支持形态 | 高：零 stride/标量 load/无 FMA 的都影响可行性 |

**建议**：生产卷积继续用 **路线 1（xnnl）**；若需要 xnnl 不支持的算子形态，优先用数学等价变换或已有其他 xnnl 图 API；路线 2 只投入 **最小探针集 P0（1–2 天）**：若"零 stride TMA 广播"+"无 FMA 下的指令吞吐"两项达标，则实现 MVS 作为研究/融合/兜底引擎，否则停止。权重重排内部布局（P1-7）值得做（可让自研内核复用 stock 权重格式或反推 convSplitHW 的描述符结构体，反过来也能支持 raw-node 直调 convSplitHW 以绕过 xnnl 限制）。

---

## 5. 开放问题 / 后续静态工作

1. **e12 指针疑点**（`0x589c74: str x23,[x25,#0x120]`，x23=x0=ctx 且函数内未重定义）；e1 指针被 `0x589d44` 改写为 `[ctx+0xd0]` 的含义；两套 node-build 序列分别对应什么分支（失败重试 vs 不同模式）。
2. 15 个 u32 标量的语义名：需反解 `sub_587bf4`（paramCheck 写 ctx 字段）、`sub_588950`/`0x586910`（split 计算）、`sub_572f2c`（参数计算，输出 sp+0x4c..0x64 / 0x210..0x2a0）；目前只钉死来源与 dtype。
3. 5 个 TMA 结构体（含 56 B 者）的字段定义：`sub_588aec` 调 `sub_576df0`（wrapper+0x128）时参数即字段；可与 `xnumd_KernelPara_*`、`xnumd_IBCommand_PrepareKernel`（mode=1 的参数打包）对照；56 B 结构疑为 TMA-LS 参数（`MIBoxTmaLsArgsInit`），若是则可复用 libxnumd 结构体布局。
4. `convSplitHW` 中 `c00/50` low 编码（=0x800+2×arg_idx 还是描述符 ID）与 `c00/20` 上下文 low 编码（0x800+k*0x4000）——需从其它已知内核（DemoAdd/DemoMul/fill/copy 等）交叉验证。
5. 权重/偏置/scale 重排格式：`GetDataReorderSize` 的内部 `sub_586910` 与 `sub_587bf4` 的数值公式；weight blob 的块布局（512 B 对齐、16×16 块假说）；bias 是否在 weight blob/SDP 内；SDP 的 64 B 保留区用途。
6. 路线 2 的 ISA 缺口确认：是否有标量 load 指令（内存→sreg）、TMA 描述符运行时 base offset 更新（9 tap 复用）、TMA OOB 语义、f16↔f32/i8 widen 是否真的缺失（查 `xmnpu-cvt-f16.md` 后续与 ISA 草案）。
7. xnnl 侧 k=2 的 stride2 卷积（已实测 k2s2 可用）与 dilation 分支在 planner 中如何映射到 convSplitHW 的参数（可服务 P1-10 的差分探针）。
