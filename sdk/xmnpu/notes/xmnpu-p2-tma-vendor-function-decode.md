# Q89：厂商 TMA 描述符构造函数级数据流解码（MIBoxTmaLsArgs 布局/窗口字/f10/C box>1）

任务（lead m00003）：Q88 基础上对 libxnnl/libxnumd TMA 描述符构造做**函数级数据流解码**。约束：主机只读离线、不触设备/不改代码/不 push；仅新增本笔记并提交。证据分级：[L2 静态直证]/[推断]/[未解]。

## 1. 库文件与工具（sha256 与 Q88 一致，未改动）

| 文件 | 大小 | sha256（前16） |
|---|---|---|
| `rom/vendor_root/lib64/libxnnl.so` | 8716144 | `c3f96635d3d073f5` |
| `rom/vendor_root/lib64/libxnumd.so` | 1008128 | `135a5fe63468caf7` |

工具：NDK `llvm-objdump`（AArch64）；`.gnu_debugdata@0x848190` LZMA 解压取 1678 符号（libxnnl）；libxnumd dynsym 1350 条。全 .text 反汇编 797164 行（临时 `/tmp/q89_work/`，结束清理）。

## 2. 关键函数地址与调用链（[L2]）

- **libxnnl**：`populateTmaDescription` 0x60ec7c(444) 等 13 变体；`xnnlInitTmaLsDesc` 核心 0x571e60(1416)/plain 0x571c50/`<TensorBox>` 0x57243c；`tmaConfig` 0x65659c、`tmaInit` 0x670008（薄包装→`xnnlUmdWrapper::TmaLsArgsInit` 0x576df0，经 [obj+0x128] 派发）；`TmaLsArgsUpdate` 0x576f7c（仅 1 调用者 @0x643198，权重解码循环内，非 TMA 窗口 patch）。
- **libxnumd**（派发目标）：`MIBoxTmaLsArgsInit` 0x85fbc(504)、`MIBoxTmaLsArgsUpdate` 0x861b4(40)、`MIBoxTmaCpArgsInit` 0x85e70(332)。
- 调用链：`populateTmaDescription`→`xnnlInitTmaLsDesc`→`TmaLsArgsInit`(wrapper)→`MIBoxTmaLsArgsInit`(libxnumd)。BmmSplitMN `init{In,Out}TmaDesc` 调 `<TensorBox>` 0x57243c（initIn 3 次 @0x647a64/0x647bc4/0x647d24；initOut 5 次）。

## 3. MIBoxTmaLsArgs 布局（[L2 直证]，由 MIBoxTmaLsArgsInit 0x85fbc 位段写入解码）

参数：x0=args, w1=format, w2=gRank, w3=uint16, w4=GlobalMemLayout, w5=GlobalMemType, w6=LocalMemLayout, w7=LocalMemType；栈 [sp]=A,[sp+8]=B,[sp+0x10]=C,[sp+0x18]=D,[sp+0x20..0x58]=E/F/I/J/K/L(uint*),[sp+0x30]=G,[sp+0x38]=H,[sp+0x60]=M。

| 偏移 | 宽度 | 字段（bfi/orr 位段） |
|---|---|---|
| +0x00 | 64b | bits[2:0]=format&7, [4:3]=gRank, [20:5]=w3(16b), bit21=GlobalMemLayout, [23:22]=GlobalMemType, bit24=LocalMemLayout, bit25=LocalMemType, bit26=A, bit27=B, bit28=C, [47:32]=D |
| +0x08 | 64b | [15:0]=E[0], [31:16]=E[1]低16, [47:32]=E[2], [63:48]=F[0]低16 |
| +0x10 | 64b | [15:0]=F[1]低16, [31:16]=F[2]低16, [39:32]=F[3]字节, [63:40]=G 低24 |
| +0x18 | 64b | [15:0]=H(16b), [31:16]=I[0]低16, [47:32]=I[1], [63:48]=I[2]低16 |
| +0x20 | 64b | [7:0]=I[3]字节, [15:8]=J[3]字节, [31:16]=J[0]低16, [47:32]=J[1], [63:48]=J[2]低16 |
| +0x28 | 64b | [15:0]=K[0]低16, [31:16]=K[1]低16, [47:32]=K[2]低16, [55:48]=K[3]字节 |
| +0x30 | 64b | [15:0]=L[0]低16, [31:16]=L[1]低16, [47:32]=L[2]低16, [55:48]=L[3]字节 |
| +0x38 | 32b | M & 0xfffff（20bit） |

`MIBoxTmaLsArgsUpdate(args,w1,x2,w3)`：更新 args[0][20:5]=w1、args[0x10][63:40]=x2、args[0x18][15:0]=w3（Init 的 w3/G/H 三字段运行时更新）。E/F/I/J/K/L 六数组各提供 4–6 个 16bit/8bit 字段，疑为 box 维度/stride/窗口参数（[推断]，映射未解）。

## 4. 数据流与模板字关系（[L2]/[推断]）

- `getTmaFormat` 0x5723e8：`table[dataType]`@0x45da0（dtype0→3,1→2,2→0,3→0,4→1,5→1,6→2,7→2,8→3,9→3）→TMALS_format。[L2]
- `populateTmaDescription` 读 desc+0x6c 选指针，调 `xnnlInitTmaLsDesc` 3 次；tensor box 维度经 uint* 传入 Init。[L2]
- **内核模板字（f00/f10/win）不由主机代码计算**：全 .text 无 ADRP 引用模板 blob 页、无 0xd200/0xd201 mov 立即数，唯一 `mov #0x100c`@0x72217c 是偏移量非数据值。→ 确认 Q88 分层：MIBoxTmaLsArgs（plan 侧）≠ 内核模板字（.rodata）。[L2 缺失证据]
- 窗口立即数 0x2000/0x4000/0x8000/0x10000 出现处（0x573a34 fold split、0x60ef08 LUT、0x64fef0 gather RMS、0x686274 softmax）均**非 TMA 窗口计算**。[L2]

## 5. 窗口字位域与公式（[推断]，修正 Q88）

窗口字 64-bit：[63:48]=角色/tag（B/C 均 0xd200，A 侧 0xd201）；[47:32] 区分角色（B=0x0f01, C=0x1f01，差 bit12）；**[31:0]=基址**（非大小）。[推断，强] 证据：B box1=0x2000、B box8=0x8000、C demo=0x4000、C stock=0x10000 与 beam P0 几何精确吻合（B box8 `[0x8000,0xC000)`、C box1 `[0x4000,0x4800)`）。基址由内存规划器分配，非 box 大小公式；Q88"4× 缩放"修正为"基址重分配"。A 窗低32=0x1b 不符基址模式 → A 侧格式不同或 TBD。[未解]

## 6. f10 bits3:1 与 C box>1（[推断]/[未解]）

- demoC f10=0x1006(bits3:1=3) vs stockC f10=0x100c(bits3:1=6)：其余位全同。Q88"setup 模式 3=3-desc/6=2-desc"与 Q55 C_SETUP(23词/0x1006 vs 24词/0x100c) 一致。[推断，强] 非 box 行数（Q55 H0 已否证），精确语义未解。
- **C box>1 无静态证据**：库无 C box>1 模板（Q88）；libxnumd 无 TMA patch 代码（KernelPara::Copy/ParamsCheck 为通用拷贝/校验）。运行时 patch 静态不可见。[未解]
- B box8 窗 0x8000 全库 0 命中 → 非静态模板，由运行时基址分配产生（与 §5 一致）。[推断]

## 7. 对 Q88 结论的修正/确认

| Q88 结论 | Q89 判定 |
|---|---|
| f00/f10 低字段≠box 行数 | **确认**（Q55 L1 已证；MIBoxTmaLsArgs 无对应字段） |
| C_SETUP 0x1006/0x100c 差异在 bits3:1 | **确认**（setup 模式推断加强） |
| B box8 窗 0x8000 运行时 patch | **确认+具体化**：基址由内存规划器分配，非大小公式 |
| 窗口"4× 缩放" | **修正**：非 box 大小缩放，是不同 tensor 规划到不同基址 |
| 模板字为静态 .rodata | **确认**（无主机代码计算/引用模板字） |
| tmaConfig/tmaInit 角色 | **确认**：薄包装→wrapper→libxnumd Init；非独立描述符生成 |

## 8. 对 beam P0 探针的影响与建议

- **P0-A（f00/f10 差分）**：位域语义未解码，MIBoxTmaLsArgs 不直接对应 f00/f10 → **仍需设备**，无法离线缩窄。
- **P0-B（C box2）**：无 C box>1 patch 证据 → **仍需设备**。基址假设提示 C box2 窗口基址可能不变（0x4000），仅 P3[1] 变 → 可先试 plan-only 改动。
- **P0-C（B 窗口基址）**：基址假设**直接支持**设计（base=0x2000/0x4000/0x8000 为基址立即数）；重叠风险仍在，建议先 base=0x8000（已证安全）作对照。
- **P0-D**：独立不受影响。**新增建议**：dump 运行时 MIBoxTmaLsArgs（0x40B）与内核模板字做相关，解 E/F/I/J/K/L 映射与基址公式（设备只读探针，持锁）。

## 9. 未解项

1. E/F/I/J/K/L 到 box 维度/stride/窗口的映射；2. 窗口字 [63:48]/[47:32] 精确语义；3. f10 bits3:1 硬件语义；4. C box>1 运行时 patch 机制；5. A 侧窗口字格式；6. Update 三字段角色。

## 引用

引用：Q88（505f8d7）、Q55（e85869f）、beam P0（2eccdd6/e1859a2）。反汇编 NDK llvm-objdump；符号 `.gnu_debugdata` LZMA；临时 `/tmp/q89_work/`（结束清理）。
_主机离线只读静态逆向；未触设备、未改代码/二进制、未 push。Q89。_
