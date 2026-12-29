# P2 TMA MIBoxTmaLsArgs 字段映射与 f10/窗口字消费点 静态复核（Q104，主机只读）
> 基线 `3aa5c8a`（Q103）；分支 `qwen/p2-tma-consumer-static`；仅主机只读，不触设备/不改代码/不 push；仅新增本笔记。证据级 verified(L2 静态直证)/suggested(推断)/unproven(未证)；来源 函数@偏移 或 commit:path。库 sha256 前16：libxnnl=`c3f96635d3d073f5`、libxnumd=`135a5fe63468caf7`（与 Q88/Q89 一致）。
## 1. MIBoxTmaLsArgsInit/Update 与 E/F/I/J/K/L 映射
| 项 | 观测 | 来源 | 等级 |
|---|---|---|---|
| Init 布局 | x0=args,w1=fmt,w2=gRank,w3=gid16,w4..w7=布局/类型；栈[sp+0..0x60]=A,B,C,D,E*,F*,G,H,I*,J*,K*,L*,M。E/F/I/J/K/L 为指针解引用(ldrh/ldr/ldrb)，G/H/M 为标量 | libxnumd `MIBoxTmaLsArgsInit@0x85fbc`（objdump -d） | verified(L2) |
| word0(+0x00) 位域 | [2:0]=fmt,[4:3]=gRank,[20:5]=gid16,[21]=w4,[23:22]=w5,[24]=w6,[25]=w7,[26]=A,[27]=B,[28]=C,[63:32]=D | 同上 | verified(L2) |
| 数组字段偏移 | +0x08:E[0..2]u16+F[0]u16；+0x10:F[1..2]u16+F[3]u8+G[23:0]；+0x18:H[15:0]+I[0..2]u16；+0x20:I[3]u8+J[3]u8+J[0..2]u16；+0x28:K[0..2]u16+K[3]u8；+0x30:L 同构；+0x38:M[19:0] | 同上 | verified(L2) |
| E/F/I/J/K/L↔64B 描述符（字节位置） | E↔字节8..13、F↔14..20、G/H(VA 40b)↔21..25、I↔26..32、J↔33..39、K/L↔40..54、M↔56..58、gid↔word0[20:5]。三源字节级吻合 | Init 反汇编 + `tools/npu/src/xnnl_raw_kn_probe.cpp:511` + `tools/npu/src/xmnpu_kgraph_run.cpp:851`(build_tma_desc) | verified(L2 位置) |
| 实参对应 | probe：dims3→E*、dims4→F*、va_lo/va_hi→G/H、boxa→I*、boxb→J*、z16→K*/L*、0→M；build：p1→E、p2→F、va→G/H、p3→I 且 p3 复制入 J | 同上源码 | verified(L2 源码) |
| 数组语义命名 | dims=tensor 维、box=box 行 沿用我方源码约定；硬件语义未独立证实 | 同上源码注释 | suggested |
| A/B/C/D 真实含义（新） | wrapper 纯透传：Init 的 A/B/C/D 槽=wrapper p9/p10/p11/p12=`TMALS_L1BPriority`/`TMALS_CompressedEn`/`TMALS_SparseLdEn`/uint。修正 Q89：D 为 32 位[63:32]（非[47:32]） | libxnnl `xnnlUmdWrapper::TmaLsArgsInit@0x576df0`（`blr x8,[this+0x128]`） | verified(L2) |
| Update 三字段 | 运行时 patch：word0[20:5]←w1(gid)、args[0x10][63:40]←x2(G=VA 低24)、args[0x18][15:0]←w3(H=VA 高16) | libxnumd `MIBoxTmaLsArgsUpdate@0x861b4` | verified(L2) |
| 厂商侧数据流 | populateTmaDescription 三次调 xnnlInitTmaLsDesc(0x60ed44/0x60eda4/0x60ee04)，传入由 tensor desc 维度乘法(0x60ecf0-0x60ed14)填充的本地栈缓冲作 uint* 参→E*/F*/I*/J* 承载维度数据 | libxnnl `populateTmaDescription@0x60ec7c` | suggested（缓冲↔E/F/I/J 槽未逐一追踪） |
## 2. f10（0x1006/0x100c）消费点
| 项 | 观测 | 来源 | 等级 |
|---|---|---|---|
| #0x1006 立即数 | libxnnl/libxnumd .text 均 0 命中 | objdump -d 全 .text grep | verified(L2 负) |
| #0x100c 立即数 | libxnnl 2 命中：0x72217c(mov+add→strb wzr)、0x722454(str wzr,[x0,#0x100c])——均为大结构清零例程的**结构偏移**，非 f10 数据值消费；libxnumd 0 命中 | 同上 + 上下文反汇编 | verified(L2 负) |
| 结论 | f10 值在 .text 无数据消费点；仅 .rodata/内核 ELF 模板常量。"未找到"≠"不存在" | — | verified(L2 负)/语义 unproven |
## 3. 窗口字（0xd2000f01/0xd2001f01）消费点
| 项 | 观测 | 来源 | 等级 |
|---|---|---|---|
| .text 立即数 | 0xd200/0xd201 两库 .text 均 0 命中 | objdump -d grep | verified(L2 负) |
| .rodata 字节 | libxnnl .rodata[0x14b00,0x4f4d23)：hi32=0xd2000f01 ×1385、0xd2001f01 ×4289；完整 64 位词 lo32=0：407/888。.text 内字节模式 0 命中。libxnumd 全 0 | python 字节扫描（限定段范围） | verified(L2) |
| 结论 | 窗口字仅存在于 .rodata 模板数据，.text 无立即数/字节消费点；lo32=基址语义仍[待证]（非零 lo32 已烘入模板，位语义 unproven）。完整 ADRP+LDR 引用追踪为下一步（预期无消费） | — | verified(L2 负)/lo32 语义 unproven |
## 4. 仍不可判的项
- p1/p2/p3 语义命名（tensor dims/box）=suggested，需运行时 dump 或内核侧确认；K/L 数组语义（我方传零，厂商 populate 是否填充）unproven。
- f10 bits3:1 与 C_SETUP 模式关联仍 suggested（Q90 §4 降级）；窗口 lo32=基址[待证]；hi32 位语义 unproven。
- populateTmaDescription 内多缓冲↔E/F/I/J 槽逐一追踪未做；[obj+0x128] 末跳目标=libxnumd Init（已证），完整调用链未追。
## 5. 对下一最小任务的建议（不构成批准、不执行设备）
- 继续静态（最小）：追踪 populateTmaDescription 三缓冲↔E/F/I/J 槽对应（0x60ec7c 内 mul/store 点）；ADRP+LDR 窗口字引用追踪（预期无）。
- 需新证据：p1/p2/p3 语义与 K/L 填充→只读 MIBoxTmaLsArgs(0x40B) dump 或厂商样本（交 lead 派 ds，持锁/只读/单窗）；本任务不执行。
- 本笔记不新增无证据解码声明；不宣称"已实现完整"；不声明显式授权或设备批准。
## 6. 可复现命令（主机只读）
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
OBJ=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-objdump
L=rom/vendor_root/lib64/libxnnl.so; N=rom/vendor_root/lib64/libxnumd.so
$OBJ -d --start-address=0x85fbc --stop-address=0x861b4 $N   # Init
$OBJ -d --start-address=0x861b4 --stop-address=0x861dc $N   # Update
$OBJ -d --start-address=0x576df0 --stop-address=0x576f7c $L # wrapper（透传）
$OBJ -d $L | grep -E "#0x1006\b|#0x100c\b|#0xd200\b|#0xd201\b"  # f10/窗口字立即数
# .rodata 字节扫描：python re.finditer(b'\x01\x0f\x00\xd2' / b'\x01\x1f\x00\xd2') 限定 [0x14b00,0x4f4d23)
```