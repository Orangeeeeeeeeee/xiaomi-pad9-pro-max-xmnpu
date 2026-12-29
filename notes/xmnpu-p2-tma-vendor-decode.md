# Q88：厂商 NPU 运行时库静态逆向 — TMA 描述符 f00/f10/窗口字/C_SETUP 解码

任务（lead m00003）：从厂商库静态逆向 TMA 描述符 f00/f10 字段、窗口字与 C_SETUP/C box>1 编码。
约束：主机只读离线、不触设备/不改代码/不 push；仅新增本笔记并提交。证据级别：[L2 静态直证]/[推断]/[猜测]。

## 1. 库文件（只读，未改动）

| 文件 | 大小 | sha256（前16） |
|---|---|---|
| `rom/vendor_root/lib64/libxnnl.so` | 8716144 | `c3f96635d3d073f5` |
| `rom/vendor_root/lib64/libxnumd.so` | 1008128 | `135a5fe63468caf7` |
| `artifacts/mac/npu/libxnnl.so` | 8716144 | `b21583ecefe1cf22`（模板偏移与 rom 版完全一致，仅他处 patch 致 sha 异）[L2] |
| `artifacts/mac/npu/libxnumd.so` | 1008128 | 同 rom lib64 版 |

两库均 strip（dynsym：libxnnl 814 / libxnumd 1349）。libxnnl 段：`.rodata@0x14b00`、`.text@0x538000`(0x308880)、`.data.rel.ro@0x844008`、`.gnu_debugdata@0x848190`；vaddr=文件偏移。重定位仅 432 个 JUMP_SLOT，无指向模板区的数据重定位 → 模板经 PC 相对 ADRP+ADD 引用。[L2]

## 2. 方法/工具/关键命令

- 主机 objdump（binutils 2.40）仅 x86，**不能**反汇编 AArch64；mlvenv 无 capstone。改用 NDK：
  `tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-objdump -d rom/vendor_root/lib64/libxnnl.so`（验证可用）。
- **符号恢复**：`.gnu_debugdata@0x848190` 为 LZMA（`lzma.decompress` FORMAT_AUTO）压缩的符号表 ELF（190456B，含 .symtab 1678 符号/.strtab）。Python 解析得全部函数名+地址（存 `/tmp/q88_xnnl_syms.txt`）。[L2]
- 模板字枚举：字节级扫描 64 位字，筛 `高字节∈{0xf0,0xf1} 且 bits32-55==0 且 low32<0x30000`（NPU 模板字非 4 字节对齐，DemoAdd blob 起始 0xa85b3≡3 mod 8，故须字节步长）。[L2]

## 3. 恢复的 TMA 构造层符号（libxnnl，[L2]）

- `populateTmaDescription(MIBoxTmaLsArgs&, xnnlTensorDescriptor const*, void const*, int)`：0x60ec7c(444)/0x610f30/0x6130d8/0x614bd8/0x6164fc/0x61a2e4/0x61c290/0x61e734；模板版 `<true/false>` 0x60ee38(696)/0x60f0f0(716)（带 `xnnlValidBits_t`）。核心三次 `bl 0x571e60`（内部填充/校验），外围 `XNNLLogger::log`、`__strrchr_chk`。
- `tmaConfig(MIBoxTmaLsArgs&, xnnlDim3_t, xnnlDim3_t, TMALS_format, ulong)`：0x65659c(424)/static 0x6544e4；`tmaInit(...)`：0x670008(424)/static 0x67a67c。
- `GemmSplitMNImpl::init{In,Weight,Ew,Gwq,Out,Swiglu}TmaDesc` 0x661294–0x663ef0、`initTmmDesc(MIBoxMatmulArgs&)` 0x663ef0；`BmmSplitMNImpl::init*TmaDesc` 0x6475dc–0x649b94；`MatmulRopeQuantImpl::init*TmaDesc` 0x6717ac–0x672f00；`AttnMaskRepeatImpl::init{In,Out}TmaDesc` 0x642678/0x64297c。
- `xnnlDemoAddCheckTensor` 0x616ad8、`_GLOBAL__sub_I_demo_add.cpp` 0x6180b0（demo_add.cpp 翻译单元）。
- 类型/枚举：`MIBoxTmaLsArgs`、`MIBoxMatmulArgs`、`TMALS_format`、`TMALS_GlobalMemType/Layout`、`TMALS_LocalMemLayout`、`xnnlTensorBox`(setBoxInfo/toTensorDesc/cutTensorBox)、`xnnlDim3_t`、`xnnlValidBits_t`、`midaRWL2BNodeParams`（plan 节点参数）。[L2]
- **对比 build_tma_desc**（`tools/npu/src/xmnpu_kgraph_run.cpp:851-878`）：我方把 fmt/gid/p1/p2/p3/VA 打包成 64B plan 描述符；厂商侧 `populateTmaDescription`/`tmaConfig` 填充 `MIBoxTmaLsArgs`（plan 侧），而 f00/f10/窗口字属**内核程序模板**（见 §4），二者分层不同。[推断]

## 4. 内嵌内核模板（f00/f10/窗口字为静态模板数据，[L2]）

libxnnl 内嵌多组预编译 NPU 内核模板；libxnumd **无任何**模板字（全 0 命中）→ 模板只在 libxnnl，libxnumd 为运行时/派发。[L2]

- **DemoAdd 3-desc** @0xa85b3（112 词=896B，后接零），与 `tools/xmnpu_kernels_dense.py` DEMO_ADD_STOCK_WORDS 逐词一致。结构：A-setup→`f00A=0x1b010`(w34@0xa86c3)；B-setup→`winB=0xd2000f0100002000`(w48@0xa8733)+`f00B=0x10`(w49@0xa873b)；compute(w55-68)；C-setup→`winC=0xd2001f0100004000`(w94@0xa88a3)+`f10C=0x1006`(w95@0xa88ab)。**C_SETUP=23 词(w73-95)**。[L2]
- **stock unary** 区 0x4b5423 起 30 个 blob（f00A 间距 0x480=144 词），每个 `winC=0xd2001f0100010000` 紧邻 `f10C=0xf10000000000100c`（winC@0x4b572b→f10C@0x4b5733）。**C_SETUP=24 词，f10=0x100c，窗 0x10000**。[L2]
- **gather** f00/f10=0x1a00e @0x4e13a3/0x4e2323（另 0xec6db 区）。[L2]
- 全库 f00/f10 变体共 482 种；关键计数：`0x1700c`×60、`0x100c`×59、`0x1b010`×24、`0x1006`×3、`0x1a00e`(f00)×8/(f10)×4、`0x2501a`×18、`0x1d012`×26。**`f00B=0x10` 全库仅 1 次**（0xa873b，DemoAdd）。[L2]

## 5. f00/f10 位域（low32；bit0=0、bits5-11=0，[L2] 分解 / [推断] 语义）

字段：bits17:16(2b)、bits15:12(4b)、bit4(1b)、bits3:1(3b)。分解 (17:16,15:12,4,3:1)：
stockA`0x1700c`(1,7,0,6) stockC`0x100c`(0,1,0,6) demoA`0x1b010`(1,11,1,0) demoB`0x10`(0,0,1,0) demoC`0x1006`(0,1,0,3) gather`0x1a00e`(1,10,0,7) quantIn`0x2501a`(2,5,1,5) quantOut`0x1d012`(1,13,1,1)。[L2]

- **低字段≠box 行数**（已证，沿用 Q55）：B box1/box8 同 `f00=0x10`；gather f10 固定而 P3[1]=1..128。box 行数由 **plan P3[1]** 承载，不在 f00/f10。[L2/沿用]
- **C_SETUP 差异定位**：demoC`0x1006` vs stockC`0x100c` 仅 **bits3:1 不同（3 vs 6）**，bits17:16/15:12/4 全同（0,1,0）。二者 C 均 box=1 → bits3:1 **非 box 行数**，而是 **C 描述符 setup 模式/index**（3=3-desc DemoAdd，6=2-desc unary）。配合窗口（0x4000 vs 0x10000）与词数（23 vs 24）共同区分 C_SETUP。[推断，强]
- bits17:16 疑为描述符角色/类型（A=1/2，B/C=0）；bits15:12 疑为元素格式/类型；bit4 疑为触发/valid 位。[猜测，需探针/ISA 文档]

## 6. 窗口字（[L2] 值 / [推断] 位域）

`winB box1=0xd2000f0100002000`(1 命中)、`winC demo=0xd2001f0100004000`(1)、`winC stock=0xd2001f0100010000`(59)、`winA=0xd201ef000000001b`(46)。高 16 位 0xd200/0xd201 + 0f01/1f01/ef00 疑为角色/基址（B vs C vs A）；低 32 位为窗口大小。[推断]

- **B box8 窗 0x8000 全库 0 命中** → B box8 窗口**非静态模板**，由运行时计算/patch。[L2 缺失证据 + 推断]
- 窗口大小缩放：B box1→box8 窗 0x2000→0x8000（4×，非 8×）；C demo→stock 窗 0x4000→0x10000（4×）。公式不明（疑与 box 列×元素宽×dispatch 相关），[猜测]，需运行时描述符 dump。

## 7. C box>1 / dispatch / K 循环（静态边界）

- **库中不存在 C box>1 或 B box>1 模板**：所有内嵌模板 C 均 box=1（窗 0x4000/0x10000）、B 均 box=1（窗 0x2000）。真机观察到的 B box8/C box>1 由**运行时描述符 patch**（`populateTmaDescription`/`tmaConfig` 依 tensor box 计算窗口与 P3[1]）产生，而非选择不同静态模板。[推断，强（缺失证据）]
- dispatch 行偏移/源行选择、K 循环/累加：位于**内核程序 compute 体**（DemoAdd w55-68 的 MMA/FMA + 循环控制词）与运行时，静态库不可见其动态施加位置。[推断]
- 仅靠静态库**无法彻底解码**：f00/f10 各位精确语义、窗口字 base/size/role 切分、C box>1 是否换 f10 或仅扩窗、dispatch×K 偏移施加位置。需：①真机 dump 已知 plan 的 64B 描述符+内核词做相关；②厂商 ISA/描述符文档；③C box>1 最小探针（对比 f10/窗口是否变化）。

## 8. 与 Q55 假设对照

- 确认：低字段≠box 行数（P3[1] 承载）；f00/f10 为模板静态字；B box8 窗运行时生成。
- 否定/修正：C_SETUP 的 0x1006/0x100c 差异**不在 box 行数位**，而在 bits3:1（setup 模式 3 vs 6）。
- 未知：bits17:16/15:12/bit4 精确语义；窗口字位域切分；窗口缩放公式。

## 9. 最优先探针建议

1. **C box>1 最小探针**：固定 A/B，仅改 C box=1→2，dump 内核 f10C 与 winC——判定 C box>1 是换 f10（bits3:1 变）还是仅扩窗/P3[1]。
2. **已知 plan 描述符相关**：对已 PASS 的 B8/M8N 配置 dump 64B plan 描述符，反推 P3[1]=box 行数与窗口字 size 的函数关系。
3. **窗口字 dump**：运行时读 TMA 窗口寄存器，切分 base/size/role 位。

## 引用

- `notes/xmnpu-p2-tma-field-hypotheses.md`（Q55）、`notes/xmnpu-p2-tma-field-evidence.md`、`notes/xmnpu-p2-tma-cfg-decode.md`、`notes/xmnpu-p2-gemm-ab2b.md`、`notes/xmnpu-p2-ab2b-c8-evidence.md`、`notes/xmnpu-p2-ab2b-w4b-design.md`、`notes/xmnpu-ab2b-probe-ledger.md`。
- 参考代码：`tools/npu/src/xmnpu_kgraph_run.cpp:851-878`（build_tma_desc）、`tools/xmnpu_kernels_dense.py:60-172`（DEMO_ADD_STOCK_WORDS）。
- 复现：NDK llvm-objdump 反汇编；`.gnu_debugdata@0x848190` LZMA 解压取符号；字节级模板字扫描（脚本见任务记录，未入库）。
_主机离线只读静态逆向；未触设备、未改代码/二进制、未 push。Q88。_