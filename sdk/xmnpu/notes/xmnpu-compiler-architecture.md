# xmnpu 通用内核编译器架构总览（v1.0，2026-12-17 16:05）

> 对象：玄戒 O3 NPU（yingtian / Xiaomi Pad 9 Pro Max）的 xmnpu 自研内核工具链。
> 本文件是**当前最新总览**；各层细节见同目录专题笔记，状态速览见 `notes/xmnpu-toolchain-status.md`。
> 所有“真机”数据均指 O3 设备（adb `192.168.233.158:5555`，`su -c`，持 `/data/local/tmp/fsr4_npu/.devlock`），
> 设备时钟：NPU 440 MHz、GPU top 238.74 MHz。

## 0. 一句话状态

自建 `.mida` ELF 内核（含 TMA/tile 向量 ALU）已能被 `libxnumd.so` 加载、在 O3 NPU 上以多 block 方式逐字节正确执行；
`xmnpu_graph_compiler.py` 可把类 ONNX 的 JSON IR 编译为 `xmnpu_kgraph_run` 的 plan 并自动出 numpy 参考（fnv64 对拍），
**5 节点混合 dtype 图与 64 KB 大图真机全 MATCH**。尚未实现：conv/dwconv、量化转换（CVT/ROUND）、gather/scatter 等算子级原语，
以及部分 ISA 语义（d00 标量、mode=2、f16/u8 特殊值等）。本工具链定位是替换 FSR4.1.2 Lite 中 xnnl 的 glue/逐元素算子，
生成功耗可接受（~15 GB/s 级）的紧凑内核；xnnl 混排能力（19/19）保留用于与 xnnl conv 节点拼图。

## 1. 分层总览

```
L3  图编译器 + 测试        tools/xmnpu_graph_compiler.py（JSON IR → plan + numpy 参考）
                            tools/test_xmnpu_graph_tile.py / tools/xmnpu_kgraph_test.py
L2.5 多 block 配方          P1={W,R,1} P2={W,R,1,1} P3={W,1,1,1}, dispatchDim[0]=R, bit22=0
L2  tile 内核库             tools/xmnpu_kernels_tile.py（18 ELF）+ tools/xmnpu_kernels_alu.py（ALU 内核集）
                            f32/f16/u8 × add/sub/mul/min/max/copy；abs/not/relu/clamp/relu6/neg 等
L2' xnnl 混排（既有）       tools/npu/src/xnnl_fg4_mix.cpp + tools/npu/test_xnnl_mix.py（19/19）
L1  汇编器 / ISA 字段       tools/xmnpu_asm.py、tools/xmnpu_kernels.py、tools/xmnpu_isa.py、tools/xmnpu_decode.py
L0  ELF / ABI / loader      tools/xmnpu_elf.py、tools/xmnpu_loader.py、tools/xmnpu_elf_run.cpp、tools/xmnpu_kgraph_run.cpp
```

数据流：JSON IR →（图编译器）→ `--plan` 文本 + expected fnv64 → `xmnpu_kgraph_run`
（TMA 描述符 `arg=tma:NAME:FMT:GID[:WxR|P1:P2:P3]`，ELF 目录 `artifacts/xmnpu/tile/elfs`）
→ mida subgraph 在 NPU 上按依赖顺序执行 → 逐输出 fnv64 与 numpy 参考比对。
每个 tile 节点由 ELF 里的 `DemoAddKernel`（TMA load A/B/C → 3-buffer sync → 512-lane 向量 ALU → TMA store C）完成一行/一块。

## 2. 已实现层次与真机证据

### 2.1 L0 ELF / ABI / loader / runner
- `tools/xmnpu_elf.py`：`.mida` ELF64（e_machine=0x120）解析/构造，**64/64 既有模块 round-trip 逐字节一致**；
  节布局 `.text/.k_text/.k_abi/.k_info/.k_arg/.comment/.symtab/.shstrtab/.strtab` + DSMEM `.bss`。
  `.k_abi/.k_info/.k_arg` 字段（sreg/vreg/dsmem、GridDimEn、KernelCacheInfo、slot/dtype/mode）见 `xmnpu-elf-format.md`。
- `tools/xmnpu_loader.py`：静态复刻 `libxnumd` loader 行为（仅按节名分发、无校验和、入口=text 基址+128 对齐 k_text 偏移）；
  `notes/xmnpu-loader.md`。
- `tools/npu/src/xmnpu_elf_run.cpp`（→ `tools/npu/out/xmnpu_elf_run`）：单 ELF 运行器，`--arg ptr/u32/u64/va/tma/raw`、
  `--buf/--in-file/--write/--out-file/--dump/--dispatch/--block/--grid/--shared/--interleave/--traversal/--iters/--tma-tflags/--elf-dir/--selftest`；
  调用序列 `dlopen libxnumd → midaDeviceGet → StreamCreate → ModuleLoadData → GetFunction → midaSubgraphAddKernelNode(instantiate 前)
  → Instantiate → Stream_LaunchGraphAsync → StreamSync`；`--selftest` 6/6 PASS。
  关键 ABI：`midaMemoryAlloc flag=5` + CacheStart/End 清脏；参数 type0=inline（按 `.k_arg` 槽打包）、type1=struct（TMA 描述符/内存块）。
- `notes/xmnpu-runner.md` 记全部参数表和设备命令。

### 2.2 L1 汇编器 / ISA 字段（`xmnpu-asm.md`、`xmnpu-isa-vmem-alu.md`）
- 指令 64-bit 定长；分支 d44/d4c/d54 全为 PC 基址（`target=pc+s20`），d54 无条件；必须以 `d40/01` EXIT 结尾。
- 1 元向量：`702/b4=0a` ABS、`702/b4=05` NOT；`d20/01` MOVI sreg imm32、`d20/00` MOVI imm8（可写特殊 sreg）。
- VMEM：`0x800` load / `0x820` store；`d02/06` 读参数流；dtype `b4=30/50/00` + `b3=1/2/4`（u8/f16/f32）。
- 二元向量 `602/600`：`low=(srcB<<12)|(mode<<8)|srcA`；`mode=1` 操作 vreg（`mode=0` srcA 为 sreg 索引）。
  b4 表（已真机）：f32 `01` ADD、`00` MUL、`02` MIN、`03` MAX；f16 `01` ADD、`00` MUL、`02` MIN、`03` MAX；
  int32 `14–19` ADD、`1a` SUB、`1b–1d` MIN、`1e/1f` MAX、`30` srcA、`31` srcB、`0e–11` MUL、`0a` f32→f16x2 pack、`0c/0d` low16 pack。
- **f32 SUB 配方**：`602/14` int 加翻符号位 + `602/01`；**u8 SUB**：`602/1a`（mod 256）；u8 mul `602/0e`；
  u8 无饱和、全模 256 回绕，`602/01`+low bit22 为 `|A−B|`。**f32 SUB 也可直接 `b4=01`+low bit22（0x00402101）**（多 block 笔记侧实测）。
- **RELU/CLAMP 配方**：`d20/01 sX=imm32` + `602/03`(MAX)/`602/02`(MIN)；RELU=max(x,0)、RELU6=min(max(x,0),6)；
  700/702 只做一元，不走 602 MIN/MAX。见 `xmnpu-isa-vmem-alu.md` §10。
- 自写内核（`tools/xmnpu_kernels.py`）11 个 29/29 真机逐字节 PASS（copy/zero/fill/stride/f16/f32/memov/abs/not/branch）。
  `tools/xmnpu_kernels_alu.py` ALU 内核集（clampU8/reluU8/mulU8/subF32/negF32/reluF32/relu6F32/clampF32/relu6F16/subF16/i16Sub/packF32F16/packLow16/absF16 及 f16/i32 二元基线）真机自测通过（`asm_alu.elf` 9576 B，md5 `87eeb7f04d564dd2ab5cc35fb6c6e3cb`；早期 11 内核 11/11 PASS 记录见 `xmnpu-asm.md`；最新逐项结果以 `--selftest`/`--verify` 输出为准）；
  `xmnpu_kernels_alu3.py` 提供可复用常量/配方（clampU8/reluU8/mulU8/reluF32/relu6F32/relu6F16/subF32/negF32/subF16/relu6F16/subF16 等）。

### 2.3 L2 tile 内核库（`xmnpu-isa-tile-smem.md`、`xmnpu-kernels-alu.md`）
- 加载/存储：`a00/a20` TMA load/store（描述符布局 `0x800+slot` / `0x20800+slot`，TMA 窗口 `0x100+T`，共享内存窗口 0x20000）；
  `c00/50` low=0x800+s 与 `c00/20` low=0x20800+s 成对；`d60` 同步（`b5l=4` load-wait、`b5l=7/3` store sync）。
- dtype 表：f32 `b4=00` / `b3=04` / ALU `602` / tile 2 KB / TMA fmt 3；f16 `50/02/600/1 KB/2`；u8 `30/01/602/512 B/1`。
- `tools/xmnpu_kernels_tile.py`：以 stock `artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf` 为模板 patch 5 个 word
  （w55/57/60/62/65），生成 **18 个 ELF** `demo_add_{f32,f16,u8}_{add,sub,mul,min,max,copy}.elf`
  （元数据 sreg=32 vreg=3 dsmem=128 KB、ctrl=0x2620 mode=0x18、`.k_info` word2=7、`.k_arg` 3×8B inline TMA 描述符 + 3×u32 inline）。
- 真机自测（`tools/xmnpu_kernels_tile_test.py`）：**18/18 PASS**（512 lanes 逐元素，f32/f16/u8 add/sub/mul/min/max/copy）；
  结果 `artifacts/xmnpu/tile/results/selftest.json`、`validate_ops.json`。f16/u8 特殊值（NaN/Inf）未系统测。
- 单 tile 实测吞吐：2 KB f32 0.756 ms/launch（2.7 MB/s）、f16 0.864 ms（1.2 MB/s）、u8 0.778 ms（0.66 MB/s）；
  launch 固定开销约 0.75–1 ms，因此小 tile 必须靠多 block / 图批量摊薄。
  对照：stock unaryABSFloat 8-tile 16 KB 0.971 ms（16.9 MB/s）；copyKernel 65 KB 14.2–14.8 ms（4.4–4.6 MB/s）；
  fillKernelAB 65 KB ~7.2 ms（9.0 MB/s）。

### 2.4 L2.5 多 block 配方（`xmnpu-multiblock.md`）
- 配方：TMA 参数 **P1={W=512, R, 1}、P2={W, R, 1, 1}、P3={W, 1, 1, 1}**（**P3[1] 必须=1**，否则重复写/错位）；
  节点 `dispatchDim[0]=R`、`block=512`、`traversal=0`、`shared=0x20000`、`bit22=0`；
  runner 简写 `--arg tma:A:3:0:512,1,1:512,R,1,1:512,1,1,1`；图编译器 `arg=tma:NAME:FMT:GID:P1:P2:P3`。
- 真机验证 **17/17 PASS**（`tools/xmnpu_multiblock_test.py`，R=16..8192，32 KB..16 MB 逐字节正确，含 3 个反例预期失败）；
  结果 `artifacts/xmnpu/multiblock/results/multiblock_test.json`。
- 语义确认：`dispatchDim[0]=R`；dispatch>R 时越界行零填充写 C；`gridDim` 对 DemoAdd 无效（`.k_info` word1 的 GridDimEn=0）；
  interleave/traversal 不影响正确性。`u8 mul` 用 `602/0e`，`sub` 见 §2.2。
- 吞吐（3-buffer，稳态）：2 MB(R=1024) 1.18 ms；8 MB(R=4096) ~1.54–1.65 ms ≈ **15.3 GB/s**（单次 2.45 ms）；
  16 MB(R=8192) 3.59 ms；launch 固定 ~1 ms。对比标量 copyKernel 65 KB 14.2–14.8 ms（4.4 MB/s），提升 >20×。
  注意：这些是设备总读写口径，实际 kernel 计算被内存带宽/TMA 主导。

### 2.5 L3 图编译器 + 测试（`xmnpu-graph-compiler.md`）
- `tools/xmnpu_graph_compiler.py`：输入类 ONNX JSON IR（`inputs[{name,bytes,init:"in"|"out"|"zero"|"hex:..."}]`、
  `nodes[{op,in:[],out,len?,value?}]`、`outputs[]`），输出 `--plan` 文本（`buf NAME SIZE [in|out|zero]`、`node ID ELF KERNEL arg=...`）、
  `--expected` JSON（numpy 解释器算出的 fnv64/hex64；FNV-1a 64 offset basis `1469598103934665603`）。
  CLI：`python3 tools/xmnpu_graph_compiler.py ir.json --plan p.plan --expected e.json [--print-plan] [--find op]`。
- 原语：`OPS` 5 个（copy/zero/fill/not_u8/abs_f32，标量/单 tile 内核，`len` 语义）；
  `TILE_OPS` 14 个（`tile_{add,mul,min,max,copy}_{f32,f16,u8}`，u8 mul 排除；ELF 取 `artifacts/xmnpu/tile/elfs/demo_add_*.elf`，KERNEL=`DemoAddKernel`）。
- 图 plan 生成规则：每 tile 节点 `block=512 traversal=0 shared=0x20000` + 3 个 TMA 描述符（`arg=tma:NAME:FMT:GID[:P1:P2:P3]`，fmt 3=f32/2=f16/1=u8，
  word0=`fmt|3<<3|gid<<5|1<<26`，bit22=0）+ 3 个 `u32:0`；`len` 默认 512，`R=ceil(len/512)`；依赖由 SSA 数据流自动推导（`--in-file NAME:PATH` 灌输入）。
- 真机测试 1（`tools/test_xmnpu_graph_tile.py`）：**5 节点混合 dtype 图**（`tile_add_f32→tile_mul_f32→tile_max_f32`、`tile_add_u8`、`tile_copy_f16`，len=16384），
  graph-launch **1.406 ms**；fnv64 全 MATCH：y `2388f22cae212b83`、z `bd875969dcab2a43`、u `af5fa6c571f91d83`、v `41bb129b13ad5f83`。
- 真机测试 2（64 KB pattern，16384 元素，5 节点图）：graph-launch **1.087–1.474 ms**；fnv64 全 MATCH：
  y `0a679c42d5850383`、z `47a707c0c2a14b83`、u `613bbeb8fe8d8383`、v `9914a9b8f3bd0383`。
- 早期 4 输出 300 B IR 用例：y `29415a311410046f`、f `4ef27e096de400af`、n `d953593a07f9d823`、z `41f0541e324cbb13`（15:05 验证）。
- 说明：图编译器目前覆盖的是**逐元素 + 拷贝**型图谱；`tile_*` 已含多 block 配方（`len>512` 自动 R 行），这是“通用内核编译器”的图级闭环；
  算子级（conv/quant/gather 等）尚未接入。

### 2.6 L2' xnnl 混排（`xmnpu-xnnl-mix.md`，既有，仍有效）
- `xnnl_fg4_mix.cpp` + `test_xnnl_mix.py` **19/19 PASS**：自研 ELF 节点与 xnnl 节点同一 subgraph 按加入顺序执行、共享 arena、可读 xnnl 中间张量；
  `midaSubgraphAddKernelNode` 必须在 `Instantiate` 前调用（instantiate 后加节点 rc=0 但静默不执行）；参数顺序 `out,in,len`；artifacts 在 `artifacts/xmnpu/mix/`。
- 用途：保留给后续“xnnl conv + 自研逐元素”混合图；本阶段未把 conv 纳入自研内核。

## 3. 尚未实现 / 未解（明确清单）

**算子级（编译器还缺的能力）**
1. conv / dwconv：无自研卷积内核；tile/共享内存配方仅覆盖逐元素 + 拷贝（TMA 3-buffer 单 tile），未实现多 tile 复用、channel 维度、权重加载。
2. 量化转换（CVT/ROUND/quant/dequant）：602 的 f32→f16x2 仅 `0a`；无 f32↔f16/u8、round/floor、缩放、mul-high 等指令配方；quant 仍依赖 xnnl。
3. gather / scatter、transpose、reshape、pad、concat：未实现（xnnl 侧有 GATHER 65536 行上限、concat≥3 破坏输出等已知坑，未在自研侧处理）。
4. 归约/池化/softmax 等：无。
5. `xmnpu_graph_compiler.py` 目前是“类 ONNX 子集”的逐元素图，不支持动态 shape、广播语义（仅同长度/同字节长度）、多输入 TMA 布局之外的自定义 stride。

**ISA 未解（详见 `xmnpu-isa-vmem-alu.md` §10 / `xmnpu-multiblock.md` 未决）**
6. `d00` 标量指令全貌（部分 b4=0x21 有 OR/MAX 类效果，0x20 未解，部分 X 触发 StreamSync=14）；标量循环/地址计算的通用能力受限。
7. `600` f32 无 SUB 原生编码（用 602/14 或 b4=01+bit22 配方）；f16 SUB 配方、`600` b4=14–19 未测；f32 DIV 编码未知。
8. `602` b4=04–09、33、34 未测；`mode=2` 未解；512/524 的 `b3=0x13` 触发 StreamSync=14；4c2 未测。
9. `f16/u8` 的 NaN/Inf/饱和/舍入边界未系统测（u8 全部模 256 回绕，无饱和变体）。
10. slot≥6 参数寻址（`.k_arg` inline 仅前 6 槽可用）；`gridDim` 扩展字与 xnnl grid 关系；`W>512` tile 尺寸（当前 W 固定 512，R 扩行）。
11. `xmnpu_elf_run.cpp` 的 `WxR` 简写映射到 P3 是否有意（多 block 笔记建议修，属他人文件未改；图编译器/多 block 测试走完整 P1:P2:P3）。
12. copyin / 零拷贝：自研 runner 仍走 `--in-file` 文件拷贝 + host 侧 buffer，未做与 xnnl arena/dmabuf 的零拷贝接入；性能数据均为设备侧 kernel+launch，不含 host 拷贝。
13. 吞吐天花板：单 kernel launch ~1 ms 固定，tile 级 15 GB/s 量级；图批量仅 5 节点时 launch 占比仍高，未见跨节点融合/常驻 kernel 方案。
14. 错误处理/校验：ELF loader 无校验和，自研 ELF 若字段错误会静默跑错（依赖自测）；无版本/兼容性检查。

## 4. 工具清单（均在 `tools/`，SDK 副本在 `sdk/xmnpu/tools/`）

| 工具 | 作用 | 真机/状态 |
|---|---|---|
| `xmnpu_elf.py` | ELF 解析/构造、`--arg` 建模 | 64/64 round-trip |
| `xmnpu_asm.py` | 汇编 DSL、ELF 封装 | 内核库 29/29 |
| `xmnpu_isa.py` / `xmnpu_decode.py` | ISA 字段表/反汇编 | 工具 |
| `xmnpu_kernels.py` | 11 个基础内核（copy/zero/fill/stride/f16/f32/memov/abs/not/branch） | 29/29 PASS |
| `xmnpu_kernels_alu.py` | ALU 内核集（clampU8/reluU8/mulU8/subF32/negF32/reluF32/relu6F32/clampF32/relu6F16/subF16/i16Sub/pack*/absF16） | 真机自测通过（`--selftest`/`--verify`） |
| `xmnpu_kernels_alu3.py` | 可复用指令常量/配方 | 库 |
| `xmnpu_kernels_tile.py` | tile 内核生成（18 ELF，patch stock 模板） | 被测试引用 |
| `xmnpu_kernels_tile_test.py` | tile 单/多 block 真机自测 | 18/18 PASS |
| `xmnpu_multiblock_test.py` | 多 block 配方/吞吐自测 | 17/17 PASS |
| `xmnpu_loader.py` | loader 静态复刻 | 分析工具 |
| `verify_kernels.py` | 40 用例真机对拍（旧 11 内核） | 通过 |
| `xmnpu_kgraph_test.py` | 多内核 mida Graph 测试 | 13/13 PASS |
| `xmnpu_graph_compiler.py` | JSON IR → plan + numpy 参考 | 工具 |
| `test_xmnpu_graph_tile.py` | 5 节点混合图端到端真机测试 | 全 MATCH |
| `npu/src/xmnpu_elf_run.cpp` | 单 ELF 运行器（产物 `npu/out/xmnpu_elf_run`） | `--selftest` 6/6 |
| `npu/src/xmnpu_kgraph_run.cpp` | 多内核图运行器（产物 `npu/out/xmnpu_kgraph_run`） | 13/13 + 图测试 |
| `npu/src/xnnl_fg4_mix.cpp` + `npu/test_xnnl_mix.py` | xnnl 混排 | 19/19 PASS |

## 5. 使用示例（可复现命令）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"

# A. 生成 tile ELF 与自测（需 adb root；无设备时只 build）
python3 tools/xmnpu_kernels_tile.py build --out artifacts/xmnpu/tile/elfs
python3 tools/xmnpu_kernels_tile_test.py --serial 192.168.233.158:5555 --bench

# B. 多 block 配方与吞吐
python3 tools/xmnpu_multiblock_test.py --serial 192.168.233.158:5555 --bench --big

# C. 图编译器：JSON IR → plan + expected → 真机对拍（脚本自动编译/推送/执行）
python3 tools/test_xmnpu_graph_tile.py --serial 192.168.233.158:5555
# 手工三件套：
python3 tools/xmnpu_graph_compiler.py ir.json --plan p.plan --expected e.json --print-plan
python3 tools/npu/out/xmnpu_kgraph_run --plan p.plan --elf-dir artifacts/xmnpu/tile/elfs --elf-dir artifacts/xmnpu/kernels

# D. 单内核运行（tile 示例，512 lane）
python3 tools/npu/out/xmnpu_elf_run --elf artifacts/xmnpu/tile/elfs/demo_add_f32_add.elf --kernel DemoAddKernel \
  --buf A:2048:zero --buf B:2048:zero --buf C:2048:out --in-file A:a.bin --in-file B:b.bin \
  --arg tma:A:3:0:512x1 --arg tma:B:3:1:512x1 --arg tma:C:3:2:512x1 --arg u32:0 --arg u32:0 --arg u32:0 \
  --shared 0x20000 --dispatch 1 --block 512 --traversal 0 --out-file C:c.bin

# E. 旧 11 内核/ALU 内核自检
python3 tools/xmnpu_kernels_alu.py --selftest
python3 tools/verify_kernels.py --no-build --only copyKernel
```

说明：`xmnpu_kgraph_run` 的 `--plan` 行格式 `buf NAME SIZE [in|out|zero]` / `node ID ELF KERNEL arg=ptr:OUT arg=ptr:IN arg=u64:LEN`，
tile 节点额外 `arg=tma:NAME:FMT:GID[:WxR|P1:P2:P3]` + 3×`arg=u32:0`；runner 需在设备 `/data/local/tmp/fsr4_npu/xmnpu` 下运行
（脚本负责 push 与持锁，见各测试脚本）。

## 6. 文件/产物索引
- 设计/逆向：`notes/xmnpu-elf-format.md`、`notes/xmnpu-loader.md`、`notes/xmnpu-asm.md`、`notes/xmnpu-isa-draft.md`、
  `notes/xmnpu-isa-vmem-alu.md`（§10 ALU/CLAMP/SUB 配方）、`notes/xmnpu-kernels-alu.md`、`notes/xmnpu-isa-tile-smem.md`、
  `notes/xmnpu-tiler.md`、`notes/xmnpu-multiblock.md`、`notes/xmnpu-graph-compiler.md`、`notes/xmnpu-runner.md`、
  `notes/xmnpu-kernel-graph.md`、`notes/xmnpu-xnnl-mix.md`。
- 状态速览：`notes/xmnpu-toolchain-status.md`。
- 产物：`artifacts/xmnpu/kernels/`（asm_*.elf）、`artifacts/xmnpu/tile/{elfs,results,probes}/`（18 tile ELF、selftest JSON）、
  `artifacts/xmnpu/multiblock/results/multiblock_test.json`、`artifacts/xmnpu/kgraph/`（13 plan+logs）、`artifacts/xmnpu/mix/`。
- SDK 快照：`sdk/xmnpu/`（`README.md`、`tools/`、`src/`、`notes/`、`artifacts/`）。
