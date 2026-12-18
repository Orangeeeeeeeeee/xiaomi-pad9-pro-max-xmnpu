# xnnl 子图混入自研 ELF kernel 节点（xnnl_fg4_mix）— 已验证

日期：2026-12-17（真机：192.168.233.158:5555，O3 NPU 440MHz 默认 / CU4 PERF5，未改系统分区、未动频点）
结论：**自研 ELF kernel 可以通过 `midaModuleLoadData` + `midaModuleGetFunction` + `midaSubgraphAddKernelNode` 加入 xnnl 同一个 `midaSubgraph`，与 xnnl 的 conv/quant/gather/concat 节点在同一次 `midaSubgraphInstantiate` + `stream_launch` 中按**加入顺序**执行，并共享计划 buffer（buf0 const / buf1 arena）与自建 device buffer。`tools/npu/test_xnnl_mix.py` 19/19 用例 PASS。**

## 1. 交付物

| 文件 | 说明 |
|---|---|
| `tools/npu/src/xnnl_fg4_mix.cpp` | `xnnl_fg4_rt.cpp` 的 mix 变体（原文件未改）：在 build_ops 中按位置插入自研 ELF 节点 |
| `tools/npu/out/xnnl_fg4_mix` | 编译产物 aarch64 PIE（md5 `bc8ecd62902a30375942bd4fa6b89bee`，124224 B） |
| `tools/npu/test_xnnl_mix.py` | 一键可重复测试：build → push → flock 运行 → pull → 校验 19 用例 |
| `artifacts/xmnpu/mix/` | 证据归档：`out/`（校验用 .bin）、`logs/device_run.log`、`logs/summary.txt`、`run_device_tests.sh`、`inputs/in_ab.bin`、`manual/`（早期手工 suite: suite1-3.log/sh 与对应 out/probe） |
| 设备目录 `/data/local/tmp/fsr4_npu/mix/` | 脚本运行目录（push 的 binary/ELF/plan/input + 生成的 t*.bin） |
| 本文件 | `notes/xmnpu-xnnl-mix.md` |

真机输入/计划（来自现有工作区验证过的 golden，见 `notes/o3-npu-e2e-opt.md` §7/§9）：
- 8x12 exact slim：`tools/npu/out/xfg7e/fg6_8x12.xfg4`（27 ops / 41 tensors，input `lite_in_8x12.bin` md5 `6e648e0f…`），golden `e81e7c8f6192b756ede2b28e39fb42a4`
- 8x12 fast slim：`tools/npu/out/xfg7f/fg6_8x12.xfg4`（23 ops / 31 tensors），golden `c94366662340fa6e51fbacd9ceb91b94`
- 16x16 exact slim：`tools/npu/out/xfg7e/fg6_16x16.xfg4`（27 ops / 41 tensors，input `lite_in_16x16.bin` md5 `18af46d2…`），golden `a4f89a922ff727571a4e28caec97159e`
- 自研 ELF（`artifacts/xmnpu/kernels/`，当前版本）：`asm_kernels.elf`（8816 B，md5 `41a27f10e3e093957c531240f5a0ad6c`，含 `fillKernelAB`/`fillKernelA5`/`zeroKernel`/`stride*` 等；`tools/xmnpu_kernels.py::KERNEL_META`）；`asm_copyKernel.elf`（1560 B，md5 `90a5bb88047dd26c43515efb58b6c4c0`，`copyKernel`）。参数顺序均为 **`out,in,len`**（arg0=out device VA，arg1=in 未用但给合法 VA，arg2=len 字节数 8B 标量）。

## 2. 编译

```
cd /vol1/1000/DeepSeek 工作区/小米Pad项目
NDK=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin
$NDK/aarch64-linux-android35-clang++ -std=c++17 -O3 -fPIE -pie \
  -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined \
  -Wl,-rpath,/vendor/lib64:/system/lib64 \
  tools/npu/src/xnnl_fg4_mix.cpp -o tools/npu/out/xnnl_fg4_mix
```
（由 `tools/npu/test_xnnl_mix.py` 自动执行；重编结果与设备上 binary md5 一致。）

## 3. API 调用顺序与 ABI（实测可用）

`xnnl_fg4_mix.cpp` 中 setup 实际顺序（括号为 `xnnl_fg4_rt.cpp` 原有流程，未改）：

1. `midaDeviceGet` → `midaXnnlCreate` → `midaStreamCreate`
2. 用 `midaMemoryAlloc` 分配并初始化 plan 的 buf0(const)/buf1(arena)（`midaMemoryPtr`/`midaMemoryGetVA`），以及可选 `--mbuf NAME:SIZE[:INIT]` 额外 device buffer（同一个 `R.dev`）
3. 用 xnnl conv reorder 准备权重（`init_conv`）
4. `midaSubgraphCreate(&sub, dev, nullptr)`（xnnl 与自研节点共用这一个 sub）
5. **`build_ops`：按顺序向 `sub` 添加所有节点**
   - xnnl 节点：`xnnlConvCreateGraph` / `xnnlQuantize` / `xnnlGather` / `xnnlConcat` 等，均传同一个 `sub`
   - 自研节点（`add_mix_node`，在 `begin`/`after:N`/`end` 位置插入）：
     ```
     read ELF bytes
     midaModuleLoadData(&mod, dev, elf_bytes, size);        // rc=0
     midaModuleGetFunction(&fn, mod, "fillKernelAB");       // rc=0
     // 构造 midaKernelParams 数组（每参数 {data,&8B或4B值,size,type=0}）
     // 填 midaKernelNodeParams np（0x58B）；np.func=fn; np.params=数组;
     midaSubgraphAddKernelNode(&node, sub, /*w2*/0, &np);   // rc=0
     ```
     模块 `mod` 保留到运行结束（`R.keep_mods`，不卸载）；params 数组与标量值只在 `midaSubgraphAddKernelNode` 调用期间存活（loader 会拷贝参数值进节点，实测函数返回后释放数组无问题）。
6. `midaSubgraphInstantiate(&exec, sub, &eparams)`（`eparams` 零初始化：l2bSize/vaSize/regFenceFlag=0，与 xnnl_fg4_rt 相同）
7. host 写 input（`midaMemoryCacheStart/End` 包裹）→ `stream_launch(&exec, &lc, stream)`（cu_num=4, perf=5, ddr=1.0, fw_timeout=10000, name=`fsr412_lite_fg4`）→ `stream_sync`
8. host 读 output / mbuf（同样用 `midaMemoryCacheStart/End`）并落盘

`midaKernelNodeParams`（0x58 B，布局与 `xmnpu_elf_run.cpp` / `notes/xmnpu-loader.md` §4 一致，xnnl conv 路径反汇编核对过 `func@+0x38, params@+0x40`）：

| off | 字段 | mix 默认值 |
|---|---|---|
| 0x00 | `uint32 dispatchDim[3]` | 1,1,1（env `MIX_DISPATCH`） |
| 0x0c | `uint32 thdblkDim[3]` | 128,1,1（env `MIX_BLOCK`） |
| 0x18 | `uint32 baseThdblkId[3]` | 0,0,0 |
| 0x24 | `uint32 gridDim[3]` | 1,1,1（env `MIX_GRID`） |
| 0x30 | `uint32 sharedMemBytes` | 0x20000（128 KiB，env `MIX_SHARED`） |
| 0x34 | `uint32 reserved34` | 0 |
| 0x38 | `void *func` | `midaModuleGetFunction` 返回 |
| 0x40 | `midaKernelParams *params` | 参数数组指针 |
| 0x48 | `uint32 subGridId` | 0（env `MIX_SUBGRID`） |
| 0x4c | `uint32 gridId` | 0（env `MIX_GRIDID`） |
| 0x50 | `uint32 interleave` | 1（env `MIX_INTERLEAVE`） |
| 0x54 | `uint32 traversal` | 1（env `MIX_TRAVERSAL`） |

参数数组元素 `midaKernelParams {void *data; uint32_t size; uint32_t type;}`：
- `type=0`（inline scalar）：`size=8` 时 `data` 指向 8B 值（device VA 或 u64 标量）；`size=4` 对应 `u32:` 标量（本测试的 fill/copy/zero 全用 8B，`u:` 形式）
- **没有 numParams 字段**；参数个数由 ELF 的 `.k_arg` 决定（加载器 ParamsCheck 要求数组长度匹配）
- `--node POS:ELF:KERNEL:ARGS` 的 ARGS 以 `;` 分隔：`u:<val>`（8B 标量）、`u32:<val>`（4B 标量）、`t:<tensor id|name>`（buf.va + tensor.off）、`b:<buf id>[:off]`、`m:<mbuf name>[:off]`；POS=`begin`（所有 xnnl 节点前）| `after:N`（xnnl op N 之后、op N+1 之前，N 按 plan json ops 的 0-based 下标）| `end`（所有 xnnl 节点后、instantiate 前）。同位置多节点按命令行出现顺序添加。

## 4. 设备证据（19/19 PASS；完整日志 `artifacts/xmnpu/mix/logs/device_run.log` / `summary.txt`）

| 用例 | 配置 | 结果 |
|---|---|---|
| t01 | exact 8x12 基线（无 mix） | out `e81e7c8f…` = golden，launch=0 |
| t02 | exact 8x12 + `end` `fillKernelAB(probe,1024)` | probe 全 0xAB；mix_added=1；out golden |
| t03 | exact 8x12 + `begin` `fillKernelAB(x0=t:1,1536)`，input 用原始 `in_8x12` | out `83bad140b25b3bbb770babf232f86e80` |
| t04 | 无 mix，input 用全 0xAB 的 `in_ab.bin` | out `83bad140…` == t03 → **mix 节点在 xnnl 节点前执行，xnnl 读到了它写的 x0** |
| t05 | exact 8x12 + `end` `copyKernel(probe←out=t:6,1536)` | probe md5 == out md5 == `e81e7c8f…` golden → **mix 节点在 xnnl 节点后执行并读到输出** |
| t06 | exact 8x12 + `after:23` `zeroKernel(idx_d2s=t:40,192)`（op24 GATHER 之前） | out `f0904496330a959e43c7a646804fe61d` ≠ golden（gather 读到被清零的索引） |
| t07 | exact 8x12 + `after:24` `zeroKernel(idx_d2s=t:40,192)`（op24 GATHER 之后） | out golden → **节点精确按加入顺序插在两个 xnnl 节点之间执行** |
| t08 | 多 ELF/多 kernel 链：`begin fillAB(a)` → `after:5 copy(b←a)`(asm_copyKernel.elf) → `after:10 fillA5(a)`(asm_kernels.elf) → `end copy(c←a)` | a=0xA5×256, b=0xAB×256, c=0xA5×256（顺序反转则 b/c 对调）；out golden；mix_added=4 |
| t09 | 同位置 `end` 两节点：先 `fillAB(probe)` 后 `copy(p2←probe)` | p2 全 0xAB → 同位置保持加入顺序 |
| t10 | `--node end:asm_kernels.elf:noSuchKernel:…` | `midaModuleGetFunction -> rc=1 fn=0`，无 launch，进程 rc=2 |
| t11 | `--post-node`（在 `midaSubgraphInstantiate` 之后调 `midaSubgraphAddKernelNode`，`--run-if-add-failed`） | **AddKernelNode 返回 rc=0、launch=0、out golden，但 probe 保持初始 0x55（节点未执行）** |
| t18 | exact 8x12 + `after:2` `copy(mid←m1_h=t:9,6144)` | mid md5 `5c4e3a4fb0074a5de0b0473bc2ffa14a`（59 种字节，非初始 0x55），out golden → 可读 xnnl 中间张量 |
| t12/t13 | fast slim 8x12 基线 / `end copy(probe←t:6,1536)` | out `c94366662340fa6e51fbacd9ceb91b94` == golden（fast），probe == out |
| t14/t15 | 16x16 exact 基线 / `end copy(probe←t:6,4096)` | out `a4f89a922ff727571a4e28caec97159e` == golden，probe == out |
| t16/t17 | 16x16 + `after:23`/`after:24` `zeroKernel(idx_d2s,512)` + `end copy` | after:23 → out `e83755cc183ce76d5dd23b58e06c1920` ≠ golden（probe==out）；after:24 → golden（probe==out）→ 16x16 同样证明顺序 |
| t19 | `XNNLFG_PREFIX=0`（不建任何 xnnl 节点）+ `end fillKernelAB(probe,1024)` | probe 全 0xAB，launch=0，mix_added=1 → **子图里只有自研节点也能正常 instantiate/launch** |

样例日志（t05）：
```
### t05_end_copy_out
[mix] mbuf probe bytes=1536 va=0x46e000 init=0x55
[mix] midaModuleLoadData(asm_copyKernel.elf, 1560 B) -> rc=0 mod=0xb40000745b40fad0
[mix] midaModuleGetFunction(copyKernel) -> rc=0 fn=0xb40000752b426830
[mix] add kernel node kernel=copyKernel args=[0x46e000,0x46bc00,0x600] dispatch=1,1,1 thdblk=128,1,1 grid=1,1,1 shared=131072 interleave=1 traversal=1 w2=0
[mix] midaSubgraphAddKernelNode -> rc=0 node=0xb40000752b425de0
xnnl_fg4_rt: launch=0 run=1.2 ms | ... | bufs=2 tensors=41 convs=19 ops=27 ... | H=8 W=12 H0=8 | ...
[mix] summary: mix_added=1 mix_add_fail=0 nodes=1 mbufs=1
rc=0
```
（args: `0x46e000`=probe VA, `0x46bc00`=buf1+t:6.off(3072), `0x600`=1536）

样例日志（t11，instantiate 后加节点）：
```
### t11_post_inst_node
[mix] mbuf probe bytes=256 va=0x46e000 init=0x55
[mix] POST-INSTANTIATE add attempt: kernel=fillKernelAB
[mix] midaModuleLoadData(asm_kernels.elf, 8816 B) -> rc=0 mod=0xb400007571613030
[mix] midaModuleGetFunction(fillKernelAB) -> rc=0 fn=0xb4000076d1622e90
[mix] add kernel node kernel=fillKernelAB args=[0x46e000,0x46e000,0x100] ... w2=0
[mix] midaSubgraphAddKernelNode -> rc=0 node=0xb4000076d1626170
xnnl_fg4_rt: launch=0 run=0.9 ms | ...
[mix] summary: mix_added=1 mix_add_fail=0 nodes=1 mbufs=1
rc=0
```
（随后 probe 文件仍为 0x55×256：该节点未进入已实例化的 exec）

结论：**子图节点按加入顺序执行（插入序），没有额外的依赖图重排**；自研节点与 xnnl 节点之间无需手动 barrier（xnnl conv 自身在 conv 后带 barrier 节点，实测 after:23/24、begin/end、多 ELF 链均按序）。注意这与 `xmnpu-kernel-graph.md` 的 Graph 模式结论一致（Graph 模式同 buffer hazard 可自动保序；mix 场景直接用加入顺序即可）。

## 5. 坑（实测踩过/确认）

1. **参数 arg0=out VA**：fill/copy/zero 的 ABI 是 `out,in,len`。最初把 `u:0` 放在 arg0 → 内核向地址 0 写 0xAB，`stream_launch` 超时（launch=10）且设备挂起。每次跑之前检查日志 `args=[…]` 第一项应等于目标 buffer VA。
2. **必须在 `midaSubgraphInstantiate` 之前 `midaSubgraphAddKernelNode`**：instantiate 之后调用返回 **rc=0** 且 launch 也正常，但节点**不会执行**（静默忽略，t11）。没有补救；要改子图必须重建 sub 再 instantiate。`--run-if-add-failed` 只对 post-node 路径有意义。
3. **ELF/路径相对 cwd**：设备上必须 `cd` 到 ELF/plan/input 所在目录运行（或写绝对路径）；测试脚本统一在 `/data/local/tmp/fsr4_npu/mix/` 下。
4. **len 按 plan/tensor 实际字节数**：idx_d2s 在 8x12 是 192B、16x16 是 512B；x0/out 8x12=1536B、16x16=4096B；m1_h(t:9)=6144B。写错长度（如 16x16 只清 192B）不会崩但只改一部分，结论会含糊。
5. **arena 张量内存复用**：中间张量只在其 producer 之后、被后续 op 覆写之前有效（如 t:9 m1_h 在 after:2 有效，到 end 已被覆写）；读中间结果必须在紧邻位置 copy 出来（t18），不能放 end。
6. **设备 shell 引号**：`su -c "({ flock -x 0; ...; } 0< .devlock)"` 里 `--node` 的值含 `;`，外层设备 shell 会剥掉 `su -c "…"` 的双引号，所以节点 spec 在 su 字符串里需要再加引号（或在 `.sh` 脚本里写单引号）。测试脚本把命令写进 `run_device_tests.sh` 后 `sh` 执行，规避该问题。
7. **cache 一致性**：自研节点写/读 device buffer 后，host 侧访问（初始化或回读 mbuf）要用 `midaMemoryCacheStart/End` 包裹（源码在 mbuf init 与 dump 处已做，`midaMemoryPtr` 拿 CPU 指针）。
8. **w2 传 0**：与 xnnl 节点一致（`midaSubgraphAddKernelNode(&node, sub, 0, &np)`）。w2 是 subgraph 的第二节点槽索引（xnnl 的 quant 在某些路径用非 0；mix 不需要）。
9. **fast plan 结构不同**：8x12 fast 只有 23 ops / 31 tensors；`after:N` 的 N 是对应 plan 的 op 下标（0-based），N 超过 op 数时节点不会被加入（循环不匹配，静默）。fast plan 只在 `end` 位置验证（t13）。
10. **16x16 golden 输入**：用 `tools/npu/out/lite_in_16x16.bin`（md5 `18af46d2…`）→ `a4f89a92…`；`tools/npu/out/_in_16x16.bin`（md5 `987d3802…`）会得到 `c8506862…`，不是 golden。
11. **ELF 版本**：会话中 `artifacts/xmnpu/kernels/asm_kernels.elf` 更新为 8816 B（含全部符号，md5 `41a27f10…`），设备上旧 7248 B 副本已被测试脚本覆盖；两者功能一致（fill/copy/zero 均正常）。

## 6. 复现

```
python3 tools/npu/test_xnnl_mix.py            # build + push + flock 运行 + pull + 19 项校验
python3 tools/npu/test_xnnl_mix.py --no-build # 复用已编译 binary
```
脚本输出示例：`==== 19/19 PASS ====`；日志写 `artifacts/xmnpu/mix/logs/device_run.log`、`summary.txt`，输出文件写 `artifacts/xmnpu/mix/out/t*.bin`。

手工单次（持锁）：
```
adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_fg4_mix /data/local/tmp/fsr4_npu/mix/
# 并把 asm_kernels.elf / fg6_8x12.xfg4 / in_8x12.bin 推到同目录
adb -s 192.168.233.158:5555 shell 'su -c "({ flock -x 0; cd /data/local/tmp/fsr4_npu/mix; export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; timeout 30 ./xnnl_fg4_mix --plan fg6_8x12.xfg4 --input in_8x12.bin --output out.bin --mbuf probe:1024:0x55 --mbuf-file probe:probe.bin --node \"end:asm_kernels.elf:fillKernelAB:m:probe;m:probe;u:1024\"; echo rc=\$?; } 0< /data/local/tmp/fsr4_npu/.devlock)"'
```
（单行命令里节点 spec 用 `\"…\"` 转义，或直接使用 `run_device_tests.sh`。）

## 7. 下一步建议

- 用自研节点替换/补充 xnnl 现有算子短板：如 3 输入 concat 的 scratch 拆分（源码中已注明 xnnl 3-input concat 后建任何 conv 会破坏其输出）、输入 padding/零填充、中间 cast/quant、输出裁剪/转换/统计等，都可在 instantiate 前插入同 sub。
- 可直接复用 xnnl 的 conv 输出 buffer 给自研 kernel（`t:6`/`t:9` 已验证共享可见），用于把 post 处理并入 NPU 图，减少 GPU/host 回读。
- 性能：当前自研节点沿用 1 block×128 threads、128KiB sharedMem 的默认参数，整图 launch 仍 0.9–1.4ms（相对 xnnl 基线仅 +0~0.3ms）；需按 kernel 调整 `MIX_*`（dispatch/grid/thdblk/shared）或 kernel 内并行。混合节点未改变 xnnl run 时间量级。
- instantiate 后不能追加节点（静默不执行）；若需要动态图需重建 sub + instantiate。
