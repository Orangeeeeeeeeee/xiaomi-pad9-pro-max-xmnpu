# xmnpu 通用内核执行器（xmnpu_elf_run）

从磁盘上的任意 `.mida` ELF 文件加载模块（`midaModuleLoadData`），不经过 libxnnl 的内嵌 ELF 索引/planner，直接用 raw kernel node 在真机上执行。
产物：

- 源码：`tools/npu/src/xmnpu_elf_run.cpp`
- 二进制：`tools/npu/out/xmnpu_elf_run`（aarch64 Android 35，PIE）
- 真机副本：`/data/local/tmp/fsr4_npu/xmnpu/xmnpu_elf_run`（ELF 也在同目录）

## 编译与部署

```bash
NDK="/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin"
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
"$NDK/aarch64-linux-android35-clang++" -std=c++17 -O2 -Wall -Wextra \
  -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
  -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 \
  tools/npu/src/xmnpu_elf_run.cpp -ldl -o tools/npu/out/xmnpu_elf_run
adb -s 192.168.233.158:5555 push tools/npu/out/xmnpu_elf_run /data/local/tmp/fsr4_npu/xmnpu/
```

设备端运行必须持 `.devlock` 且带 timeout（<=30s）：

```bash
adb -s 192.168.233.158:5555 shell '({ flock -x 0; cd /data/local/tmp/fsr4_npu/xmnpu; \
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/xmnpu:/vendor/lib64:/system/lib64; \
  timeout 30 ./xmnpu_elf_run --selftest; } 0< /data/local/tmp/fsr4_npu/.devlock)'
```

## 用法

```
xmnpu_elf_run --elf FILE --kernel NAME [--arg SPEC]... [options]
xmnpu_elf_run --selftest [--elf-dir DIR] [--self-kernel dqadd|dqquant|copy|demoadd]
```

`--arg`（顺序 == 内核参数顺序）：

| SPEC | 含义 |
|---|---|
| `ptr:NAME:SIZE[:init]` | 分配缓冲区（若未声明）并把 8 字节设备 VA 作为参数传入（`xparam{size=8,type=0}`） |
| `ptr:NAME` | 复用已声明缓冲区的 VA 作为参数 |
| `u32:VAL` | 4 字节内联标量（type 0） |
| `u64:VAL` | 8 字节内联标量（type 0） |
| `va:NAME` | 已声明缓冲区的 VA，按 8 字节标量传入 |
| `tma:BUF:FMT:GID:WxR` | 64 字节 TMA 描述符（type 1），`p1={W,R,1} p2={W,R,1,1} p3={W,R,1,1}` |
| `tma:BUF:FMT:GID:P1:P2:P3` | 显式维度列表（p1 3 个、p2 4 个、p3 4 个逗号分隔） |
| `raw:HEX[:TYPE]` | 原始字节结构体（type 默认 len>8?1:0） |

其他选项：`--buf NAME:SIZE[:zero|in|out]`（只分配不传参）、`--in-file NAME:PATH`、`--write NAME[:OFF]:HEX`、`--out-file NAME:PATH`、`--dump NAME[:N]`、`--dispatch/--block/--grid N[,N2,N3]`、`--shared BYTES`、`--interleave N`、`--traversal N`、`--iters N`、`--mem-flag N`（默认 5）、`--tma-tflags N`（默认 0）、`--lib PATH`、`--elf-dir DIR`、`--self-kernel NAME`、`--verbose`。

缓冲区初始化：`zero` 全 0；`in` 为确定性字节模式 `byte[i]=(i*37+11)&0xff`；`out` 为 `0x55` 哨兵（用于统计 changed 字节数）。

### 示例（已真机验证）

```bash
# copyKernel: args = (dst_va, src_va, len_bytes) 3×u64
./xmnpu_elf_run --elf ./elf07_copyKernel.elf --kernel copyKernel \
  --arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300 --dump out:64

# DemoAddKernel: args = 3×TMA(f32, gid 0/1/2, 512x1) + 3×u32
./xmnpu_elf_run --elf ./elf22_DemoAddKernel.elf --kernel DemoAddKernel \
  --buf A:2048:in --buf B:2048:in --buf C:2048:out \
  --write A:0:0000803f --write B:0:00000040 \
  --arg tma:A:3:0:512x1 --arg tma:B:3:1:512x1 --arg tma:C:3:2:512x1 \
  --arg u32:0 --arg u32:0 --arg u32:0 \
  --dispatch 1 --block 512 --shared 0x20000 --traversal 0 --dump C:32
# → C[0..3]=00 00 40 40 (3.0f), C[4..7]=00 00 70 40 (3.75f)
```

## 真机自测结果（--selftest，2026-12-17，6/6 PASS）

| 测试 | ELF | kernel | 参数 | launch 配置 | 结果 |
|---|---|---|---|---|---|
| dqadd | `elf23_DequantAdd.elf` | `DequantAdd` | 4×TMA(f32 输入/scale/bias gid0-2, f16 输出 gid3；512×R 辅助) + u32 W + u32 R + u64 qVA + u64 zVA | dispatch 1, block 128, shared 0x20000, traversal 1 | W=8 R=2 mismatches=0/16 out_changed=32 PASS |
| dqquant f32_s8 | `elf23_DequantAdd.elf` | `DequantQuant` | 4×TMA(f32/f16 in gid0, f32 scale gid1, f32 bias gid2, s8 out gid3) + u32 W + u32 R + u64 outq + u64 outzp（+ raw 标量处理见源码） | 同上 | mismatches=0/8 out_changed=16 PASS |
| dqquant f16_s8 | 同上 | `DequantQuant` | 输入 TMA fmt=2 | 同上 | PASS 0/8 |
| dqquant f32_s16 | 同上 | `DequantQuant` | 输出 TMA fmt=2, outq 为 f16 | 同上 | PASS 0/8 |
| copy | `elf07_copyKernel.elf` | `copyKernel` | dst VA, src VA, u64 len=300 | block 128, traversal 1 | mismatches=0 out_changed=298 PASS |
| demoadd | `elf22_DemoAddKernel.elf` | `DemoAddKernel` | 3×TMA(fmt=3, gid 0/1/2, 512x1) + 3×u32:0 | dispatch 1, block 512, shared 0x20000, traversal 0 | mismatches=0/512 out_changed=2048 PASS（逐 bit 校验 a+b） |

自定义 ELF 生成器验证：`/tmp/lead_xmnpu_test/single_copyKernel.elf`（1552B，仅含 copyKernel 的 `.text`/`.k_text/.k_abi/.k_info/.k_arg`/symtab 等）被 `midaModuleLoadData` 接受（rc=0），`midaModuleGetFunction("copyKernel")` rc=0，运行结果与 `elf07_copyKernel.elf` 逐字节一致（fnv64=`daa42181fdb068bb`，changed=298）。说明 loader 不要求完整原始 ELF 的额外 section/布局，只依赖内核 section 与符号表。

## 关键 ABI 细节

### 1. 初始化与加载
- `dlopen(libxnumd.so, RTLD_NOW|RTLD_GLOBAL)`（默认 `/vendor/lib64/libxnumd.so`，需 `LD_LIBRARY_PATH` 含 `/vendor/lib64:/system/lib64`）。
- `midaDeviceGet(&dev, 0, &cfg)` → 0；`cfg.type/mode/flag/count` 全 0。
- `midaStreamCreate(&stream, dev, &scfg)`，`scfg={priority=0, type=1, drm_protect=0}` → 0。
- `midaModuleLoadData(&mod, dev, elf_data, elf_size)` → 0。ELF 可来自任意文件；不需要 xnnl wrapper。
- `midaModuleGetFunction(&fn, mod, kernel_name)` → 0。

### 2. 内存
- `midaMemoryAlloc(&handle, dev, aligned_size, flag=5, 0, name)`，4KB 对齐。
- **关键**：分配后立即 `midaMemoryCacheStart(handle); midaMemoryCacheEnd(handle)` 清理 dmabuf 分配器残留脏 cache 行（已知关键修复）。
- `midaMemoryGetPtr` 得 CPU 地址，`midaMemoryGetDeviceVa` 得 40-bit 设备 VA（如 0x1000、0x2000…，小地址按 4KB 递增）。
- CPU 写前/读前 `CacheStart`、写后/读后 `CacheEnd` 包裹；launch 前对所有 buffer 做一次 `CacheEnd`。
- 释放：`midaMemoryFree(handle)`。

### 3. Raw kernel node 结构（单节点，无需 subgraph）
```c
struct xparam { void *data; uint32_t size; uint32_t type; };
struct xnode {
  uint32_t dispatchDim[3], thdblkDim[3], baseThdblkId[3], gridDim[3];
  uint32_t sharedMemBytes, reserved34;
  void *func;
  xparam *params;
  uint32_t subGridId, gridId, interleave, traversal;
};
```
序列：
`midaGraphCreate(&graph, dev)` → `midaGraphAddKernelNode(&node, graph, NULL, 0, &xnode)` → `midaGraphInstantiate(&exec, graph)` → `midaStreamLaunchGraphAsync(exec, NULL, stream)` → `midaStreamSynchronize(stream)` → `midaDeviceSynchronize(dev)` → `midaGraphExecDestroy(exec)` / `midaGraphDestroy(graph)`。
- 实测 xnode 字段：`dispatch={1,1,1}, baseThdblkId={0,0,0}, grid={1,1,1}, subGridId=0, gridId=0, interleave=1`。
- DemoAddKernel 的 `traversal=0`（xnnl 原值），其余 selftest 用 `traversal=1`；`thdblkDim` 与 `sharedMemBytes=0x20000` 按 kernel 要求设置（copy 128，DequantAdd 128，DemoAdd 512）。
- 该路径不创建 subgraph，也不使用 `midaLaunchConfig`（xnnl wrapper 的 subgraph 路径是 `midaSubgraphAddKernelNode` + `midaSubgraphInstantiate` + `midaStreamLaunchSubgraphAsync`，launch config `{cu_num=1, performance_level=0, ddr_ratio=1.0, fw_timeout=10000}`）。

### 4. 参数打包
- `xparam.data` 指向参数值的存储位置（栈/堆上），`size` 为字节数，`type`：0=内联标量/指针（`memcpy`），1=结构体（如 64B TMA 描述符）。
- 指针参数：8 字节设备 VA（type 0，size 8）。
- u32 标量：4 字节（type 0，size 4）；u64 标量：8 字节（type 0，size 8）。
- 所有参数按内核对 ABI 的声明顺序排列（`.k_arg.<name>` 每参数 2 字节；`tools/kernel_abi.py` 可读：如 copyKernel 的 `arg0..arg2` 为 `dtype=u64 size=8 hint=ptr64`，`arg3` 为 `u32 size=4`；DemoAdd 前 3 个为 TMA 结构体指针槽）。
- 特别地：**DemoAddKernel 的 6 个参数 = 3 个 TMA 描述符（type 1，size 64）+ 3 个 4 字节标量**，不是原始指针；TMA 描述符 gid 分别 0/1/2。

### 5. TMA 描述符（64 字节，与 planner 输出逐字节一致，唯独 bit22=0）
```
[0..3]  u32 word0 = (fmt&7) | (3<<3) | (gid<<5) | (1<<26) | [tflags&1 ? 0x400000 : 0]
[8..19] u16 p1[0..2], p2[0..2]
[20]    p2[3] & 0xff
[21..26] VA 40-bit: p24(va & 0xffffff) @21, p16((va>>24)&0xffff) @24
[26..31] u16 p3[0..2]
[32..33] p3[3] 重复两次
[34..39] u16 p3[0..2] 再重复一次
```
- `fmt`: 3=f32(4B), 2=f16/i16(2B), 1=i8(1B)。
- 形状映射：`p1={W,R,1}`, `p2={W,R,1,1}`, `p3={W,R,1,1}`（DemoAdd W=512 R=1 已采集验证）。
- **关键坑**：O3 固件上 word0 bit22（0x400000）必须为 0；xnnl planner 会置 1，但置 1 会导致 DequantAdd/Quant 静默不写输出。runner 默认 `--tma-tflags 0`。
- 采集证据（DemoAdd xnnl 真节点）：A(va 0x456000,gid0) word0=0x0400001b；B(0x457000,gid1) 0x0400003b；C(0x458000,gid2) 0x0400005b，即 `0x04000000 | (gid<<5) | 0x1b`，与 build_tma 输出完全一致。

### 6. 与 xnnl 内嵌路径的差异
- 内嵌路径：`xnnlCreate` → `xnnlDemoAddCreateKernel` 等 wrapper 经内部 ELF 索引查表并调用 `midaModuleLoadData` + `midaSubgraphAddKernelNode`/`midaSubgraphInstantiate`/`midaStreamLaunchSubgraphAsync`（带 launch config）。
- 文件路径：无 xnnl 依赖；直接读 ELF 文件 → `midaModuleLoadData` → `midaGraphCreate/AddKernelNode`（raw node，`midaGraphAddKernelNode`）→ `midaStreamLaunchGraphAsync`。
- 两条路径真机结果一致（同一 ELF/参数/输出；DemoAdd 数值 1+2=3、1.5+2.25=3.75 已验证）。
- 内嵌路径不需要 `--elf`，但只能跑 xnnl 内置配置的内核（且 planner 生成的 TMA 带 bit22=1，在 DequantAdd 上会静默失败）；文件路径可跑任意 ELF/kernel，参数完全由命令行控制。

## 图规模上限与自动分段（task-70，2026-12-22）

- **单次 instantiate 实测边界**：`libxnumd` 的 `midaGraphInstantiate` 有硬上限。见
  `notes/xmnpu-fsr402-fast.md` §9.1（旧 runner 探针）：compiled **7081** 节点 /
  **1,622,452** arg-bytes OK；**7082** 节点 / **1,622,560** arg-bytes FAIL；纯合成
  8000 节点单 buffer OK、多 buffer 6000 节点即崩（多个内部资源上限叠加，不做单点
  归因）。最稳的单次 instantiate 为 **≤3000 节点**；更大的 plan 必须分段执行，
  不能直接单次实例化整图。
- **runner 门控与分段**：`--no-inspect` 关闭 graph inspection（旧路径对 n=11020 分配
  `vector<void*>(n*n)` ≈1.94 GB 导致 SIGABRT）；`--split-nodes N` 把 plan 节点表按 N
  分片并逐片 instantiate。二者一起用于大图；`tools/xmnpu_e2e_model.py:2244-2247`
  在 `plan_node_count > 4096` 时自动设 `split_nodes=3000`，`:2324` 追加
  `--split-nodes 3000 --no-inspect`（已知 FSR4 安全实践）。
- **guard/preflight 预警（不替代分段）**：`tools/xmnpu_guard.py` 对
  `len(nodes) > 4096` 报不可豁免的 `WARN PLAN_LARGE_INSTANTIATE`（默认不阻断，
  `--fail-on-warn` 时 preflight rc=1）；节点数 >7081 时消息明确写超过已观测的
  libxnumd 单次 instantiate 上限，并提示用 runner 的 `--split-nodes 3000
  --no-inspect` 规避。规则详见 `notes/xmnpu-guard.md` §9.24.1；guard 不重写 plan、
  不自动加 runner 参数。
- **假阳性/限制**：>4096 的合法大图不是错误，只要 runner 分段；4096/7081 是经验边界，
  节点数之外还有 arg-bytes、buffer 数等资源限制，因此 WARN 不是“已安全”证书。实际
  设备放行仍以最小规模、持锁、timeout 的真机验证为准。

## 未解决问题 / 后续

1. DemoAddKernel 只验证了 W=512, R=1（xnnl 的 `xnnlDemoAddCreateKernel` 对 R=2/W=1024 返回 rc=1 校验失败）；其他形状/维度布局（NHWC vs NCHW 对应 `layout` 字段）未探索。
2. 参数仍需手工指定顺序与类型；尚未自动从 `.k_arg/.k_abi/.k_info` 推导参数列表（`tools/kernel_abi.py` 已有解析输出，可接入 runner 自动填充 `ptr:NAME:size` 或 `u32` 默认值）。
3. 只支持单 kernel node；多节点图、subgraph/launch config、DSMEM（`dsmem` 字段）未支持。
4. TMA 只支持对称 `p1={W,R,1}` 等简单形状；非连续 stride、>3 维、批量维度未验证。`fmt` 的含义（3/2/1）是按 DequantAdd/DemoAdd 实测归纳。
5. 其他内核（如 `elf30_gatherFloat.elf` 等）尚未用本工具验证；`elf23` 里 DequantQuant 的 `outq`/`outzp` 参数在 selftest 中按实测 ABI 传标量 VA，通用 --arg 模式未提供对应高层命令（可用 `va:`/`raw:` 组合）。
6. 错误路径（非法 ELF、未知名内核）的 loader 校验点未系统测试；lead 的生成器已证明最小 ELF 可被接受，但缺 section/符号时的具体报错码未记录。
7. 性能只有粗略 wall-clock（Launch+Sync 约 1.1–1.5 ms，含首次加载），未做纯 kernel 计时。
