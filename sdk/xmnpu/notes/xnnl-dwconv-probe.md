# xnnlConvCreateGraph depthwise / stride2 深度卷积真机验证（玄戒 O3, libxnnl）

日期：2026-12-17
相关：`notes/xnnl-reverse.md`、`notes/xnnl-conv-abi.md`、`notes/xnnpu-conv-feasibility.md`
探针源码：`tools/npu/src/xnnl_dwconv_probe.cpp`（由 `xnnl_conv_probe.cpp` 扩展，支持 `--dtype f16|i8|f32`、`--group/--stride/--dilation/--pad/--kh/--kw/--oc`；真机二进制 `/data/local/tmp/fsr4_npu/xnnl_dwconv_probe`）

## 0. 结论速览

1. **depthwise 3x3 f16 走 xnnl 不可执行**。Lead 的 `--group 16 --dtype f16` 返回 `xnnlConvCreateGraph -> 2`，根因是 dwconv paramCheck（`sub_58caa0`）的 dtype 检查：`dwconv.cpp:57` `condition: inputDesc_->dataType != XNNL_DATA_FLOAT`（weight 行 59、output 行 61 同类检查）。**dwconv 路径只接受 FLOAT(0) 输入/权重/输出**，无法靠改 weight dims/layout/stride/pad 绕过。
2. 改成 f32 描述符后 `xnnlConvCreateGraph` 能返回 0（shape 合适时），但**结果不可用**：3x3 输出为随机垃圾（bad≈4070/4096），且 host **永远不会选择 3x3/general 深度卷积内核**（policy 仅按 OC、stride 选 `dwConvOptiK1x1C128` / `dwConvOptiK1x1C256` / `dwConvOptiK1x1Stride2`，不读 KH/KW/pad；`dwConvGeneral` 在 libxnnl 中无任何代码 xref）。
3. **f32 1x1 depthwise 的 create=0 配方**（仅供参考）：layout NHWC，input dims `{N,H,W,C}`，weight dims `{OC,1,1,1}`（WIC=1），group=C，stride=1，pad=0，dtype FLOAT。探针 `PROBE_WDIM3=1` 时曾**有一次** bit-exact（maxdiff=0，bad=0/4096，nonzero=4095/4096），但随后 14+ 次同命令全部为随机垃圾（bad≈2487–3995/4096，值达 1e38）——**不可依赖**，同一进程外重跑即失败，说明该路径参数/TMA 构造存在未初始化或对内存布局敏感的问题。
4. **stride2 depthwise 不可执行**：f32 1x1/3x3、H=W=16/64/128/256、C=16，以及 C=128 32x32，全部 `xnnlConvCreateGraph -> 3`。失败在 policy 的 tiling 搜索：日志 `[dwconv.cpp:278]: condition: wPerWarp == 0` → `[dwconv.cpp:660]: condition: policyFuncOptimal()` → `[conv.cpp:1325]: xnnl error! xnnl status: 3`。
5. 如要使用 depthwise，只能走**裸 mida kernel-node**：内核 `dwConvGeneral`（elf25，19 参）确实内嵌在 libxnnl 的 ELF 数据里，但 xnnl 图 API 没有选择它的代码；或把 depthwise 降级为普通 conv / 1x1 conv 处理。

## 1. 静态证据

### 1.1 入口与状态码来源（`artifacts/xnnl/disasm/xnnlConvCreateGraph.txt`）

`xnnlConvCreateGraph` = 0x58ba2c，12 个 API 参数：
```
xnnlConvCreateGraph(handle, subgraph, uint32 l2bMaxSize,
                    convDesc, inDesc, inDataVA, wDesc, wDataVA,
                    eplDesc, eplDataVA, outDesc, outDataVA)
```
函数内分支：
- `convDesc->group`（`*(u32*)(convDesc+0x28)`，由 `xnnlSetConvDescriptor` 写入，见 1.2）`< 2` → 普通 conv 路径 0x58bcb0。
- `group >= 2`：比较 group 与 input dims[3]（C，代码 `[x4]->[0]->[0xc]`）；**相等** → dwconv 路径 0x58baf0；不相等 → 仍走普通 conv 路径（会在普通 conv validator 里因 `group != 1` 报错）。
- dwconv 路径调用链（成功状态码）：
  - `sub_58caa0(ctx, 1)` = `paramCheck`（dwconv.cpp）
  - `sub_58d13c(ctx, 1)` = `policyFuncOptimal`（dwconv.cpp，0x137c 字节）
  - `sub_58e4b8(ctx)` = `createGraphOptimal`（dwconv.cpp，构建/提交 kernel node）
- 状态码判定：`xnnlConvCreateGraph -> 2` 来自 `sub_58caa0` 返回 2；`-> 3` 来自 `sub_58d13c` 返回 3。每个失败点都有 `XNNL_ENTER + XNNL_EXIT` 日志（conv.cpp:0x52c–0x535）。

### 1.2 `xnnlSetConvDescriptor` 字段布局（0x586494–0x5864d0）

```
desc+0x00 = nbDims?（xnnlCreateConvDescriptor 清零）
desc+0x08 = kernelSize 指针（arg2）
desc+0x10 = pad 指针（arg3）
desc+0x18 = stride 指针（arg4）
desc+0x20 = dilation 指针（arg5）
desc+0x28 = group（arg6, u32）
desc+0x2c = 标志字节（arg7）
desc+0x30 = u32（arg8, 栈参数）
desc+0x34 = 标志字节（arg9, 栈参数）
```
探针 `xnnlSetConvDescriptor(cd, 4, ks, padv, strv, dilv, group, 0, 0, 0)` 的参数顺序与上面一致（`pad@+0x10`, `stride@+0x18`, `dilation@+0x20`）。

### 1.3 dwconv `paramCheck`（`sub_58caa0`）关键检查

```
dwconv.cpp:0x39  inputDesc_->dataType  != XNNL_DATA_FLOAT  -> status 2
dwconv.cpp:0x3b  weightDesc_->dataType != XNNL_DATA_FLOAT  -> status 2
dwconv.cpp:0x3d  outputDesc_->dataType != XNNL_DATA_FLOAT  -> status 2
```
此外还校验：input rank 4、output rank 4；不校验 weight rank/dims（后面照常把 `weight->dims[1]`、`[2]` 当 KH、KW 拷贝到 ctx）。随后拷贝到 ctx：
```
ctx+0x1cc=N, +0x1d0=H, +0x1d4=W, +0x1d8=KH, +0x1dc=KW,
+0x1e0=OH, +0x1e4=OW, +0x1e8=OC,
+0x1ec=convDesc+0x18[0] (strideH), +0x1f0=[1] (strideW),
+0x1f4=convDesc+0x10[0] (padH),    +0x1f8=[1] (padW),
+0x1fc=convDesc+0x20[0] (dilH),    +0x200=[1] (dilW)
```
输出尺寸校验（`OH=(H+2*padH-(KH-1)*dilH-1)/strideH+1` 等）也在此函数内。

**因此 f16 失败与权重 dims/布局无关**：paramCheck 在第 57 行直接拒绝任何非 FLOAT 的 input（然后 weight/output）。唯一绕过方式是改用 FLOAT 描述符（`--dtype f32`）。

### 1.4 `policyFuncOptimal`（`sub_58d13c`, 0x58d13c–0x58e4b8）与内核选择

- 常量 `THREAD_PER_TB = 512`；`wPerWarp = 512 / OC`；若 `512 % OC != 0` → `unsupported THREAD_PER_TB=%d c_=%d`。
- 小 shape 分支：`OH*OW < 32768 && strideH==1 && strideW==1` 时 `[ctx+0x228]=1, [ctx+0x22c]=OH*OW, [ctx+0x230]=w10, [ctx+0x234]=w8, [ctx+0x238]=repeatChn=(128/OC)`（实测 OC=16→8、32→4、128→1、8→16）。另一分支（general）有 `[ctx+0x22c]=...`、`[ctx+0x228]=...`、`[ctx+0x230]`、`[ctx+0x234]`、`[ctx+0x238]=1` 等写入。
- 内层 tiling 搜索（当前 stride==1 分支也可进入循环，stride2 直接落入失败）：反复把 `wPerWarp` 从 32 减半（32,16,8,4,2,1）尝试 `ohPerTB/ihPerTB`（日志 `ohPerTB=0 ihPerTB=-1`）；若 `wPerWarp==0` → 日志 `dwconv.cpp:278 condition: wPerWarp == 0`，函数返回 3。
- 内核名选择（0x58e314 附近）：
  - `strideH == 1 && strideW == 1`：`OC < 0x81` → `"dwConvOptiK1x1C128"`；否则 `"dwConvOptiK1x1C256"`
  - 否则：`"dwConvOptiK1x1Stride2"`
  - 结果写入 `ctx+0xa0`（std::string），后续 `sub_58e4b8` 用 `ctx+0xb0` 拿该串去 `sub_5765d8`（`midaModuleGetFunction` 封装）取函数句柄。
- **policy 不读取 KH/KW、pad、dilation**（只读 stride、OC、OH/OW/C 等）；也**没有任何分支选择 `dwConvGeneral`**。全库字符串中 `dwConvGeneral` 只出现在内嵌 ELF 节名（`.k_text.dwConvGeneral` 等）和名表，没有代码 xref。

### 1.5 `createGraphOptimal`（`sub_58e4b8`）参数构造（摘要）

- 上下文布局（ctx=sp+0x48）：`+0x148=handle, +0x150=subgraph, +0x158=convDesc, +0x160=inDataVA, +0x168=outDataVA, +0x170=wDataVA, +0x178=eplDataVA, +0x180=graph_manager`；参数区见 1.3；`+0x1c8=maxL2bBytes`；`+0x260` 为 0x78B 的分配记录 vector（+0x20=size，+0x30=L2B VA，+0x38..+0x78=64B TMA 描述符）；`+0x278/+0x280` 为 0x18B 分组 vector（内含 action 0x78B 元素）。
- 遍历 `ctx+0x260` 与 `ctx+0x278` 内的 action：用 `sub_562e80`（graph_manager 分配 L2B，日志 `allocate size is %lu`）拿 L2B 地址 → 清零 64B 栈结构，用 `sub_588aec` 生成 64B TMA 描述符并拷入 `el+0x38..0x78`；`sub_588aec` 经 `sub_576df0` 调 UmdWrapper `[wrapper+0x128]`，即 libxnumd 的 **`MIBoxTmaLsArgsInit`（0x85fbc）**。
- action 日志（dwconv.cpp:0x1d0）：`action=%d tileH=%d tileW=%d oriH=%d oriW=%d dataSize=%d subgridSize=%d`。
- 节点参数（栈 x29-0xb0 = `midaKernelNodeParams`）：
  ```
  dispatchDim[3]@0x00, thdblkDim[3]@0x0c, baseThdblkId[3]@0x18,
  gridDim[3]@0x24, sharedMemBytes@0x30, func@0x38, params@0x40,
  subGridId@0x48, gridId@0x4c, interleave@0x50, traversal@0x54
  ```
  字段来自 `ctx+0xb8..0xdc`（thdblkDim/gridDim 等，policy 已写）以及 `baseThdblkIdY=[x29-0xbc]`。29 个内核参数槽：0..3=outDataVA/inDataVA/wDataVA/eplDataVA；4=convDesc+0x30 转 float 的 padVal；5..24=ctx 各维度/stride/pad/dil/OC/dispatch 字段；25..28=4 个 64B TMA 描述符（type=1,size=64）。
- 参数字面量来自 rodata：`0x45958`={8,0}（u64 标量）、`0x45bd8`={4,0}（u32 标量）、`0x45aa0`={64,1}（TMA 结构）。`d8` 并非未初始化：0x58e698 `movi v8.2s,#1` 给出 `{1,1}`。
- 成功时 `sub_5755d8(wrapper=0x848c58, out=&x29-0xe0, sub=ctx+0x150, 0, nodeParams)` 调 UmdWrapper `[wrapper+0x20]` = `midaSubgraphAddKernelNode`；日志 `[%d] dispatchDim=%d,%d,%d baseThdblkIdY=%d`（dwconv.cpp:0x256）。

### 1.6 dwconv 内核 ABI（elf25）

| 内核 | 参数个数 | 参数类型序列 | 备注 |
|---|---|---|---|
| dwConvGeneral | 19 | 4×u64 + 15×u32 | 全部 mode=mem；**无 xnnl 代码选择** |
| dwConvOptiK1x1C128 | 29 | 4×u64 + 21×u32 + 4×u64 | 全部 mode=mem；policy 选它（OC<129） |
| dwConvOptiK1x1C256 | 29 | 同上 | policy 选它（OC>128） |
| dwConvOptiK1x1Stride2 | 29 | 同上 | policy 选它（stride!=1，但当前 tiling 直接失败） |

## 2. 真机实验（设备 192.168.233.158:5555，root，flock 锁）

通用前缀：
```
adb -s 192.168.233.158:5555 shell 'su -c "(flock -x 0; export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/vendor/lib64:/system/lib64; P=/data/local/tmp/fsr4_npu/xnnl_dwconv_probe; ... ) 0< /data/local/tmp/fsr4_npu/.devlock"'
```

### 2.1 f16 group=16（复现 Lead）
```
P --h 16 --w 16 --c 16 --oc 16 --kh 3 --kw 3 --stride 1 --pad 1 --group 16 --dtype f16
=> xnnlConvCreateGraph -> 2
```
logcat 过滤 `XNNL`：`E [XNNL] [dwconv.cpp:57]:xnnl error! condition: inputDesc_->dataType != XNNL_DATA_FLOAT`（说明：f16 的 3x3 并非在 policy 阶段才失败，而是在 dwconv paramCheck 第 57 行即被拒绝；改权重 dims/布局无效）。

### 2.2 f32 depthwise（`--dtype f32`，权重 dims 默认 `{OC,KH,KW,C}`；`PROBE_WDIM3=1` 时末维=1）

| 配置 | CreateGraph | 结果 |
|---|---|---|
| H=W=16 C=16 OC=16 1x1 pad0 s1 WIC=1 | 0 | 首次 bit-exact（maxdiff=0，bad=0/4096，nonzero=4095/4096）；随后 14+ 次全部垃圾（bad≈2487–3995/4096，值 1e36–1e38） |
| 同上，WIC=16（权重 `{16,1,1,16}`） | 0 | 结果错误：got[c]=in[c]*w[c]（读到的是前 16 个权重而非 `w[oc*16+c]`），说明内核按每通道 1 个权重寻址；应传 `{OC,1,1,1}` |
| H=W=16 C=16 OC=16 3x3 pad1 s1 WIC=1 | 0 | 垃圾（bad=4070/4096） |
| H=W=64 C=16 OC=16 1x1/3x3 | 0 | 垃圾/部分写（大量 0 与 ~1e38） |
| 16x32 / 32x16 / 32x32 C=16；C=32/128/8；3x3、5x5、pad 變体 | 0 | 垃圾 |
| 输出 dtype 改 HALF（`PROBE_OUT_DTYPE=1`） | 2 | dwconv 要求 output 也是 FLOAT |

结论：f32 1x1 WIC=1 是唯一在唯一一次运行中 bit-exact 的配置；无法复现，说明 host 的 dwconv 参数/TMA 构造存在未初始化或对内存布局敏感的问题，不能用于生产。

### 2.3 stride2

| 配置 | CreateGraph |
|---|---|
| f32 H=W=16/64/128/256 C=16 OC=16 1x1 或 3x3，stride2，pad 0/1 | 3 |
| f32 32x32 C=128 OC=128 1x1 stride2 pad0 | 3 |
| f32 3x3 pad0 s1（作为对照，stride=1） | 3（`ow=196 wPerWarp=32`，见下） |

logcat 典型（stride2 H=W=64）：
```
I [XNNL]: [dwconv.cpp:253] wPerWarp=... foldedW=... ...
I [XNNL]: [dwconv.cpp:267] owPerTB=... iwPerTB=... oLineBytesPerTB=... iLineBytesPerTB=... ohPerTB=0 ihPerTB=-1
I [XNNL]: [dwconv.cpp:267] ... ohPerTB=0 ihPerTB=-1   (反复 wPerWarp 32..1)
E [XNNL]: [dwconv.cpp:278] condition: wPerWarp == 0
E [XNNL]: [dwconv.cpp:660] condition: policyFuncOptimal()
E [XNNL]: [conv.cpp:1325] xnnl error! xnnl status: 3
```
即 stride2 在 `policyFuncOptimal` 的 tiling 搜索中 `ohPerTB/ihPerTB` 全失败，`wPerWarp` 降到 0 后返回 3；不是描述符不合法的 status=2，且没有可通过改描述符绕过的迹象（试了 1x1/3x3、pad0/1、C16/128、H/W 16..256）。结论：**stride2 depthwise 经 xnnl 不可执行**。

### 2.4 探针与已知限制

- 探针把 dst 缓冲清零（`mem_cache_start`→memset(0)→`mem_cache_end`）后再 launch；FP16 普通 conv（group=1）用同一路径创建/执行正常，说明探针 launch/readback/cache 流程本身可靠。
- `dwConvOptiK1x1C128` 等内核的 `.k_text` 是 NPU 私有 ISA，无法用 capstone/AArch64 反汇编验证其是否支持 KH/KW≠1；但 host 侧策略和内核命名表明 3x3 未被支持/选择。
- 环境变量探针支持：`PROBE_WDIM3`、`PROBE_IN_CONST`、`PROBE_W_CONST`、`PROBE_OUT_DTYPE`、`PROBE_SDP9`、`PROBE_EPLPARAMS`、`PROBE_EP_SET`、`PROBE_REORDER`、`PROBE_LAYOUT`、`PROBE_LOG`。

## 3. 可行路径建议

1. **不使用 xnnlConvCreateGraph 的 depthwise 分支**：f16 不可用（status 2）；stride2 不可用（status 3）；f32 结果不可靠且不选 3x3 内核。
2. **替代方案 A（推荐）**：若需要 depthwise 3x3，直接使用内嵌的 `dwConvGeneral` 内核（elf25，19 个参数，全部 mode=mem；参数表可用 `tools/kernel_abi.py --kernel dwConvGeneral` 或见 `artifacts/xnnl/kernel_abi_all.json`），通过 `midaGraphAddKernelNode`/`midaSubgraphAddKernelNode` 自行传入 TMA 描述符与参数；内核 ABI 已确认存在，不受 xnnl host 的 FLOAT 限制（内核本身 dtype 由参数/描述符决定，需要自己构造）。
3. **替代方案 B**：将 depthwise 转为普通 conv（group=1，权重按 C 组稀疏展开），或拆成逐通道 1x1 卷积/乘加；O3 普通 conv 已验证（f16 NHWC、group=1、C/OC 16 倍数）可用。
4. 若坚持 xnnl dwconv 1x1：仅 f32、layout NHWC、weight `{OC,1,1,1}`、group=C、stride=1、pad=0 时 create 返回 0，但执行结果不可复现（1 次 bit-exact / 15+ 次垃圾），不具备可用性。

## 4. 证据文件

- 反汇编：`artifacts/xnnl/disasm/xnnlConvCreateGraph.txt`、`artifacts/xnnl/disasm/cr_conv_helpers.txt`、`artifacts/xnnl/disasm/xnnlSetConvDescriptor.txt`
- ABI：`artifacts/xnnl/kernel_abi_all.json`（elf25：`dwConvGeneral` 19 参、`dwConvOptiK1x1C128/C256/Stride2` 29 参）
- 探针：`tools/npu/src/xnnl_dwconv_probe.cpp`（设备上 `/data/local/tmp/fsr4_npu/xnnl_dwconv_probe`，72856 B）
- 注释：`notes/xnnl-reverse.md` §dwconv、`notes/xnnl-conv-abi.md`
