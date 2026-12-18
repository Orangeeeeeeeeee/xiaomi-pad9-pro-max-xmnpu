# O3 NPU V4 整图 conv 内部旋钮与性能机理（xnnl-reverse）

- 时间：2026-12-16 晚；设备 `192.168.233.158:5555`（root/ksu，共享设备，所有测试均在 `/data/local/tmp/fsr4_npu/.devlock` flock 下进行）。
- 工作范围：只读静态分析 `rom/vendor_root/lib64/libxnnl.so`（8,716,144B，sha 与设备一致）与 `libxnumd.so`（1,008,128B）；设备实验用已有 `xnnl_fg4_rt` / `xnnl_conv_probe2` / `xfg4` 计划与 `lite_*_540x960.bin`。测试后 `cur_freq=440000000`、governor=`npu_freq_qos` 已确认恢复原状。
- 相关旧笔记：`notes/o3-npu-symbol-audit.md`、`notes/o3-npu-perf-apis.md`、`notes/o3-npu-perf-profile.md`、`notes/xnnl-conv-abi.md`、`notes/xnnl-fg3-status.md`。
- 反汇编临时文件（可复现命令见 §6）：`/tmp/audit/conv_planner.txt`、`conv_validate.txt`、`conv_588fc8.txt`、`conv_submit_tail.txt`、`conv_tiler_588950.txt`、`conv_reorder.txt`、`conv_reorder_size.txt`、`checklaunch.txt`、`device_init.txt`、`init_resp.txt`、`logger2.txt`、`helper5558c0.txt`。

## 0. 结论摘要（先看这里）

1. **最大可用旋钮是 launch config 的 `performance_level`（0..5）**，不是频率投票，也不是 xnnl 参数。440MHz 固定频率下 fg4 540x960（31 ops/20 conv）CU4：`performance_level=0..5` 耗时 58.0 / 44.5 / 34.3 / 28.5 / 24.2 / 22.3 ms；CU4 + level 5 复测 21.3 ms，输出 md5 与 golden 完全一致。当前 runtime `O3NPU_PERF` 默认 2 → 改成 5 即让 O3/FSR4 整图在 440MHz 下从 33.7 ms → 21.3 ms（-37%），bit-exact。
2. **CU 上限被 UMD 硬编码为 4**：`StreamImpl::CheckLaunchConfig` (0x9b8c8) 拒绝 `cu_num ∉ [1,4]`。`O3NPU_CU=6` 实测运行 0.1 ms 即失败（`launch=1`，RC=6），不会挂死。`_UMD_FACTORY_CU_MASK`/`_UMD_FACTORY_DSMEM_LARGE` 只是 device init cmd 字段，实测不能突破 launch 限制；`_UMD_FACTORY_DSMEM_LARGE=1` 对 fg4 540x960 无可测收益。
3. **conv 的 tiling/内核选择全部由 xnnl 固定算法决定，没有用户可调项**：`xnnlConvCreateGraph` → `sub_587bf4` 校验 → `sub_588950`/`sub_586910` 形状贪心折半（固定 0x20000=128KB 预算）→ `sub_588fc8` 构 SDP/权重/TMA 并提交。不读 device config、环境变量、`performance_level`、CU 数，也不读任何布局/分块开关。
4. **布局/类型限制**：普通 conv 校验要求 in/weight/out 全部 `NHWC + DDR`；dtype 仅 `{int8,uint8} × {int8,uint8}`、`fp16 × fp16`、`int16/uint16 × int8/uint8`，**无 FLOAT**；C/OC 需 16 的倍数；group==1 走普通路径，`group==C≥2` 走 dwconv 路径；kernel 变体只有 `convSplitHW` 一个（普通 conv）。`xnnlConvGetDataReorderSize`/`xnnlConvDataReorder` 同样用默认零 epilogue 与同一 planner（预算同为 0x20000），无 flag 改 split。
5. **每个 conv 只提交 1 个 mida kernel node**（`sub_5755d8` AddKernelNode @0x589de0，`sub_5765d8` getFunction @0x589c28），无额外 barrier。全图 20 conv/31 ops 的时间已接近当前 440MHz 极限；免费的 perf level 5 之后，剩余空间主要靠减少 op/node 数（图级融合、减少 concat/gather/quant 节点）而不是 conv 内部 tiling（静态上不可调；raw kernel node 可控 tiling 需要完全重写 20 参打包与权重/SDP 布局，风险高、收益未证）。
6. **单 conv 也受益**：xnnl_conv_probe2 3x3 p1 C16→OC16 @540x960、440MHz、mism=0：CU2P2 avg/min 1.965/1.500 ms → CU4P5 1.104/0.936 ms。

## 1. 静态分析：普通 conv 的控制流与 tiler

### 1.1 xnnlConvCreateGraph 调用图（libxnnl.so）

`xnnlConvCreateGraph = 0x58ba2c`（12 参，`R_AARCH64_JUMP26` 跳转）。普通 conv 路径 `0x58bcb0`：

| 步骤 | 函数/地址 | 证据与行为 |
|---|---|---|
| 初始化 ctx | ctx = sp+0x48；vtable 0x844ee0；handle@+8、subgraph@+0x10、l2bMaxSize@+0x18、convDesc@+0x20、inDesc@+0x28、inData@+0x30、wDesc@+0x38、wData@+0x40、outDesc@+0x58、outData@+0x60（其余 epilogue 指针按 12 参布局存于 ctx+0x48/+0x50 区，详见 `notes/xnnl-conv-abi.md`） | `xnnlConvCreateGraph` 前 0x50 条指令（`stp x21,x26,[sp,#0x68]`→ctx+0x20/+0x28，`ldr x10,[x19,#0x58]` 在 sub_588fc8 用 outDesc） |
| 默认 epilogue | ctx+0x68 内嵌 epilogue desc；调用 `xnnlSetEpilogueDescriptor`（PLT 0x83f200）全 0（x1..x7=0，stack 2 参=0） | 0x58bd54；ctx+0x200=1.0f、ctx+0x208=0x800000 等常量 |
| 校验 | `sub_587bf4` (0x587bf4–0x588950, conv.cpp) | 见 §1.2；失败 log `xnnl error! xnnl status: %d` (conv.cpp:0x32/0x46d) |
| 规划 tiling | `sub_588950` (0x588950–0x588aec) → `sub_586910` (0x586910–0x587348) | 见 §1.3；返回 ctx 中 tile/grid 字段 |
| 构 SDP/权重重排/TMA 并提交 | `sub_588fc8` (0x588fc8–0x58c048) | 见 §1.4；getFunction @0x589c28 → AddKernelNode @0x589de0 |
| 清理 | `sub_58c048`（访存栈清理等） | 返回 status |

dwconv 路径 `0x58baf0`（仅当 `group>=2 && group==inDesc->dims[3]`，即 group==C）：`sub_58caa0` 校验 → `sub_58d13c` 规划 → `sub_58e4b8` 提交（dwconv.cpp 日志 `[%d] dispatchDim=%d,%d,%d baseThdblkIdY=%d`）；kernel 选择 `dwConvGeneral`/`dwConvOptiK1x1C128`/`C256`/`Stride2`，非普通 conv 的 `convSplitHW`。

### 1.2 校验约束（sub_587bf4；地址证据见 /tmp/audit/conv_validate.txt）

- 秩：`inDesc->rank == wDesc->rank == outDesc->rank == 4`，否则 log `dim: %d expectOut: %d outputShape:%d`（line 0x?）。
- kernel：H==W 且 1..8；stride：H==W 且 1..4；dilation[0]==1（`cmp #1`）；**普通路径 group 必须 ==1**（`convDesc_->group != 1` 字符串 @0x5880e0 附近）。
- padding：每维 0..63；padValue 0..4；layout 必须 `XNNL_TENSOR_NHWC (2)`；mem location 必须 `XNNL_MEM_DDR (0)`（3 个 tensor 描述符逐一检查）。
- shape：outH/outW 按公式检查且需整除（"divisable" 相关分支）；inC=wDims[3]、outC=wDims[0]、batch 相同；wDesc 非空。
- dtype（0x588544 附近）：`(in&~1)==4 && (w&~1)==4` → int8/uint8 × int8/uint8；`in==1 && w==1` → fp16×fp16；`in==6 && (w&~1)==4` → int16/uint16 × int8/uint8；否则 "unsupported input/weight/output dataType combination!" 返回 2。**FLOAT(0) 不支持**。
- epilogue：普通路径开头 `reorderedEpilogue_ == nullptr` 等断言；存在量化/epilogue 时 ctx+0x98=1 并 log `SDP enabled!!! `，调 `sub_587474`。
- 结论：FSR4 int8 16ch **必须 NHWC、DDR、C/OC 16 倍数**；libxnnl 不做 NCHW/NC1HWC0 输入转换，也不支持 NCHW conv；布局变换只能由外部节点（Gather/Transpose/Concat 等）在图级完成。

### 1.3 Tiler：sub_586910（0x586910–0x587348）

- 全程只用 tensor 描述符的 shape/dtype：ctx+0x20 convDesc、+0x28 inDesc、+0x38 wDesc、+0x58 outDesc；ctx+0xdc 为预算（**固定 0x20000=131072 字节**；调用者在 `sub_588950` 和 `xnnlConvDataReorder` 中写入；`0x58a860: mov w8,#0x20000; str w8,[sp,#0x14c]` 即 reorder 路径）。
- 初值：ctx+0x108/+0x10c = outDesc dims[1]/dims[2]（outH/outW）；ctx+0x110/+0x114 = oupBlkH_/oupBlkW_ = outH/outW；ctx+0xe8/+0xec、+0xe0/+0xe4、+0xf0/+0xf4 等 = in block / span / last block；这些全部由 kernelSize/stride/pad/shape 推出。
- 循环（0x5869fc）：先折半 outBlkH（`oupBlkH_=(oupBlkH_+1)/2` 形式）直到 1，再折半 outBlkW 直到 1；每轮调用：
  - `sub_5558c0`（in/out block 字节数；处理布局枚举与 dtype 元素大小，`sub_54c014` 取 dtype size）；
  - `sub_55a020`（权重重排字节数）；
  - `sub_5565ac`（ctx+0x98 非 0 即 SDP 开启时算 SDP 字节数）；
  - 累加 `total = inBlkBytes_ + outBlkBytes_ + weightReorderBytes_ + SDPReorderBytes_`（ctx+0x140）。
- 收敛：`0x586e40: cmp total, ctx+0xdc`；`total < 128KB` → 成功分支（w23=3 → 0x586ef0）；否则继续折半，H/W 都到 1 仍超预算 → log `oupBlkH_ and oupBlkW_ all split to 1, cannot do further split, fali!!!`，失败返回。
- 残差：0x586ef0 计算 `remH = outH % oupBlkH_`（ctx+0x118）、`remW = outW % oupBlkW_`（ctx+0x11c）；非零走残差分支，错误串 `currently dont support handle residue! oupBlkResidueH_:%d oupBlkResidueW_:%d` 与 `outSize should >=1 !!! current:%d`，实际要求输出尺寸能整除 tile。540x960 因可被 2 的幂整除而正常。
- 每轮日志（conv.cpp line 0xbe，格式串 0x1add8）：`split cnt:%d splitAxis:%d oupBlkH_:%d oupBlkW_:%d inpBlkH_:%d inpBlkW_:%d | dsmemSize_:%ld inBlkBytes_:%ld outBlkBytes_:%ld weightReorderBytes_:%ld SDPReorderBytes_:%ld`。
- **没有读取 midaDeviceConfig、getenv（CU/DSMEM/performance）、device 属性或 CU 数；tiling 因子完全是 shape/dtype 的确定性函数**。想改 split 只能改 shape（或绕过 xnnl 自己构 raw kernel node）。

### 1.4 提交与参数表：sub_588fc8（0x588fc8–0x58c048）

- 先解析 epilogue/量化：xScale/cScale/xBias/ewScale/ewBias/actScale 的 per-tensor/per-channel/per-group 模式，按 dtype 做 float/fp16 转换与换行；SDP 分支日志：`SDPDataLength: %d`、`sdp complex mode`、`sdp simple mode, use EW cast`、`sdp simple mode, use M output`、`sdpDequant: DEQUANT_INVALID/PERTENSOR/PERCHN`、`sdpTMADesc config done!!!`、`Fake sdpTMADesc config done!!!`、`Invalid xScaleMode/xBiasMode combination!!!`；调用 `sub_572f2c` 做 kernel 参数描述计算（conv.cpp lines 0x374/0x37c/0x3d9 等）。
- 普通路径中 `sub_588950` 成功后对 body tiling `ctx+0xb8 qword = rodata 0x45b20 = {u32 0x20, u32 1}`，并在 0x588a78 计算：`ctx+0xc0=1`、`ctx+0xc4=ceil(outH/oupBlkH_)`、`ctx+0xc8=ceil(outW/oupBlkW_)`、`ctx+0xcc=1`、`ctx+0xd0=ceilH`、`ctx+0xd4=ceilW`、`ctx+0xd8=1`（dispatch/grid/thdblk 维度）。
- kernel 名：ctx+0xa0 为 `std::string "convSplitHW"`（短串编码：`ldrb w8,[x19,#0xa0]; ldr x9,[x19,#0xb0]; tst w8,#1; csel x3,x21,x9,eq`）；名称赋值在函数 0x586580（写 "convSplitHW" 到 ctx+0xa0，调用者经 sub_5865d4 分派）。
- kernel 参数表：在 0x589c58–0x589dc0 填 `midaKernelParams` 数组（x25=sp+0x70；各 entry 16B `{void* data; u32 size; u32 type}`；d0/d1 来自 rodata 0x45aa0/0x45ab8 的 `{size,type}` 常量）。参数数据来自：
  - 指针/张量描述子（sp+0x300、sp+0x2a0、sp+0x260 等，指向 TMA/SDP/权重/输入输出描述）；
  - ctx 字段直传：`+0xfc,+0x100,+0x104,+0x110,+0x114`（即 tiler 输出 tileH/tileW 等）、`+0xc0/+0xc4/+0xc8/+0xcc/+0xd0/+0xd4/+0xd8`（grid/thdblk）；
  - 栈上临时 shape/dim 值 `sp+0x4c..0x64`（由 in/out shape 推导）。
- 提交：`sub_56dc14` 取 UmdWrapper 单例；`0x5765d8(wrapper, &fn, ctx+8, nameStr)` → wrapper slot +0x120（ModuleGetFunction）；`0x5755d8(wrapper, &out, fnHandle, w3=0, &nodeParams)` → wrapper slot +0x20（SubgraphAddKernelNode）。**每普通 conv 仅 1 次 AddKernelNode**；失败 log `xnnl error! call umd failed! umd status=%d` lines 0x408/0x437，以及 `kernel == nullptr` 断言 line 0x409。
- 权重重排：`xnnlConvDataReorder` 0x58a6a8 / `xnnlConvGetDataReorderSize` 0x58a300 同样构默认零 epilogue、调 `sub_587bf4` 与 `sub_586910` 算 weight/SDP 字节并重排；其入参无 tiling/CU 标志。

### 1.5 mida 侧设备配置与 init cmd（libxnumd.so）

- `DeviceImpl::Init @0x5a8e8`：midaDeviceConfig 字段 `+0 performance(0..5)`、`+8 pu_num→dev+0x160`、`+0xc →dev+0x164`、`+0x10 cu_delay→dev+0x16c`、`+0x14 byte drm_protect→dev+0x170`、`+0x18 power_policy(<2 else fallback PERFORMANCE)→w20`；否则 `invalid power_policy %u, fallback to PERFORMANCE`。
- 环境变量（仅此处读取一次，作为 init cmd 参数）：`getenv("_UMD_FACTORY_CU_MASK")`→strtol(base 0)→w21，log `set cu mask 0x%x`；`getenv("_UMD_FACTORY_DSMEM_LARGE")`→strtol→w22，log `set dsmem large %d`。未设=0。
- init cmd：0x28B，`+0x10=0x64` (cmdId)，`+0x14=performance(dev+0x174)`，`+0x18=cu_delay`，`+0x1c=power_policy`，`+0x20=CU_MASK`，`+0x24=DSMEM_LARGE`；经 platform vtable+0x18 发送，platform vtable+0x20 收回 0x28B 响应到 dev+0x178。
- `npu_init_response_printf @0xa1620` 读取响应：`+0x14 fw_version`、`+0x18 cu_num`、`+0x1c l2b_size`、`+0x20 queue_num`、`+0x24 device_id`（device_id 同时存 dev+0x168，`dev+0x19c` 即 resp+0x24）。
- 实测固件响应（fw 2310）：`fw_version:2310, cu_num:4, l2b_size:8388608, queue_num:16, device_id:0`。
- `StreamImpl::CheckLaunchConfig @0x9b8c8`：cfg 空→默认（ddr_ratio 取 rodata，name="none"）返回 0；非空校验 `cu_num` 必须 1..4、`ddr_ratio >= 0.0`、`performance_level < 6`，否则 log `LaunchConfig set error cu_num=%d, performance_level=%d, ddr_ratio=%f` 返回 1；成功复制 0xb8B 并 log `launch task config: cu_num=%d, performance_level=%d, ddr_ratio=%f, fw_timeout=%d, name=%s`。**CU>4 无法通过 API 传下去**。
- `/dev/npu_freq_qos_*` 等频率 API 见 `notes/o3-npu-perf-apis.md`（与 conv 内部无直接耦合；UMD 不读写 npu_freq_*）。

## 2. 可调/不可调旋钮一览

| 项 | 能否改 | 证据/结论 |
|---|---|---|
| launch `cu_num` | 1..4；>4 被 UMD 拒绝 | CheckLaunchConfig 0x9b8c8；实测 CU6 launch=1 RC=6 |
| launch `performance_level` | 0..5 可调，**强影响** | 440MHz CU4：58.0→22.3ms（P0→P5）；P5 输出 bit-exact |
| `_UMD_FACTORY_CU_MASK` | 仅 init cmd；不改响应 cu_num=4 | Init 0x5a8e8；实测 0xf/0x3 均成功、响应 cu_num:4；不改 launch 限制 |
| `_UMD_FACTORY_DSMEM_LARGE` | 仅 init cmd；实测无收益 | cmd+0x24；fg4 540x960 CU4P5 0 vs 1 无差异（21.8~22.8ms 噪声内） |
| `midaDeviceSetDefaultPerformance` | 可发 mode 0..5（cmd 0x10） | 未实测其对 launch 的影响；建议优先用 launch config 的 performance_level=5 |
| conv tiling/split | 不可通过 xnnl API 改 | planner 硬编码 128KB + 形状折半，无入参/环境变量/flag |
| conv 内核变体 | 仅 `convSplitHW` | conv.mida 只有 1 个 kernel；无 NCHW/大核/小核特化 |
| 输入/输出布局 | 仅 NHWC + DDR | sub_587bf4 校验；无 NCHW/NC1HWC0 内部转换 |
| dtype | int8/uint8、int16/int8、fp16；无 FLOAT | 校验与 dtype 分支 |
| 权重重排 | `xnnlConvDataReorder` 预打包 | 可在 init 时一次完成并缓存；reorder 字节计入 128KB tiling 预算 |
| 残差/附加输入 | 不支持 conv 残差张量；仅 epilogue ew（scale/bias）+ SDP | epilogue 字段与 conv 参数无 residual 输入指针；`residual` 串属 LLM RQM kernel |

## 3. 设备实测（440MHz，均 flock，测试后确认 governor/cur_freq 原样）

### 3.1 fg4 540x960 整图（`xnnl_fg4_rt --plan xfg4/fg4_540x960.xfg4 --input ... --output ...`，31 ops / 20 conv）

`O3NPU_CU=4`，扫 `O3NPU_PERF`（devfreq cur_freq 每次读均为 440000000）：

| PERF | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| run (ms) | 58.0 | 44.5 | 34.3 | 28.5 | 24.2 | 22.3 |

CU 扫（同上；P2 / P5）：

| CU | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| PERF=2 | 110.2 | 60.1 | 42.9 | 33.7 ms |
| PERF=5 | 68.3 | 38.2 | 27.4 | 21.3 ms |

- `O3NPU_CU=4 O3NPU_PERF=5`：输出 md5 `98eb12b1c07c7a5e3be17553a3882127`，与 `/data/local/tmp/fsr4_npu/lite_out_540x960.bin` **完全一致**。
- 说明：sysfs `cur_freq` 运行前后均 440MHz，但无法排除固件根据 performance_level 内部切档/调度；`npufreq_usage` 采样有噪声（其他进程同时运行），不作因果结论。可确定的是 P5 合法、bit-exact、可重复地快 ~1.5x（对 440MHz 场景）。

`O3NPU_CU=6` 拒绝实测：`launch=1 run=0.1 ms`，RC=6；不挂死。

`_UMD_FACTORY_CU_MASK=0xf` / `0x3`：device init 成功（log `set cu mask 0xf` / `0x3`），响应 `cu_num:4, l2b_size:8388608, queue_num:16` 不变，16x16 小图 RC=0。
`_UMD_FACTORY_DSMEM_LARGE=1`：log `set dsmem large 1`，响应同上；fg4 540x960 CU4P5 3 次：off 21.8/22.2/22.8 ms，on 22.0/22.7/22.3 ms（无差异）。

### 3.2 conv-only（`xnnl_conv_probe2 --mode shape --kh 3 --kw 3 --pad 1 --c 16 --oc 16 --shapes 540x960 --iters 10 --cu C --perf P`）

全部 `mism=0/8294400`：

| CU/P | avg ms | min ms |
|---|---|---|
| 2/2 | 1.965 | 1.500 |
| 2/5 | 1.721 | 1.262 |
| 4/2 | 1.664 | 1.169 |
| 4/5 | 1.104 | 0.936 |

→ 单 conv 也随 performance_level 提升 ~1.5x（P5/P2 @CU4），CU 2→4 ~1.2x；perf=5 可直接用于 V4 参考对比（lead 给的 @1530 CU4P2 20.8ms 与当前 440 CU4P5 21.3ms 接近）。

## 4. 对 lead 四问的直接回答

1. **Tiler 如何选 CU/分块**：不选 CU（无 CU 输入）；分块=形状驱动的 2 的幂贪心折半（先 H 后 W），预算硬编码 128KB，sum(in+out+weightReorder+SDP) 必须 < 预算；不读 midaDeviceConfig/环境/performance_level/内存对齐参数（对齐由各描述符/分配器处理，不在 planner 控制）。无法自定义 tiling，`xnnlConvDataReorder` 的调用参数/flag 也不改 split；唯一“改 split”的办法是改 input/output shape（例如 padding 或分块调用 conv）。`convSplitHW` 参数表把 planner 的 `+0x110/+0x114` tile 和 `+0xc0..+0xd8` grid 直接传给 kernel；如强行走 raw mida kernel node，可自定义这些 u32，但必须自行完成 SDP/权重重排/描述符打包，当前不建议。
2. **CU>4 是否可行**：不可行（UMD CheckLaunchConfig 1..4 硬限制，launch 前失败）；`_UMD_FACTORY_CU_MASK` 不能绕过限制，且固件响应仍报 4 CU。O3NPU_PERF=5 在 CU=4 下即可把 440MHz 整图从 33.7→21.3ms，是最划算的改动；性能档位是 legal、非 risky 路径。
3. **int8 小通道 conv 布局/对齐限制**：仅 NHWC+DDR，C/OC 16 倍数（16ch 正好满足），weight `[OC,KH,KW,IC]` 由 DataReorder 转为内部布局；无 NCHW/NC1HWC0 支持，libxnnl 不会自动转布局，故 FSR4 里 transpose/gather/concat 不能省掉布局转换，除非图级重写或 raw kernel（不改 kernel 代码则无法支持 NCHW）。无 FLOAT conv；int8×int8、int16×int8、fp16×fp16 三种 dtype 组合。
4. **可执行建议**：(a) `lc.performance_level = 5`（被测 bit-exact、21.3ms@440/CU4）；可同时试 `midaDeviceSetDefaultPerformance(5, dev)` 作为全局默认（未测，注意 init cmd 0x10）。(b) CU=4 固定。(c) 不花时间在 `_UMD_FACTORY_*`、dsmem_large、tiling 定制上（无收益/无入口）。(d) 主要剩余空间在图级：减少 concat/gather/quant 节点与 launch/同步次数、缓存权重 reorder、利用 perf=5 后重测各 op 瓶颈；如果图级融合需要新增 conv 变体（NCHW 或特定 split），需走 raw kernel node 或改 vendor lib（超出当前静态可控范围）。(e) 复测 perf_level=5 在 1530MHz / 全图其他 shape 下也应 bit-exact（当前 440MHz 已验证）。

## 5. 复现与产物

### 5.1 完整设备实验命令（可复跑）

```bash
# 公共：所有命令在 flock 下，测试前/后读 cur_freq 确认 440000000
LOCK='flock -x 0'
# 1) PERF 0..5 + CU 4（整图 540x960，31 ops/20 conv）
adb -s 192.168.233.158:5555 shell '({ flock -x 0; cd /data/local/tmp/fsr4_npu; for p in 0 1 2 3 4 5; do printf "PERF=%s freq=%s " "$p" "$(cat /sys/class/devfreq/npu_freq/cur_freq)"; O3NPU_CU=4 O3NPU_PERF=$p ./xnnl_fg4_rt --plan xfg4/fg4_540x960.xfg4 --input xfg4/out_540x960.bin --output xfg4/tmp_perf_out.bin 2>&1 | sed -E "s/.*launch=([0-9]+) run=([0-9.]+) ms.*/launch=\1 run=\2 ms/"; done; } 0< /data/local/tmp/fsr4_npu/.devlock)'
# 2) CU 1..4 × PERF {2,5}
adb -s 192.168.233.158:5555 shell '({ flock -x 0; cd /data/local/tmp/fsr4_npu; for cu in 1 2 3 4; do for p in 2 5; do printf "CU=%s PERF=%s " "$cu" "$p"; O3NPU_CU=$cu O3NPU_PERF=$p ./xnnl_fg4_rt --plan xfg4/fg4_540x960.xfg4 --input xfg4/out_540x960.bin --output xfg4/tmp_perf_out.bin 2>&1 | sed -E "s/.*launch=([0-9]+) run=([0-9.]+) ms.*/launch=\1 run=\2 ms/"; done; done; } 0< /data/local/tmp/fsr4_npu/.devlock)'
# 3) CU=6 拒绝
adb -s 192.168.233.158:5555 shell '({ flock -x 0; cd /data/local/tmp/fsr4_npu; O3NPU_CU=6 O3NPU_PERF=2 ./xnnl_fg4_rt --plan xfg4/fg4_540x960.xfg4 --input xfg4/out_540x960.bin --output xfg4/tmp_cu6_out.bin; echo RC=$?; } 0< /data/local/tmp/fsr4_npu/.devlock)'
# 4) 工厂环境变量（16x16 小图，RC=0 即 init/launch 成功；查看 logcat 过滤 set cu mask/cu_num）
adb -s 192.168.233.158:5555 shell '({ flock -x 0; NPU_UMD_LOG=1 O3NPU_CU=2 O3NPU_PERF=2 _UMD_FACTORY_CU_MASK=0xf ./xnnl_fg4_rt --plan xfg4/fg4_16x16.xfg4 --input xfg4/out_16x16.bin --output xfg4/tmp_16_out.bin; echo RC=$?; } 0< /data/local/tmp/fsr4_npu/.devlock)'
# 5) conv-only（mism=0 检查）
adb -s 192.168.233.158:5555 shell '({ flock -x 0; cd /data/local/tmp/fsr4_npu; for cfg in "2 2" "2 5" "4 2" "4 5"; do set -- $cfg; O3NPU_CU=$1 O3NPU_PERF=$2 ./xnnl_conv_probe2 --mode shape --kh 3 --kw 3 --pad 1 --c 16 --oc 16 --shapes 540x960 --iters 10 --cu $1 --perf $2 2>&1 | grep -E "== mode|SHAPE"; done; } 0< /data/local/tmp/fsr4_npu/.devlock)'
```

```bash
# 静态反汇编（本地 x86，capstone）：
python3 - <<'PY'
import sys; sys.path.insert(0,'tools')
from aarch64 import *
im=Image('rom/vendor_root/lib64/libxnnl.so')
with open('/tmp/audit/conv_planner.txt','w') as f: annotate(im,0x586910,0xa38,out=f)
with open('/tmp/audit/conv_validate.txt','w') as f: annotate(im,0x587bf4,0xd5c,out=f)
with open('/tmp/audit/conv_588fc8.txt','w') as f: annotate(im,0x588fc8,0x3080,out=f)
im2=Image('rom/vendor_root/lib64/libxnumd.so')
with open('/tmp/audit/checklaunch.txt','w') as f: annotate(im2,0x9b8c8,0x1a4,out=f)
with open('/tmp/audit/device_init.txt','w') as f: annotate(im2,0x5a8e8,0x10c0,out=f)
with open('/tmp/audit/init_resp.txt','w') as f: annotate(im2,0xa1620,0x1d0,out=f)
PY

# 设备实验（均在 flock 下）：
adb -s 192.168.233.158:5555 shell '({ flock -x 0; cd /data/local/tmp/fsr4_npu; O3NPU_CU=4 O3NPU_PERF=5 ./xnnl_fg4_rt --plan xfg4/fg4_540x960.xfg4 --input lite_in_540x960.bin --output xfg4/tmp_p5.bin; md5sum xfg4/tmp_p5.bin lite_out_540x960.bin; } 0< /data/local/tmp/fsr4_npu/.devlock)'
adb -s 192.168.233.158:5555 shell '({ flock -x 0; cd /data/local/tmp/fsr4_npu; O3NPU_CU=4 O3NPU_PERF=5 ./xnnl_conv_probe2 --mode shape --kh 3 --kw 3 --pad 1 --c 16 --oc 16 --shapes 540x960 --iters 10 --cu 4 --perf 5; } 0< /data/local/tmp/fsr4_npu/.devlock)'
```

- 本地反汇编结果文件：`/tmp/audit/`（临时）；关键地址表：`notes/o3-npu-symbol-audit.md`，API 表：`notes/o3-npu-perf-apis.md`。
- 设备侧未修改任何文件/属性（除临时输出文件 `xfg4/tmp_p5.bin`、`xfg4/tmp_perf_out.bin`、`xfg4/tmp_ds_out.bin`、`xfg4/tmp_cu6_out.bin` 等测试输出）；未改 governor/freq。
