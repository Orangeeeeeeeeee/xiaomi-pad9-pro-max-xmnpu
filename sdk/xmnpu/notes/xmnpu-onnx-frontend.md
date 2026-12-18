# xmnpu 最小 ONNX 前端（`tools/xmnpu_onnx_min.py`）

> 2026-12-17：纯离线实现（除 1 次 9 节点真机验证），不依赖 `onnx` 包。
> 目标：把 ONNX 子集翻译成自研图编译器的 JSON IR，再由
> `xmnpu_graph_compiler.py` 生成 plan，用 `xmnpu_kgraph_run` 在 O3 NPU 上执行。

## 1. 支持范围

| 类别 | ONNX op | 发射的 xmnpu 节点 | 说明 |
|---|---|---|---|
| 二元 f32 | Add / Sub / Mul / Min / Max | `tile_{add,sub,mul,min,max}_f32`（DemoAddKernel TMA 内核） | 输入元素数必须相同（不做广播）；512 lane 对齐由编译器补齐 |
| 一元 f32 | Relu | `tile_max_f32(x, __zero)` | 以 `max(x, 0)` 实现 |
| 一元 f32 | Neg / Abs | `neg_f32`（asm_alu）/ `abs_f32`（asm_kernels） | 连续 f32 长度内核 |
| 张量管理 | Identity | `copy`（拷贝 4N 字节） | |
| 量化 | QuantizeLinear(x, scale[, zp]) | `fma_f32(x, 1/scale, zp)` → `quant_u8` | 逐张量标量 scale/zp；u8 输出为 4B lane 稀疏布局 |
| 反量化 | DequantizeLinear(x, scale[, zp]) | `cvt_u8_f32` → `fma_f32(q, scale, -zp*scale)` | 输入必须是 QuantizeLinear 产出的 4B lane 张量 |

初始值（ONNX initializer）作为 IR 常量输入（`init:"hex:..."`）声明；scale/zp
标量 initializer 不落为设备 buffer，直接在编译期折叠进 `fma_f32` 的 u32 位型参数。
graph input 没有 initializer 时必须用 `--input-n NAME=N` 给出元素数；
`--input-hex NAME=HEX` 可覆盖输入/常量字节（用于主机仿真/真机 in-file）。

## 2. 布局约定与限制

- f32 张量：小端连续 4 字节；graph input 默认 `init:"in"`（`(i*37+11)&0xff` 模式）。
- u8 量化张量：元素 i 在 lane 字节 `4*i`（3 个 padding 字节），与自研 `quant_u8` /
  `u8ToF32Kernel` 的 4B lane 模型一致。**不是** ONNX 的紧凑 u8 布局；
  若图输出是 u8，结果缓冲是稀疏 lane。
- `QuantizeLinear` 的数值路径是 `fma(x, 1/scale, zp)`（f32 单次乘加）后
  `quant_u8`：rint（ties-to-even）+ clamp[0,255]。对大多数值等同
  `clamp(round(x/scale)+zp)`；当 `x/scale+zp` 恰好落在 .5 且 f32 乘法舍入
  改变结果时可能与 ONNX 数学语义差 1。测试里选了精确值。
- 当前图编译器给 `quant_u8` 输出 buffer 大小是 `len+4096`（len=numel），
  而稀疏输出需要 `4*numel`；因此脚本对 numel>1365 打印警告（本次 8/12 节点小图
  正常；大张量量化需先修编译器 buffer 公式）。
- 不支持：Conv/MatMul/Gemm/Reshape/Transpose/Concat/Reduce/Softmax/属性
  （包括 QuantizeLinear 的 axis 属性/非标量 scale）、广播、动态 shape。
- 未做 ONNX 形状/类型合法性校验；假定算子输入元素数一致。

## 3. 字节码/工具

- 文件：`tools/xmnpu_onnx_min.py`（protobuf wire 解码器 + 编码器 selftest + 前端 + CLI）
- 复用：`tools/xmnpu_graph_compiler.py`（compile_graph / interpret / fnv64）
- 产物：`artifacts/xmnpu/onnx_demo/`（selftest.onnx、ir.json、plan、expected.json、dq_device.bin）

CLI：

```bash
# 离线 selftest（构造 8 元素模型并 bit-exact 校验解释器）
python3 tools/xmnpu_onnx_min.py --selftest --write-selftest-onnx /tmp/s.onnx

# 编译 + 主机期望
python3 tools/xmnpu_onnx_min.py /tmp/s.onnx --input-n x0=8 --input-n x1=8 \
  --input-hex x0=<hex> --input-hex x1=<hex> \
  --ir demo.ir.json --plan demo.plan --expected demo.expected.json \
  --emit-in-files in/
```

## 4. 真机验证（2026-12-17 18:03，O3 平板，设备锁）

模型：`Add(x0,x1)→Mul(a,w)→Relu→Neg→Abs→QuantizeLinear(scale=0.5,zp=3)→DequantizeLinear`，
9 个节点（3 tile + 4 标量内核 + 2 fma + cvt/quant 共 9 nodes）/ 4 个 IR 输入。

- 设备目录 `/data/local/tmp/onnx_demo`（shell 可写；ELF 在 `elfs/`，in 文件在 `in/`）
- 运行：`su -c 'sh run_onnx.sh'`（flock 设备锁；`LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64`）
- 结果：`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`，graph-launch 9 nodes
  **1.298 ms**；`dq` buffer fnv64=`9d9d24d55e6c3cb3` == 主机期望
  `demo.expected.json`；前 8 个 f32 值 = `[0.5, 0.5, 0.0, 1.0, 2.5, 7.5, 0.5, 3.0]`
  == NumPy 参考。
- 备注：`xmnpu_kgraph_run --in-file` 需要新编译的 165576 B 版 runner（旧 159232 B
  版没有 `--in-file`，会报 unknown option）。
- 设备上 ELF 目录与 plan 里 `node ... ELF` 名称一致（相对 `--elf-dir`）。

## 5. 后续可做

- 修图编译器 quant 输出 buffer 大小公式（或前端加 `pack_u8` 内核），放开 numel>1365。
- 加 ONNX op：More 常见元素级（Sigmoid/Tanh 需 SFU 内核）、Concat（float 可用
  xnnl/自研？）、广播、动态 shape；QDQ 多张量/axis 支持。
- 把 ONNX 解析器接入 `compile_graph` CLI（如 `xmnpu_onnx_min.py model.onnx --emit-plan`），
  以及把该 demo 加入 `sdk/xmnpu` 测试集。

## 6. Conv（f16）接入与真机验证（2026-12-17 19:28，O3 平板，设备锁）

- 图编译器 `xmnpu_graph_compiler.py` 已接入 `convSplitHW.elf`：`compile_graph` 对
  conv 节点（`H,W,C,KH,KW,OC`，`w_hex` 为 ONNX 逻辑权重 `[OC,KH,KW,C]` f16）
  做 stock 权重打包（`[C/16][KH][KW][OC][16]` 16 通道分块；C=16 退化为
  `[KH][KW][OC][C]`）+ SDP，生成 20-xparam 的 5 个 va5 结构体/标量 plan；
  `interpret` 中 conv 走 `_conv_ref`，可作 host golden。stride/dilation/group≠1
  会显式报错。
- ONNX 前端 `--conv` 路径（`xmnpu_onnx_min.py`）：支持 f16 的 Conv（1x1/3x3/5x5，
  `pads` 对称、`strides`/`dilations`=[1,1]、group 可>1 用块对角展开、可选双输入
  bias 自动扩成 `tile_add_f16`）、f16 Add/Sub/Mul/Min/Max/Relu/Identity 等；
  f16 权重/常量初始化为 hex。`--emit-in-files` 导出所有 hex 初始化 buffer
  （含生成的 conv 权重/SDP）。
- 真机验证 `tools/test_xmnpu_onnx_conv.py`（独立 NumPy NCHW 参考 + host interpret + 设备
  out-file 三方比对）：9/9 PASS，bit-exact（2026-12-17 21:41 复核，+conv_3x3_c64_oc16）。
  - conv_k3_p1（H=W=C=OC=16）
  - conv_bias_relu（Conv 3x3 + bias + Relu）
  - conv_chain_relu_conv（Conv3x3→Relu→Conv1x1）
  - conv_1x1_add_const（Conv1x1 输出 f16 + 常量 Add）
  - conv_3x3_c32_oc16 / conv_3x3_c32_oc8 / conv_1x1_c32（C>16 分块布局回归）
  - conv_3x3_oc4（OC 尾块规则）
  设备目录 `/data/local/tmp/fsr4_npu/xmnpu/onnxconv/`。
- 约束（真机探针 2026-12-17 21:25）：**f16 要求 C%16==0**（C=8/24/40 失败）；**OC 要求
  OC%16==0 或 OC∈{1,2,4,8}**（通过 OC=1/2/4/8/16/32/48/64；失败 3/5/6/7/10/12/14/15/
  17/20/24/28/40）；非方核拒绝（KH==KW）。前端与图编译器已加校验。f16 权重物理布局为
  `[C/16][KH][KW][OC][16]`（此前 C=16 测试无法区分，见 xmnpu-conv-raw.md §7.3）。
- 分组/深度卷积：前端 `conv_weight_group` 把 `[OC,C/group,KH,KW]` 扩成块对角稠密权重
  再走 stock conv（group=1）；`tools/test_xmnpu_onnx_groupconv.py` 8/8 PASS（f16
  C=16/C=32 3x3/1x1、bias+relu、g2 C=32；i8 dw per-tensor/per-channel、g2 per-channel）。
- 说明：`in_hex` 按 ONNX NCHW 语义传入（`X` 原始 bytes）；前端 `conv_input` 负责转
  NHWC；中间层依赖 meta 的 `[N,H,W,C]` 布局自动推导 shape。
- i8 图路径已通过：重跑 `tools/test_xmnpu_conv_graph.py` 全量 12/12 PASS（f16 8 例含链、
  混排 + i8 4 例：per-tensor/per-channel/OC32/链）。此前 i8 输出异常已不再复现
  （`--emit-in-files` 导出全部 hex buffer 后，隐患排查：早期 SDP/权重未随 in-file 推送；
  仅作推断，12/12 设备逐字节 PASS 为实测结果）。ONNX 前端当前仅 f16 Conv；i8 ONNX Conv
  可作为后续扩展（输入 int8→conv→输出 int8 + QuantizeLinear/DequantizeLinear）。

## 7. QLinearConv（i8）接入与真机验证（2026-12-17 19:45，O3 平板，设备锁）

- 前端 `QLinearConv`：8 输入对称量化（x_zp=w_zp=y_zp=0）；w_scale 标量→per-tensor xs=x_scale*w_scale，
  w_scale[OC]→per-channel（OC≤32，SDP 192B）；cs=1/y_scale；不支持 bias 输入、stride/dilation≠1、
  非对称 pad；group>1 同样用块对角扩展（`conv_weight_group`）；权重 int8 `[OC,C,KH,KW]` 转 NHWC；
  激活 NCHW int8→NHWC 转置。
- 设备测试 `tools/test_xmnpu_onnx_qconv.py`：**10/10 PASS**（qconv_pt OC16/3x3、qconv_pc OC8 per-channel、
  qconv_oc32_pc OC32 per-channel、qconv_chain 两层、qconv_1x1_c24、group i8 5 例：
  g2 C16、g2 C32→OC16、g4 C32→OC32、depthwise C16 per-channel、g2 1x1 C24；2026-12-17 21:55）。
- QLinearConv group>1：权重 `[OC, C/group, KH, KW]` → 块对角展开为 `[OC, C, KH, KW]` 后走同一
  路径；C 按展开后的总通道数检查（i8 3x3 仍要求 C=16/32 或 C=8+OC%16==0）。
  缺口：FSR4 p7/p8 的 C=64/OC=32/group=4 需按 group 拆 4×（C16→OC8）+ Slice/Concat。
- **i8 约束（实测）**：OC=8 或 OC%16==0；3x3 KH>1 时 C∈{16,32} 或（C=8 且 OC%16==0）
  （C=4/12/20/24/40/48/64 与 C=8+OC=8 FAIL；1x1 任意 C 通过：4/8/24/48/64/128）；非方核拒绝。
  前端/图编译器已加检查（`_conv_shape_check`）。详见 `notes/xmnpu-conv-raw.md` §7.8。
- 运行：`tools/mlvenv/bin/python tools/test_xmnpu_onnx_qconv.py [--local-only] [--only NAME]`。

## 8. Gather 接入与真机验证（2026-12-17 22:28）

- 支持 ONNX `Gather`（axis 默认 0，支持负轴）：data dtype 仅 f16/i8，indices 必须 1-D 常量
  int32/int64 初始化器；越界/负索引报错。NHWC 生产者（Conv/QLinearConv，`meta.nhwc=True`）按
  ONNX NCHW 轴→物理 NHWC 轴 `{0:0,1:3,2:1,3:2}` 映射；普通 runtime 输入（`nhwc=False`）轴不变。
  `Frontend.__init__` 对 dtype 6/7 初始值保存 `vals`（全部）与 `val`（首值）。
- 输出 `meta={dt,n,dims:odims(物理顺序),nhwc,buf}`，`odims[phys]=K`；因此 `Conv → Gather(K=16)`
  输出可直接作为后续 Conv 的 NHWC f16 输入（C=16）。
- `tools/test_xmnpu_onnx_gather.py` 真机 **12/12 PASS**（host interpret==numpy 参考，设备逐位一致）：
  runtime NCHW 输入 f16/i8（axis 1/2/3、K=1/16、int32/int64 索引）4+3 例；
  `Conv(f16 3x3 pad1 16→16) → Gather`（axis 1/2/3、全通道）4 例，以及 `Conv(C=32 3x3) → Gather(0..15) → Conv(1x1 C=16)` 链 1 例（共 12 例）。
- 限制：data u8 未接（`need_u8` 旧 helper 按 4 字节/元素计数）；indices 仅常量 1-D；Slice/Concat/
  Reshape/Transpose 前端 op 尚无（可用 Gather 覆盖通道/空间抽取；通道拼接/输出交错仍需 scatter/自研写回）。


## 9. Slice 接入与真机验证（2026-12-17 22:46）

- 支持 ONNX `Slice`（opset 10+ 输入形式）：data（f16/i8）、starts/ends（必需）、axes（缺省 0..len-1）、
  steps（缺省 1）均为 1-D 常量 int32/int64 初始化器；step=0/越界/空结果报错。NHWC-flagged rank-4
  张量（Conv/QLinearConv/Gather 输出或 f16/i8 初值）按 ONNX NCHW 轴→物理 NHWC 轴映射
  `{0:0,1:3,2:1,3:2}`；runtime 输入（`nhwc=False`）轴不变、缓冲区为扁平 NCHW。
- 实现：对每个非恒等轴计算 `idx = range(*slice(start,end,step).indices(D))`，逐轴串接现有
  `gather` 图原语节点（`dims`/物理轴/K/idx_hex）；输出 meta 保留 `dims`（物理顺序）、`nhwc`、`buf`。
  多轴切片=多次 Gather（轴序按输入 axes 顺序）；全轴恒等时退化为 `copy` 节点。
- 测试 `tools/test_xmnpu_onnx_slice.py`：**host 8/8、真机 8/8 PASS**（含 padded 缓冲全长逐字节）：
  单轴通道切片 f16、空间 step 切片、int32 参数、i8 负步长反向（end=-17→-1 哨兵）、多轴链式切片、
  `Conv(f16 3x3 16→16) → Slice(axis1 2..10)`（NHWC 映射）、恒等 copy、`Conv(C32) → Slice(4..20) → Conv(1x1 C16)`
  链。参考用同一 `slice.indices` 逐轴 `np.take` 并转物理布局。
- 运行：`tools/mlvenv/bin/python tools/test_xmnpu_onnx_slice.py [--local-only] [--only NAME]`。
