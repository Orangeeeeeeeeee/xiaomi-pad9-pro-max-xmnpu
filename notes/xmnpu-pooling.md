# xmnpu f16 池化（task-39 / P1-ELEM）：MaxPool / AveragePool / GAP

状态：**本地 13/13 PASS，真机 5/5 PASS**（2026-12-21；设备 192.168.233.158:5555，flock+SU+timeout；无新 ELF/ISA）。

## 1. 节点接口（图编译器 / kc-ir lowering）

节点直接写进 `tools/xmnpu_graph_compiler.py` 的 IR JSON；`compile_graph` 与
`interpret` 入口会先调 `xmnpu_kernels_pool.expand_ir(ir)` 将池化节点展开为现有原语，
因此原始 IR/图优化器看到的仍是语义池化节点。

| 字段 | 说明 |
|---|---|
| `op` | `maxpool_f16` / `avgpool_f16` / `gap_f16`（GAP 等价 `avgpool_f16`，KH=H,KW=W,sh=sw=1,pads=0,count_include_pad=0） |
| `in` | `[x]`，单个 NHWC f16 物理 buffer；元素 `(n,h,w,c)` 位于 `((n*H+h)*W+w)*Cp+c` |
| `out` | 输出 NHWC f16 buffer 名（GC 分配） |
| `dtype` | `"f16"`（唯一支持） |
| `N,H,W,C` | batch、输入空间 H/W、**逻辑**通道 C |
| `Cp`（可选） | 物理通道 stride，默认 `ceil(C/16)*16`；`Cp>=C` 且 `Cp%8==0`（f16 行 16B 对齐）；输入字节 `N*H*W*Cp*2`，输出字节 `N*OH*OW*Cp*2` |
| `KH,KW,sh,sw` | 窗口/步长（gap_f16 可省略，见上） |
| `pt,pl,pb,pr` | 上/左/下/右 pad（默认 0） |
| `count_include_pad` | 0/1（默认 0） |
| `ceil_mode`（可选） | 仅支持 0/缺省；1 明确报错 |
| `dilation(s)`（可选） | 仅支持 1；其它明确报错 |

输出空间：`OH=(H+pt+pb-KH)//sh+1`，`OW=(W+pl+pr-KW)//sw+1`。输出 buffer 前
`N*OH*OW*Cp*2` 字节有效（GC tile 节点会按 512 元素对齐 buffer；尾部 padding 不保证）。
`Cp-C` 个 channel 同样按通道独立池化（不影响逻辑 C 通道）。

### 语义约束（不支持时抛 `NotImplementedError`，不静默错）
- **MaxPool**：窗口外 pad 忽略。要求每个输出窗口至少覆盖一个有效输入
  （`-pt+KH-1 >= 0`、`(OH-1)*sh-pt <= H-1`，宽度同理）；此时边界 clamp-gather
  只重复窗口内有效边缘元素，f16 结果逐位精确。支持 `ceil_mode=0` 对称/非对称 pads。
- **AveragePool**：当前只支持 `pads=0` 且满窗口 `(OH-1)*sh+KH==H` 且 `(OW-1)*sw+KW==W`
  （GAP、SqueezeNet AveragePool 13x13/stride13 均满足）。f32 累加（按 `kh` 外层、`kw` 内层
  的 tap 顺序，与 `tools/xmnpu_onnx_importer.py:_fold_pool` 相同），再乘
  `float32(1/(KH*KW))`，最后 RNE 转 f16。
- **Gather 限制**：`OW <= 64`、`N*H <= 65535`、单次 gather 输出 box
  `K*inner*bpp <= 120 KiB`（留 8 KiB 余量 < 128 KiB 共享窗）；超限明确报错。
  `M1` 全部池化形状均通过。
- 不支持：NCHW、i8/u8/f16 以外 dtype、ceil_mode=1、dilation>1、AvgPool 非满窗口/带 pad。

## 2. 展开实现（复用已验证原语，零新 ELF）

`tools/xmnpu_kernels_pool.py`：
- `parse_pool(nd)` L51：校验/归一化，计算 OH/OW、限制检查；
- `_expand_node_fixed(nd, idx, inputs, name_set)` L138：把单个节点展开为原语节点；
- `expand_ir(ir)` L243：IR 中无池化节点则原样返回（零开销），否则复制 IR 并替换；
- `pool_ref(nd, raw_in)` L273：纯 NumPy 参考，与展开/设备逐位一致。

MaxPool（每 tap `(kh,kw)`）：
1. 水平 gather f16：`gatherHalfTmaSt` on `[N*H, W, Cp]` axis=1，
   idx=`clamp(ow*sw-pl+kw,0,W-1)`（f16 box `Cp*OW*2`）→ `[N,H,OW,Cp]`。
2. 垂直 gather f16：沿 H 按输出行分块（`chunk=min(OH,64,floor(120KiB/(OW*Cp*2)))`），
   每块写同一 tap buffer 的行区间（`dst_off`）；`N>1` 时按样本 `src_off/dst_off` 展开。
3. `tile_max_f16`（`demo_add_f16_max.elf` / `DemoAddKernel`，512-lane）按 tap 顺序
   合并，最后一个 tap 直接写节点 `out`；`KH*KW==1` 时单次 gather 写 `out`。
   所有 gather idx 作为显式 `hex:` 输入 buffer（`<out>__pool<idx>_idx<n>`），避免 GC
   内部 `out__idx` 名字复用冲突，也便于 runner `--in-file`。

AveragePool / gap_f16：
1. `dense_f16_f32`（`dense_cvt.elf` / `DenseF16ToF32Kernel`）把输入全部转 f32；
2. 每 tap 的水平/垂直 gather 改用 `gatherFloatTmaSt`（f32 box 检查）；
3. 按 tap 顺序 `tile_add_f32`（`demo_add_f32_add.elf` / `DemoAddKernel`）累加；
4. `scale_f32`（`asm_param.elf` / `scaleF32U64Kernel`，len+scale bits）乘 `f32(1/count)`；
5. `dense_f32_f16`（`dense_cvt.elf` / `DenseF32ToF16Kernel`）RNE 写 `out` f16。

所有 idx buffer 进 `ir["inputs"]`（`hex:`），因此 plan/interpret/设备 runner 都能加载。
GC 仅 3 行小改动（`tools/xmnpu_graph_compiler.py`，当前 md5
`d2ee7ee032025851cc84b36139615a84`，1646 行）：
- L47 `import xmnpu_kernels_pool as PL`（紧跟 kc-elem 的 layout import）；
- L478 `compile_graph` 中 `ir = PL.expand_ir(ir)`（在 `LO.expand_ir` 之后）；
- L1002 `interpret` 中 `ir = PL.expand_ir(ir)`。
仅在模块新增 `xmnpu_kernels_pool.py`；未改 `full.py`/`body_e2e.py`/共享图结构。
没有新 ELF，因此 `artifacts/xmnpu/kernels/pool*.elf` 未新增；复用 ELF 与 sha256 前 16 位：
`demo_add_f16_max.elf 4598ce15ca926578`、`demo_add_f32_add.elf fdb457e0fc75d85d`、
`dense_cvt.elf efb5ffebff15e202`、`asm_param.elf 953ad27fe81e2d57`、
`elf30_gatherFloat.elf 9f607f81c71cc776`（全部在 kc-guard 基线白名单，preflight 豁免基线 WARN）。

## 3. 测试与结果

测试脚本：`tools/test_xmnpu_pool.py`
- 本地：`tools/mlvenv/bin/python tools/test_xmnpu_pool.py --local-only`
  （13 个用例；编译 plan、GC.interpret vs `pool_ref`、plan ELF/kernel 白名单、
  vs ONNX importer `_fold_pool` 逻辑通道对比；本地约 1.0s）
- 真机：`tools/mlvenv/bin/python tools/test_xmnpu_pool.py --verify`
  （默认跑 5 个 `device=True` 用例；每个先跑 `tools/xmnpu_preflight.py <plan>
  --allow-waiver --summary` 必须 PASS，再持锁 `su -c` 执行）
- 真机命令模板（脚本内）：`su -c "{ flock -x 0; cd <rem> && LD_LIBRARY_PATH=
  /data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 timeout 90
  ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. --in-file ... --out-file y:out_y.bin; }
  0< /data/local/tmp/fsr4_npu/.devlock"`；设备目录 `/data/local/tmp/fsr4_npu/xmnpu/pool`。
  输入/idx 由 `emit_in_files` 写 `hex:` buffer；目录一次 `adb push`。

本地 13/13（全部 `pool_ref=OK`，与 `_fold_pool` 逻辑通道 `mism=0, max_ulp=0`；包括 AveragePool）：

| 用例 | 形状 (NHWC, Cp) | 输出 | 展开节点数 | 输出字节 | md5(前8) |
|---|---|---|---|---|---|
| mnist_max2 | 1x28x28x8(Cp16), 2x2s2p0 | 1x14x14x16 | 11 | 6272 | 5540a06c |
| mnist_max3 | 1x14x14x16, 3x3s3p0 | 1x4x4x16 | 26 | 512 | cd9d7d13 |
| squeeze_max1 | 1x111x111x64, 3x3s2p0 | 1x55x55x64 | 53 | 387200 | 48f6db52 |
| squeeze_max2 | 1x55x55x128, 3x3s2p0 | 1x27x27x128 | 35 | 186624 | b7094653 |
| squeeze_max3 | 1x27x27x256, 3x3s2p0 | 1x13x13x256 | 26 | 86528 | a344a702 |
| **squeeze_avg13** | 1x13x13x1000(Cp1008), 13x13s13p0 | 1x1x1x1008 | 509 | 2016 | 0c4474c2 |
| resnet_max3s2p1 | 1x112x112x64, 3x3s2p1 | 1x56x56x64 | 53 | 401408 | 4d9ff59e |
| resnet_gap | 1x7x7x512, gap | 1x1x1x512 | 149 | 1024 | 6c656572 |
| mobilenet_gap | 1x7x7x1280, gap | 1x1x1x1280 | 149 | 2560 | 94e321a0 |
| edge_batch2_max3p1 | 2x9x11x24(Cp32), 3x3s2p1 | 2x5x6x32 | 35 | 3840 | 686e482d |
| edge_avg5x3 | 2x10x9x8(Cp16), 5x3s5s3 | 2x2x3x16 | 62 | 384 | 50525c47 |
| edge_gap_1x1 | 1x1x1x8(Cp16), gap | 1x1x1x16 | 5 | 32 | 9a921893 |
| edge_pool_1x1 | 1x4x6x8, 1x1s1 | 1x4x6x16 | 2 | 768 | 2ae60624 |

真机 5/5（全部 preflight PASS：errors=0、unwaived warnings=0、missing=0；
比较前 `N*OH*OW*Cp*2` 字节逐字节一致）：

| 用例 | 结果 | 字节 | 设备耗时(含 adb shell) | md5 | fnv64 |
|---|---|---|---|---|---|
| mnist_max2 | PASS | 6272 | 0.10-0.11s | 5540a06cdb8abdb3461282b1e216b3ec | 04bbf1242ae465d5 |
| mnist_max3 | PASS | 512 | 0.11s | cd9d7d13bda3681f49e4745db9597ed7 | 6ccd1f35d31be37e |
| resnet_max3s2p1 | PASS | 401408 | 0.20s | 4d9ff59e3b35fefb9d5ae72d835cff4e | a127d4e93d58c5a9 |
| mobilenet_gap | PASS | 2560 | 0.18s | 94e321a056bfdfe2b93b2763eaf9bf81 | b8b0259156d9e709 |
| squeeze_avg13 | PASS | 2016 | 0.41s | 0c4474c229ca1d9ec529b4303565d349 | d5f86c1c0b47199c |

（设备耗时含 adb shell 往返/启动；mnist/squeeze 数据小，主要开销是节点数与 adb 往返。）
注意：`dense_f32_f16` 转尾部 padding 时 NumPy 会打印一次 `RuntimeWarning: overflow
encountered in cast`（来自 `tools/xmnpu_dense.py:130`，对前 L 个有效元素无影响）；
`tools/test_xmnpu_pool.py` 已对该条 warning 做过滤，不影响结果。

## 4. 限制与后续

1. **性能/节点数**：展开为未融合原语；AveragePool 13x13 产生 509 个节点（169 tap ×
   (1 horiz + 1 vert + 1 add) + dense/scale/dense），真实大模型批量池化会有较多 launch
   与中间 buffer。P2 可写专用 512-lane TMA pool 内核（一次 load 窗口内空间 tap、
   max/add 归约，输出 f16），可减少 10-100× 节点数；当前路径作为正确性 baseline。
2. **AvgPool 边界**：仅支持 p0 满窗口；非满窗口/带 pad/count_include_pad=1 需后续扩展
   （会需要 per-output count mask，当前明确报错）。`ceil_mode=1`、dilation>1 未支持。
3. **精度**：AvgPool 用 `acc * f32(1/count)`（无 f32 除法指令）；与 importer 的
   `acc / count` 在 13 本地用例 f16 全逐位一致，但理论极端值可差 1 f32 ULP；若未来
   对照出现 f16 1-ULP 差异，需在 notes 记录并与 kc-ir 协商（优先比 f16 ULP）。
   累加顺序与 `_fold_pool` 完全一致（f32）。
4. **物理布局**：仅 NHWC f16；ONNX NCHW 由前端 lowering/IR 负责（kc-ir 约定物理 NHWC，
   C 可对齐 16）；调用方必须正确给 `Cp`（或依赖默认对齐）。padding channel 也参与池化
   （值为输入 buffer 的 padding 内容；逻辑通道不受影响）。
5. **Magic 限制**：`OW<=64`、box<=120KiB、`N*H<=65535`；M1 池化全通过；更大空间尺寸
   需分块（当前报错）。
6. GC 仅 3 行改动；已与 kc-elem（layout 展开）确认 VCS 无重叠；如 kc-ir 需要
   `AvgPool` 带 pad 或 `ceil_mode` 形状，请另开任务扩展。
