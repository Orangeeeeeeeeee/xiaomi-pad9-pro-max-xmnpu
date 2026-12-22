# xmnpu 工具链状态速览（一页版，2026-12-18 14:30 终稿）

> **口径说明（14:30 终稿）**：§1–§15 为按时间追加的历史记录；当前状态与任务清单以 **§16 终稿**、`sdk/xmnpu/README.md`
> 顶部状态块与最新增补为准。§1 表中的“未实现/gather/scatter”等过期行已被 §10–§16 覆盖（§4 历史遗留清单见
> `notes/xmnpu-integration-qa.md` §4，已完成项不再跟踪）。

> 工作目录：`/vol1/1000/DeepSeek 工作区/小米Pad项目`。分层总览见 `notes/xmnpu-compiler-architecture.md`。
> 设备：玄戒 O3（Pad 9 Pro Max），adb `192.168.233.158:5555`（root，`su -c`），设备目录 `/data/local/tmp/fsr4_npu/xmnpu`，
> 所有 NPU 运行持 `/data/local/tmp/fsr4_npu/.devlock` 排他锁；**禁止动系统分区**。设备时钟：NPU 440 MHz、GPU top 238.74 MHz。
> 注意：本文件只汇总已有真机数据；无设备时仅能 build/编译，无法跑 `*_test.py` 的设备段。

## 1. 已实现 vs 未实现（一图看清）

| 层 | 内容 | 状态 | 证据 |
|---|---|---|---|
| ELF/ABI/loader | `.mida` ELF64 解析/构造、loader 静态复刻、`.k_abi/.k_info/.k_arg` | 完成 | 64/64 模块 round-trip 逐字节一致；自建 single_copyKernel 真机加载执行同原版 |
| 汇编器/基础内核 | `xmnpu_asm.py` DSL + 基础内核（copy/zero/fill/stride/f16/f32/memov/abs/not/branch/pack 等） | 完成 | 真机 29/29 + 后续 ALU/param/cvt/quant 内核集 |
| 一元 ALU / 标量参数内核 | 702/0a ABS、702/05 NOT；fma/scale/clamp 参数内核（slot6/slot7）；整数/浮点 min/max | 完成 | `xmnpu_kernels_alu.py`/`xmnpu_kernels_param.py` 真机通过 |
| CVT / 量化内核 | asm_cvt.elf 8 个转换；quant.elf（f32→s32、s32→f32、quant_u8/i8、clamp_s32）；RNE tie 边界已测 | 完成 | `xmnpu_cvt_ops.py`/`xmnpu_quant_ops.py` 自测与真机通过 |
| tile 内核库 | f32/f16/u8 × add/sub/mul/min/max/copy（18 ELF），TMA 3-buffer 单 tile | 完成 | 真机 **18/18 PASS**（512 lanes） |
| 多 block 配方 | P1={W,R,1} P2={W,R,1,1} P3={W,1,1,1}，dispatchDim[0]=R，bit22=0 | 完成 | 真机 **17/17 PASS**，R=16..8192（32 KB..16 MB）；8 MB ~1.54–1.65 ms ≈15.3 GB/s |
| 图编译器 | `xmnpu_graph_compiler.py`：JSON IR→plan；OPS（copy/zero/fill/not/abs/neg/fma/scale/clamp/cvt/quant）＋TILE_OPS＋stock conv；numpy interpret | 完成 | 5 节点混合图/64 KB 大图 fnv64 MATCH；10 节点 ONNX 图真机 bit-exact |
| elem 逐元素 f32 内核/图节点 | `xmnpu_kernels_elem.py`（512-lane affine/mul+clamp，常量烘焙，3 TMA+3 u32；5 canonical 内核 elem.elf）＋`elem_affine_f32`/`elem_mul_f32` 接入图编译器（canonical→elem.elf，非 canonical→每图 `elem_<hash>.elf`） | 完成（本地 7/7；真机 7/7 PASS 08:28；内核真机 18/18 PASS） | `test_xmnpu_elem.py --verify` 18/18、`test_xmnpu_elem_graph.py --verify` 7/7（task-9/task-11）；`notes/xmnpu-elem-kernels.md` §6/§7 | `test_xmnpu_elem.py` 真机通过（task-9）；`test_xmnpu_elem_graph.py --local-only` 7/7 PASS；`notes/xmnpu-elem-kernels.md` §6 |
| ONNX 前端 | `xmnpu_onnx_min.py`：Conv f16（含 group/depthwise 块对角展开；约束 C%16==0、OC%16==0/OC∈{1,2,4,8}、KH==KW）、QLinearConv i8（symmetric zp=0、可选 int32 bias[1]/[OC]、stride/dilation=1、group/depthwise、对称 pad、per-channel w_scale **OC>32 已解除**（chunk SDP，至 box 上限）；OC=8 或 OC%16==0；KH>1 时 C∈{16,32} 或 C=8+OC%16==0，1x1 任意 C；KH==KW）、Add/Sub/Mul/Min/Max/Relu、Neg/Abs/Identity、QuantizeLinear/DequantizeLinear、Gather（f16/i8，1-D 常量 indices，NHWC 轴映射）、Slice（f16/i8，常量 starts/ends/axes/steps，Gather 链实现，常量索引/反向/多轴/Conv→Slice→Conv） | 完成子集 | `test_xmnpu_onnx_conv.py` 9/9、`groupconv` 8/8、**`test_xmnpu_onnx_qconv.py` 19/19** 真机 PASS（含 OC64/128/224 per-channel、bias p17=5/6/7/8、group2+bias；2026-12-18 00:43）、`test_xmnpu_onnx_gather.py` **12/12** 真机 PASS（22:28）、`test_xmnpu_onnx_slice.py` **8/8** 真机 PASS（22:46） |
| conv（stock raw） | stock `convSplitHW` 20 参数：f16 权重 `[C/16][KH][KW][OC][16]`（16 通道分块，C%16==0；OC%16==0 或 {1,2,4,8}）、i8 `wdst` 重排 + SDP：header 64B `[xs,xb,1,0,1,cs,cb,0×9]`，per-OC 数组 32-chunk×32-float 槽 `off=16+(g*n_active+a)*32`，p17/p18 1..8 选标量/数组组合；s4 TMA box ≤256 floats(1KB)（p17=7 单数组 OC≤224；p17=8 双数组 OC≤96，超限明确报错）；OC=8 或 OC%16==0；仅 stride1/dilation1/group1/方核/对称 pad | **完成** | `xmnpu_conv_ops.py --check-tpl` 17/17；`test_xmnpu_conv_graph.py` 12/12；`test_xmnpu_onnx_conv.py` 9/9、`groupconv` 8/8、`qconv` **19/19** 真机 bit-exact（2026-12-18 00:43） |
| xnnl 混排 | 自研 ELF 节点 + xnnl subgraph 同 arena、顺序执行 | 完成（既有） | 真机 **19/19 PASS** |
| gather/scatter/transpose/pad/concat/归约 | **stock Gather raw ABI 已解码并接入图编译器**：`xmnpu_graph_compiler.py` 新增 gather op（tma desc+va+8 标量），`test_xmnpu_gather_graph.py` 真机 8/8 PASS（i8/u8/f16、axis0/1、通道 Slice/Concat 交错、stride2、tile→gather 链）；ONNX 前端 Gather 已接入（`test_xmnpu_onnx_gather.py` 真机 11/11，含 Conv→Gather NHWC）；`scatternd` ABI 未做 | **Gather 完成（编译器+ONNX 前端），Scatter 未做** | i8 k=8 PASS `e7862b1d…`=ref 等；8/8 真机 bit-exact（22:16） |
| stride2/dilation/group/dwconv/ConvTranspose | stock conv 只支持 stride1/dilation1/group1/方核、对称 pad；xnnl 图 API 的 dwconv 路径已判死刑（f16→status=2 需全 FLOAT；f32 可 create 但输出垃圾不可用；stride2→status=3）；policy 约束 OC≤511 且 512%OC==0、ow%wPerWarp==0；内核选 dwConvOptiK1x1C128/C256/Stride2（29 参），raw 探针进行中；ConvTranspose 无内核 | **未实现（raw dwconv 探查中）** | 见 notes/xnnl-dwconv-probe.md、notes/xmnpu-dwconv-raw.md（进行时）、notes/xnnl-dwconv-args.md（进行时） |
| 图融合/常驻 kernel | 跨节点融合、减少 launch 固定 ~1 ms | **未做** | 5 节点图 graph-launch 1.09–1.47 ms |
| copyin 性能 | 自研 runner 仍走文件/buffer 拷贝，未接 dmabuf/arena 零拷贝 | **未做** | 性能数据为设备内核+launch 口径 |

## 2. 可复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"

# 0) 只读/无设备检查（系统 python3 无 numpy，统一用 tools/mlvenv/bin/python）
tools/mlvenv/bin/python tools/xmnpu_kernels_tile.py build --out artifacts/xmnpu/tile/elfs   # 生成 18 个 tile ELF
tools/mlvenv/bin/python tools/xmnpu_graph_compiler.py ir.json --plan p.plan --expected e.json --print-plan
tools/mlvenv/bin/python tools/xmnpu_kernels_alu.py --selftest                                 # host 侧自检
tools/mlvenv/bin/python tools/xmnpu_conv_ops.py --check-tpl                                   # 模板一致
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py                                 # 全部本地 test_xmnpu_*（26 项，~35s）

# 1) 真机：tile 单/多 block 自测（脚本自动 push + 持锁）
tools/mlvenv/bin/python tools/xmnpu_kernels_tile_test.py --serial 192.168.233.158:5555 --bench
tools/mlvenv/bin/python tools/xmnpu_multiblock_test.py --serial 192.168.233.158:5555 --bench --big

# 2) 真机：图编译器端到端
tools/mlvenv/bin/python tools/test_xmnpu_graph_tile.py --serial 192.168.233.158:5555
tools/mlvenv/bin/python tools/test_xmnpu_conv_graph.py           # 12 例 conv 链/混排
tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv.py            # f16 ONNX Conv 9 例
tools/mlvenv/bin/python tools/test_xmnpu_onnx_qconv.py           # i8 QLinearConv 19 例（bias/per-channel OC<=224/group）
tools/mlvenv/bin/python tools/test_xmnpu_onnx_gather.py          # 12 例 gather 融合
tools/mlvenv/bin/python tools/test_xmnpu_onnx_groupconv.py       # 8 例 group conv
tools/mlvenv/bin/python tools/test_xmnpu_onnx_slice.py           # 8 例 slice 融合

# 3) 真机冒烟（18 项；自动持锁，只写 /data/local/tmp/fsr4_npu 与 /tmp）
bash artifacts/xmnpu/qa/run_device_smoke.sh
```

注意：`tests` 脚本需 `tools/mlvenv/bin/python`（系统 python3 无 numpy）；真机执行自动持 `.devlock` 并 `su -c`。
产物与脚本：tile ELF 在 `artifacts/xmnpu/tile/elfs/`；conv raw 模板在 `artifacts/xmnpu/conv_raw/`；结果 JSON 在 `artifacts/xmnpu/tile|multiblock/results/`。

## 3. 真机验证数据（bit-exact / fnv64 比对）

| 用例 | 规模 | 时间 | 输出 |
|---|---|---|---|
| 5 节点混合 dtype 图 | tile_add_f32→tile_mul_f32→tile_max_f32，tile_add_u8，tile_copy_f16；len=16384 | graph-launch **1.406 ms** | fnv64 MATCH（见旧记录） |
| 64 KB 大图（pattern 16384 元素） | 同上 5 节点 | graph-launch **1.087–1.474 ms** | fnv64 MATCH |
| ONNX 子集 9 节点图 | 混合 f32 等 | 真机 **1.298 ms** | bit-exact（首 8 值 `9d9d24d55e6c3cb3`） |
| conv raw 单节点 | f16 3x3/1x1/5x5、i8 3x3 per-tensor/per-channel | — | EXACT 全部；12/12 链/混排 |
| ONNX f16 Conv | 9 例 | — | 9/9 bit-exact（含 C=32/64、OC=4/8、1x1 C32） |
| ONNX i8 QLinearConv | 10 例 | — | 10/10 bit-exact（group 5 例 + 1x1 C=24） |
| tile 单内核 18 项 | f32/f16/u8 × add/sub/mul/min/max/copy（512 lanes） | 单 launch ~0.75–0.86 ms | 18/18 PASS |
| 多 block 17 项 | R=16..8192，32 KB..16 MB | — | 17/17 PASS；8MB ~1.54–1.65ms（~15.3 GB/s） |
| xnnl 混排 19 项 | xnnl conv + 自研 ELF 节点同 subgraph | — | 19/19 PASS |

### 图编译器 conv 基准（2026-12-17 21:45，`xmnpu_kgraph_run --iters 30`，f16 3x3 pad1，avg）
- 单层 64×64 C16→OC16：0.933 ms；128×128：1.147 ms；256×256：1.749 ms；两层 3x3 链 64×64：1.051 ms。

## 4. 遗留问题 / 下一步

1. **算子级缺口**：stride2/dilation/group（stock conv 不支持，xnnl 拒绝）、dwconv（xnnl group=C 待定位，raw dwConvGeneral 待探针）、ConvTranspose、gather/scatter/transpose/pad/concat/归约、UINT8 ReLU 近似。FSR4 Kind 需要 k2s2、3x3 depthwise、partial conv、ConvTranspose k2s2、channel concat/pad。
2. **conv 约束**：f16 C%16==0；i8 OC=8 或 OC%16==0（OC=4/6/12/18/20/24/40/56/72 FAIL）；f16 INPUT C=8 在 xnnl 被拒但 raw 可用；K' 对齐规则只有有限数据点。
3. **ISA 未解**：d00 标量、600 f32 SUB 原生、f16 SUB、mode=2、602 b4=04–09/33/34、512 b3=0x13、slot≥6、W>512 等（见 `xmnpu-isa-vmem-alu.md` §10）。
4. **性能/融合**：单节点 launch 固定 ~1 ms 占比高；跨节点融合/常驻 kernel/减少 TMA 往返未做。
5. **gather 接入**：raw stock gather ABI 已验证并接入 `xmnpu_graph_compiler.py`（8/8 真机 PASS，notes/xmnpu-gather-raw.md §5）；待接 ONNX 前端（Slice/Concat/stride2 抽相位）、抓 `scatternd*` ABI、确认多 TMA store gid 上限（xnnl 用 0,1,2,…）。
6. **工程化**：`xmnpu_kgraph_run` 的 TMA 简写 `WxR` 映射 P3 待修；ELF 无校验和；cvT/quant 内核需与图编译器 OPS 保持同步。
6. **SDK 同步**：本文件、`notes/xmnpu-compiler-architecture.md`、`sdk/xmnpu/` 需在每次真机验证后同步更新（本次 20:13 已并入 xnnl dwconv 结论；raw dwconv 探针进行中）。

## 5. 关键笔记索引
`xmnpu-compiler-architecture.md`（总览）、`xmnpu-elf-format.md`、`xmnpu-loader.md`、`xmnpu-asm.md`、`xmnpu-isa-draft.md`、
`xmnpu-isa-vmem-alu.md`、`xmnpu-kernels-alu.md`、`xmnpu-isa-tile-smem.md`、`xmnpu-tiler.md`、`xmnpu-multiblock.md`、
`xmnpu-graph-compiler.md`、`xmnpu-runner.md`、`xmnpu-kernel-graph.md`、`xmnpu-xnnl-mix.md`、
`xmnpu-isa.md`、`xmnpu-asm.md`、`xmnpu-cvt-f16.md`、`xmnpu-param-abi.md`、
`xmnpu-conv-feasibility.md`、`xmnpu-conv-raw.md`、`xmnpu-gather-raw.md`、`xmnpu-onnx-frontend.md`、`xmnpu-onnx-frontend.md`、`xmnl-dwconv-probe.md`、`xmnl-dwconv-args.md`（进行中）、`xmnpu-dwconv-raw.md`（进行中）。

## 6. FSR4 路线 / MVS 最新结论（2026-12-18 00:46）

- **相位拆解（`notes/xmnpu-stride2-ct2d-design.md`）**：p0/p3/p6 stride2 = 4 个输入相位 1x1 conv 求和
  （离线 f32 int32 相位和逐字节验证）；CT2D p9/p11/p13 = 单 conv OC=4*cout 堆 4 相位权重 + 单 gather
  交错（W2≤32 真机 exact）；全分辨率需按 32-pixel 块 gather/自研写回。p0 f16 4 相位 + host quant
  真机 129/10240 mismatch (maxerr=1)，源于 f16 相位输出舍入；bit-exact 需自研 f32 累加内核。
- **stock gather**：K 硬上限 **64**（K=65 FAIL）；TMA 无任意 byte stride/零 stride 广播；chunked gather
  （1920 宽末块）真机 exact；`notes/xmnpu-mvs-probe.md`。
- **SDP（convSplitHW s4，i8→i8）**：`d=acc*xs+xb; q=d*cs+cb; y=clamp(RNE(q),-128,127)`；
  header 64B + per-OC 数组 32-chunk chunked 布局；p17/p18 1..8；s4 box ≤256 floats；f16 SDP 忽略、
  混合 dtype 不支持；已接入 `xmnpu_conv_ops.py`/`xmnpu_graph_compiler.py`/`xmnpu_onnx_min.py`，
  QLinearConv per-channel OC>32 + bias 真机 19/19 PASS（`notes/xmnpu-conv-raw.md` task-4 节）。
- **MVS 自研**：512-lane ALU + TMA 粗估 5–30 ms/pass（FSR4 全 pass）；无 FMA、无 im2col/gather 指令、
  VMEM load/store 固定宽度；建议优先 stock gather+conv 组合与 kc-asm 稠密 cvt/quant，完整融合内核成本高。

## 7. 2026-12-18 03:10 更新（Round 7）

- **已交付并真机验证**：ONNX 前端 Gather（f16/i8，12/12）、Slice（8/8）、QLinearConv per-channel OC≤224 /
  bias（19/19）、conv_raw + SDP 全模式、gather raw 接入图编译器（8/8）、稠密 CVT 5 内核 +
  stock quant 图节点（`test_xmnpu_dense_cvt.py` 24/24；`test_xmnpu_quant_stock.py` 49 例 PASS）。
- **当前缺口**（`notes/xmnpu-fsr402-approx.md` gaps）：G_relu_clamp_i8、G_residual_add_epilogue、
  G_grouped_partial_conv_concat、G_grouped_output_quant、G_stride2_conv_exact、G_ct2d_int32_interleave、
  G_interleave_gather；dense cvt/quant 已由本轮补齐。
- **进行中**：task-7（kc-conv）FSR4 pass0 全设备端到端（gather+4×1x1 f16 conv+tile_add+stock_quant，
  64×40 先）；task-8（kc-asm）自研 deinterleave/interleave 相位 tile 内核（f16/i8，full-width，
  解 CT2D 写回与 gather K≤64 限制）。
- **新笔记**：`xmnpu-dense-cvt.md`、`xmnpu-quantraw.md`、`xmnpu-fsr402-approx.md`、`xmnpu-fsr402-port.md`、
  `xmnpu-stride2-ct2d-design.md`、`xmnpu-mvs-probe.md`、`xmnpu-gather-raw.md`、`xmnpu-onnx-frontend.md` §9+。
- **工具**：`xmnpu_kernels_dense.py`、`xmnpu_dense.py`、`xmnpu_quant_stock_ops.py`、`xmnpu_fsr402_*.py`。

## 8. 2026-12-18 03:45 更新（Round 7，kc-conv task-7）

- **FSR4 pass0 stock-kernel 设备端到端 PASS**（`notes/xmnpu-fsr402-p0-e2e.md`，`tools/xmnpu_fsr402_p0_e2e.py`）：
  `gather pad7→16 + 相位 gather + 4×convSplitHW 1x1 f16 + tile_add 树 + device epilogue（f16epi/primary）`
  在真机 64×40（1 块 19 节点，DeviceSync 4.3ms）与 320×240（6 块×40 行，114 节点，71.0ms）均通过；
  y32 vs exact 1.26%/1.41% 1-LSB，device y32 vs primary 0.07%/0.09%。
- **新发现的两条 stock 静默限制（大形状必看）**：
  1. gather `dispatchDim z = outer` 在 `outer > 65535` 截断（320×240 全图 outer=76800 丢末尾 11264 行）；需分块。
  2. convSplitHW f16 1x1 pad0 C=16 OC=16 在 `p5+p6 >= 0x80000`（输入+输出估计字节和）时确定性损坏；
     单 p5 或单 p6 超 256KB 不触发（40×128 C16→OC32 p6=327680 pass；64×128 C16→OC8 p5=262144 pass）；
     边界 64×128 C16→OC16 sum=524288 fail，51×160 sum=522240 pass。行分块保证 `< 0x80000`（320×240 用 40 行，
     sum=512000）。f16 3x3/i8 边界未扫，图编译器尚未加通用 guard。
- 代码/产物：`artifacts/xmnpu/fsr402_p0e2e/{results.json,plan_*.xkg,device_*.log}`；
  依赖未改共享文件：conv/gather/quant/cvt/dense ops + `xmnpu_fsr402_approx.py`。

## 9. 2026-12-18 04:05 更新（Round 7，kc-conv task-10，p3/p6 e2e 本地）

- **p3/p6（int8 in/out，双半 per-channel scale）端到端图本地 PASS**（`notes/xmnpu-fsr402-p36-e2e.md`，
  `tools/xmnpu_fsr402_p36_e2e.py`、`tools/test_xmnpu_fsr402_p36.py`）：
  `dense_s8_f16 -> gather 行/列相位 -> 4×convSplitHW f16 1x1 -> tile_add_f16 树 -> dense_f16_f32 ->
  elem_affine_f32(in_scale,bias) -> elem_mul_f32(1/out_scale 向量) -> stock_quant_f32_i8(scale=1)`；
  elem 节点直接走 GC 接入（kc-elem），每图 `elem_*` ELF 用 `GC.write_elem_elf` 生成。
- 本地四 case vs `approx primary` **0 mismatch**；vs exact：64×40 p3 89/5120、p6 31/2560，
  320×240 p3 2561/153600、p6 1095/76800（全 max 1 LSB），4 相位 conv 输出 bit-exact。
  `test_xmnpu_fsr402_p36.py --local-only` ALL PASS（含 1080p row_chunks：p3 25 块/p6 13 块，22 行/块）。
- **真机待跑（blocked）**：设备 ~03:50 重启后 `su` 丢失（uid=shell；`/system/bin/su` 等均无；`adb root`
  生产版不可用），04:05 仍如此。root 恢复后跑
  `tools/xmnpu_fsr402_p36_e2e.py --verify --shape 64x40 --diag` / `--shape 320x240`（设备目录
  `/data/local/tmp/fsr4_npu/xmnpu/fsr402_p36e2e`）并补回 e2e note §6 与 results.json。

## 10. 2026-12-18 07:55 更新（Round 7，elem/phase 内核落地、设备锁屏与离线推进）

- **设备阻塞（非代码）**：平板 ~03:50 重启后停在锁屏（`dumpsys trust` deviceLocked=1，
  `strongAuthRequired`；PIN/图案无法代解），KernelSU 内存注入清空：`/system/bin/su` 不存在、
  `adb shell` uid=2000、`adb root` 被 production build 拒绝、`/data/adb` 权限拒绝；
  o3root（o3.st.root1）在锁屏时不可启动，payload `o3p` 单独跑 18 次尝试均 `NO_RECLAIM`。
  用户已选择「跳过解锁，先离线推进」。恢复步骤：解锁平板 → 打开 o3root（或 Shizuku）重新激活 root →
  `adb -s 038BA07247444540 tcpip 5555`（已在 Mac 无线调试）→ 重跑各 `--verify`。
- **elem 逐元素内核（kc-elem，task-9/task-11 本地 PASS，真机 blocked）**：
  `tools/xmnpu_kernels_elem.py` / `xmnpu_elem_ops.py` / `test_xmnpu_elem.py`；
  `artifacts/xmnpu/kernels/elem.elf`（8968 B，md5 `1b531a9c262023c8ed7d2da08d7ee6b0`，5 个 canonical 配置）；
  `elem_affine_f32`/`elem_mul_f32` 已由 task-11 接入 `tools/xmnpu_graph_compiler.py`（支持
  `a`/可选 `b`/`out`/`len=512`/`ka,kb,bias,lo,hi` 等；非 canonical 配置每图生成
  `elem_<md5[:8]>.elf`，`GC.write_elem_elf` 写出）；`test_xmnpu_elem_graph.py --local-only` 7/7 PASS
  （含 C=16 64×40 i8 残差 add+ReLU+requant、两半 per-channel mvec、tail len=1000 等）。
  语义：`y=min(max((a*ka+b*kb)+bias,lo),hi)`（mul: `(a*b)+bias`）。
- **phase deinterleave/interleave 内核（kc-asm，task-8 本地 PASS，真机 blocked）**：
  `tools/xmnpu_kernels_phase.py` / `xmnpu_phase.py` / `test_xmnpu_phase.py`；
  行对用每 block（dispatch=H/2）、W*C≤2048（行对 8KB 窗口），floor(t/C) 用 f32 RNE 技巧，
  partial-lane 掩码 + 多 chunk；`phase_deint_f16`/`phase_int_f16` 已接入 `xmnpu_graph_compiler.py`；
  本地指令级仿真（DSMEM）26 shapes 对拍 OK、graph 37 用例/33 个 per-graph ELF 通过；
  `artifacts/xmnpu/kernels/phase_4458d344.elf`（4936 B，md5 `e5a346379a1ceb81a97ae5b9e266cabd`）；
  真机验证待解锁（首个建议 `test_xmnpu_phase.py --only deint_4x64x16 --verify`）。
- **p3/p6 e2e（kc-conv，task-10 本地 PASS，真机 blocked）**：`tools/xmnpu_fsr402_p36_e2e.py`、
  `test_xmnpu_fsr402_p36.py`、`notes/xmnpu-fsr402-p36-e2e.md`；18 节点/块：
  `dense_s8_f16 → gather 行/列相位 → 4×convSplitHW f16 1×1 → tile_add_f16 树 → dense_f16_f32 →
  elem_affine_f32(in_scale,bias) → elem_mul_f32(per-channel 1/out_scale 向量) → stock_quant_f32_i8(scale=1)`；
  本地 4 case vs approx primary 0 mismatch、vs exact 1.2–1.7% max1 LSB；1080p-like 分块 p3 25 块/p6 13 块。
- **p0 e2e（kc-conv，task-7 已完成，真机 PASS）**：`tools/xmnpu_fsr402_p0_e2e.py`、
  `test_xmnpu_fsr402_p0.py`、`notes/xmnpu-fsr402-p0-e2e.md`；64×40 19 节点 4.3ms、320×240 6 块 114 节点
  71.0ms；y32 vs exact 1.26%/1.41% 1-LSB，device vs primary 0.07%/0.09%；发现 gather outer≤65535 截断
  与 conv f16 1×1 `p5+p6≥0x80000` 损坏两条 stock 限制（均已用行分块规避）。
- **新任务（离线阶段，设备恢复前的推进）**：
  - task-12 kc-fsr402-ct2d：stage2 p9/p11/p13（CT2D+skip+interleave）离线 e2e 图（kc-conv）。
  - task-13 kc-fsr402-body：stage3 8 个 CNB/FNB exact i8 body pass 离线图模块（kc-elem）。
  - task-14 kc-fsr402-exactconv：stage4 自研精确相位卷积内核（f32/i32 累加）离线实现+仿真（kc-asm）。
- **SDK**：`sdk/xmnpu/` 已同步 tools/notes/src/artifacts（含以上新增）；根 `notes/` 87 篇。

## 10. 2026-12-18 08:40 更新（设备 root 恢复；p3/p6 与 CT2D 真机 PASS）

- 设备 08:27 root 恢复（`su -c id` uid=0 ksu；03:50–08:24 `su` 缺失期间仅本地验证）。
- **p3/p6 e2e 真机 PASS**（task-10）：`tools/xmnpu_fsr402_p36_e2e.py --verify --shape both`；
  `artifacts/xmnpu/fsr402_p36e2e/results.json`。64×40 p3/p6 device vs local 4/5120、1/2560；
  320×240 p3/p6 143/153600、51/76800（0.04–0.09%，max 1 LSB）；device vs exact 1.25–1.70% max 1 LSB。
  `notes/xmnpu-fsr402-p36-e2e.md` §6 已更新；`tools/test_xmnpu_fsr402_p36.py --verify` 容差改为 max 1 LSB & ≤0.5%。
- **p9/p11/p13 CT2D 真机 PASS**（task-12）：`notes/xmnpu-fsr402-ct2d-e2e.md`；
  `artifacts/xmnpu/fsr402_ct2d_e2e/results.json` 的 `device` 字段。
  64×40：p9/p11 device vs primary 1/5120、1/10240 (max1)，p13 1835/20480 (8.96%, max 0.0078)；
  320×240 列分块（先切 body 列再块内 conv，p9 22/p11 33/p13 30 节点，max_col=32，Kmax=64）：
  device vs host 29/153600、68/307200、7446/614400（0.019%/0.022%/1.21%，max 1 LSB/0.0156）；
  device vs exact 0.55%/0.47%/42.31%（与 primary 预测一致）。
  真机修复：`ELFS` 需含 `demo_add_f16_mul.elf`（p13 tile_mul_f16）与 `demo_add_f16_add.elf`；
  320×240 全量 conv 会触发 stock 尺寸损坏（p11/p13 `p5+p6>0x80000`；p9 C=64/OC=128 30×40 也观察到 co
  62900/153600 f16 不一致），改为先 gather 切 body 列再做块内 conv（每块 `p5+p6=368640`）后全部 PASS。
- 仍缺 `dense_f32_f16` 稠密原语：p13 图路线 vs primary 7.6–9.0%（≤2 ULP）；补该原语后可 bit-exact。

## 11. 2026-12-18 09:10 更新（task-13 stage3 body 精确图离线 PASS）

- **stage3 body 8 pass 精确图离线 bit-exact PASS**（task-13，kc-elem）：
  `tools/xmnpu_fsr402_body_e2e.py`、`tools/test_xmnpu_fsr402_body.py`、
  `notes/xmnpu-fsr402-body-e2e.md`；`--selftest` 8/8 PASS（decomposition + IR + plan/ELF +
  emit-dir 检查全过），p1/p2/p12（20x32x16，103 节点）与 p4/p5/p10/p7/p8（137/241 节点）
  输出 vs `fsr4_ref`/golden npz 0 mismatch。fnv64：p1 `99701bc99b92d64c`、p2
  `ca852f3b85d16be3`、p4 `b485eaecc0cd57f8`、p5 `5a25322f27857bc6`、p7 `4d206f30cf303515`、
  p8 `6ae54f3e91d70bde`、p10 `125ccef42a278b89`、p12 `53ce187e673fe81a`。
- 做法：i8 精确 f16 conv = 输入 base-16 两数位 + 权重按 T 选 base-16/base-8/8 位平面
  （每层 4/6/16 conv，单输出≤2048、f32 和≤32768 精确）；epilogue 逐 op 复刻 fsr4_ref f32
  舍入；分组残差/分组输出量化用 per-half 常量向量 + elem；partial conv 用 gather 切片免 concat；
  l2 按 ≤64 输入通道分块。约 3.2–5.5 MB buffer/pass。真机未跑（task-13 为离线），接入契约
  与 ELF 清单（convSplitHW.elf、dense_cvt.elf、quant.elf、elf30_gatherFloat.elf、
  per-pass `elem_<hash>.elf`，并集 `elem_1eaca351.elf`）见 `notes/xmnpu-fsr402-body-e2e.md` §4。
- `notes/xmnpu-fsr402-approx.md` §11 已追加；共享 `tools/xmnpu_graph_compiler.py` 未改。
- README 待 lead 统一：工具表新增 `xmnpu_fsr402_body_e2e.py` / `test_xmnpu_fsr402_body.py`，
  笔记索引新增 `notes/xmnpu-fsr402-body-e2e.md`。

## 12. 2026-12-18 09:22 更新（task-15 真 exact p0/p3/p6 图 e2e 离线+真机 PASS）

- **exactconv 真 exact 修正**（task-15，kc-asm）：参考从 `f32sum` 诊断近似改为 `fsr4_ref` 真 exact
  （`run_p0` 单累加器顺序成对和；`run_fusedconv` int32 和 → `(acc*w_scale)*in_scale+bias` 两次独立乘 →
  `*(1/s)` RNE）。`tools/xmnpu_exactconv_ops.py` / `xmnpu_kernels_exactconv.py` 已更新；
  重建 `artifacts/xmnpu/kernels/exactconv.elf` **40496 B md5 `f6595503b719600d4713179bad27e61b`**。
  单内核：合成 9/9 + 真机 p0/p3/p6（64x40 & 320x240，+seed1）vs 真 exact 全 0 mismatch
  （`notes/xmnpu-exact-conv.md` 顶部与 §7）。
- **图编译器 exactconv 节点 + p0/p3/p6 端到端图**：
  `tools/xmnpu_fsr402_exact_e2e.py`、`tools/test_xmnpu_fsr402_exact_e2e.py`、
  `notes/xmnpu-fsr402-exact-e2e.md`；共享 `tools/xmnpu_graph_compiler.py` 最小 hunk 集成
  `EXACT_OPS`/`_exact_spec`/`exactconv` 编译与 interpret（当前 md5 `c794f8acb85e4bf67094ce921e2fcbb7`，
  含 kc-conv 的 `_conv_mem_check`），关键坑：`EO.tma_arg_strings` 固定 `A/B/C` 名必须替换成图实际 buffer 名
  （否则 runner 自动分配 4KB 垃圾窗 → `StreamSync=14`）。
  - 图：p0 = phase_deint_f16(64x40)/host pack_a(320x240) → exactconv P0 → elem_affine(1/out_scale) → stock_quant(scale=1)；
    p3 = exactconv P3 → elem_mul(两半 1/s) → stock_quant；p6 = exactconv P6A+P6B → tile_add → elem_affine(w_scale)
    → elem_affine(*in_scale + bias) → elem_mul(两半 1/s) → stock_quant。
  - 离线（interpret）与真机（kgraph runner + flock `.devlock`）**12/12 PASS**：64x40 seed0、64x40 seed1、
    320x240 seed7、320x240 seed1 的 p0/p3/p6 全部 vs 真 exact 0 mismatch，设备逐字节==host interpret。
    fnv64：64x40 p0 `8664452f5d5bef0c` p3 `8ec1f7883c2bc4e3` p6 `a5a1a04c75e52a31`；
    320x240 p0 `34d8fb201e44ca4d` p3 `aff7abfad317e49f` p6 `07f6b158ba5f7b90`；
    额外 seed1 见 `artifacts/xmnpu/fsr402_exacte2e/results.json` 与 note §5。
  - 回归：dense_cvt/phase/elem/elem_graph/quant_stock/conv_graph/gather_graph/onnx_qconv/onnx_conv 本地全 PASS。
- **限制**：p0 320x240 因 W*C>2048 用 host `EO.pack_a`；p3/p6 输入 s8 相位仍 host 预打包（phase 内核仅 f16）；
  本 e2e 为每 pass 独立链路（输入取 `AP._exact_inputs` 上游输出，未重跑整网）。
- README 待 lead 统一：工具表新增 `xmnpu_fsr402_exact_e2e.py` / `test_xmnpu_fsr402_exact_e2e.py`；
  笔记索引新增 `notes/xmnpu-fsr402-exact-e2e.md`。

## 13. 2026-12-18 10:20 更新（task-16/17/18 交付；全链 task-19 进行中）

- **task-17 真 exact CT2D（kc-asm，10:13 完成）**：`xmnpu_fsr402_exact_ct2d.py` / `test_...` /
  `notes/xmnpu-fsr402-exact-ct2d.md`；`exact_ct2d.elf` 15448 B md5 `c0445ca9d530731596819339b962a742`
  （`ExactConv_s8_ws8_p1_c64_o128_f32Kernel`(p9)、`_c32_o64_`(p11)、`_c16_o32_`(p13)）。
  路线：q_fnb/q3 → exactconv s8×s8→f32（OC=4*Cout）→ gather f32 2x2 相位交错 → p9/p11
  elem_affine(acc*ct_scale+b3)+skip(独立加)+elem_mul_f32(inv[oc])+stock_quant；p13 elem_affine →
  dense_f32_f16 → tile_add_f16(bias)。离线 18/18、真机 9/9 PASS 全 0 mismatch（64x40/320x240，seed0/seed1；
  真机 fnv64 见 README 10:19 与 results.json）。320x240 行分块 p11 2×30/p13 4×15，列分块 Wc=32/8（K≤64）。
  接口：`CT.build_pass_ir(pass_idx, x, skip, x_name=..., skip_name=..., row_chunked=..., chunked_cols=..., max_col=32)`、
  `CT.combine_outputs(env,meta)`、`CT.reference_pass`。限制：`x_name`+`row_chunked=True` 暂不支持。
- **task-18 body 8 pass 真机（kc-elem，09:47 完成）**：64x40/320x240 全 0 mismatch（`notes/xmnpu-fsr402-body-e2e.md`）；
  320x240 根因=stock convSplitHW f16 在 `W%16==8 && W>8 && OC>64` 输出损坏（l1_split 拆 OC≤64）+ conv
  `p5+p6>=0x80000` 需行分块（手工 halo/pad0/残差中心行）。
- **task-16 dense_f32_f16 + p13 收敛（kc-conv，09:14 完成）**：`test_xmnpu_dense_cvt.py --verify` 30/30；
  p13 与 primary 误差 ≤1.2–1.35%（≤2 f16 ULP）；conv guard 9/9。
- **进行中**：task-19（kc-conv）：14-pass 真 exact 全链（`tools/xmnpu_fsr402_full.py`；64x40 起，含设备侧
  相位打包、320x240 分段/pad 方案；本地 0 mismatch + 真机 --verify）；task-20（kc-elem）：全链独立复核 +
  480x360/640x480/960x544 离线扩展性 + 性能外推；task-21（kc-asm）：FSR 4.1.0 静态模型与 O3 适配性评估
  （`notes/xmnpu-fsr410-feasibility.md`，仅静态离线，不改代码）。
- 注意：`tools/xmnpu_graph_compiler.py` 被多 agent 共享，改动用最小 hunk 并先读最新文件。

---

（以下保留旧版本供参考）历史摘要见上文 §1–§12；完整内容见 README 与各 notes。

## 14. 2026-12-18 10:45 更新（task-19 全链 64x40 单图真机 14/14 0 mismatch；task-22 启动）

- **task-19（kc-conv，10:43 完成）**：`xmnpu_fsr402_full.py`/`test_xmnpu_fsr402_full.py`/`notes/xmnpu-fsr402-full-chain.md`。
  64x40 单图 1723 nodes/63 in-files/plan 995,827B/3,182 buffers 47.91MB/11 ELF 354,272B：
  本地+真机 14/14 0 mismatch（dev==host==ref，final `c2e8670c422a5b89`，真机 2.1–2.4s 不含 push/pull）。
  320x240 per-pass 本地 14/14 0 mismatch（final `df2f33b7d7790e7f`），设备单图受阻于 GC/runner 无
  concat/输出子区间写（note §6）；480x360 p6 padding 测试 0/172800。
- **新任务 task-22（kc-conv）**：`kc-fsr402-320p`——给 GC/runner 加输出子区间/跨步写回或 2D copy/concat 原语，
  完成 320x240 设备单图 14/14；写范围含 graph compiler、kgraph_run.cpp、full.py、notes 等。
- **task-20（kc-elem，进行中）**：独立复核 `xmnpu_fsr402_review.py`/`test_xmnpu_fsr402_scale.py`；
  64x40/320x240/480x360 本地 14-pass 0 mismatch（480x360 final `6086b5ead78cade0`）；480x360 真机代表 pass
  在执行；notes 待写。480x360 p6 n_pix=2700 需 padding 的根因已并入 full.py `column_chunks` 统一逻辑。
- **task-21（kc-asm，进行中）**：FSR 4.1.0 静态模型与 O3 适配性评估（notes/xmnpu-fsr410-feasibility.md，离线只读）。
- SDK 已同步 task-17/19/20 工具、notes、results（大 npz 未同步）；README 10:19/10:45 节。

## 15. 2026-12-18 14:10 更新（task-32 集成 QA：本地 26/26 PASS、真机抽测 18 项 PASS）

- **本地 QA**：`artifacts/xmnpu/qa/run_local_tests.py`（四并发，results.json/logs）26/26 PASS（34–35s）；
  修 2 处测试内过期断言：`test_xmnpu_exactconv.py` 单 phase 的 A 缓冲大小；`test_xmnpu_fsr402_body.py`
  expected_op_counts 按 `_fnb_plan_shapes` 的 l1_split 推导。共享库未改。详见 `notes/xmnpu-integration-qa.md`。
- **真机抽测（18 项，~2min；只写 /data/local/tmp/fsr4_npu，不碰系统分区；`run_device_smoke.sh`）**：
  dense_cvt 30/30；elem 18/18；phase 37/37；conv_graph 12/12；gather_graph 8/8；graph_tile 4/4（0.988ms）；
  onnx conv 9/9、groupconv 8/8、qconv 19/19、gather 12/12、slice 8/8；fp8_quant --device --no-full-chain PASS；
  exactconv synth 9 例 PASS、real p0/p3/p6 64x40 0 mismatch；fsr402_exact_ct2d 9/9 0 mismatch（320x240）；
  fsr402_p0 --verify --shape both PASS（64x40 129/10240、320x240 290/307200）；fsr402_p36 4/4 PASS（≤1 LSB≤0.5%）；
  fsr402_fast 64x40 ALL PASS（dev_vs_host 26863B，PSNR 47.87，主路线 f16 舍入）。
- **未重跑**：fsr402_full --verify --all（480/640 exact，kc-conv 13:55 报 0 mismatch）、fsr402_scale --verify|--full-review、
  fsr402_fast --shapes 480x360,640x480,960x544（13:34 已 PASS）、fsr402_body/ct2d --verify、fsr4_fp8 --device。
- **文档审计**：详见 `notes/xmnpu-integration-qa.md` §4。已修：本文件标题/§2 命令/本节；README 顶部 QA 块 + 快速用法。
  待 lead：README 目录表补新工具、外壳“当前状态”段重写/简化、清理 `sdk/xmnpu/` 根旧副本（xmnpu_graph_compiler.py 等）
  与 `sdk/xmnpu/artifacts/xmnpu/` 嵌套误拷；补同步 `tools/test_xmnpu_fp8_decode.py`、`notes/xmnpu-fp8-analysis.md`、
  `artifacts/xmnpu/{fsr402_body_e2e,fsr402_e2e,fsr402_exacte2e,qa}`。


## 16. 2026-12-18 14:30 终稿（全部任务完成；SDK 快照定稿）

### 16.1 当前能力清单（截至 14:30）
- **基础/汇编/ISA**：ELF round-trip 64/64；loader/ABI；基础内核 11 项、ALU/param/CVT/quant 内核；tile 18/18；多 block 17/17；图节点；xnnl 混排 19/19。
- **原语/内核**：conv raw（f16/i8/group/SDP per-OC+bias OC≤224/96，19/19 QLinearConv、9/9 Conv、8/8 group）、Gather stock raw（8/8 图节点、12/12 ONNX）、Slice（8/8）、dense CVT 5 内核 + stock quant 8 节点（24/24）、elem（i8 逐点 + 独立 f32/f16，18/18）、phase（37/37）、exactconv（f16/f32/i8/CT2D/p0/p3/p6/p9/p11/p13，含 fp8 11 规格；5/5+9 例真机 PASS）、FP8 quant/dequant（真机 4 组 PASS）。
- **FSR4 4.0.2**：
  - i8 exact 全链 14 pass：真机 64x40（4s/1 段）、320x240（per-pass+分块）、480x360（9,553 节点/25.2s，final `6086b5ead78cade0`）、640x480（15,718 节点/45.6s，final `1db8b9e6f479922f`）、**960x544（27,369 节点、arena 22.0MB、buffers 0.512GB、12 段、final `56eff91651b3122a`、inst+launch 10.5s / verify 88.3s）** 全 0 mismatch（device==host==ref）。
  - **1080p 离线 compile-only**：128,698 节点、plan 116.5MB（arena 84.1MB + kept 1.96GB）、62 段、4,759 chunks、24.7s、final_ref `d9e5a5d1054db4f9`；未真机/未全量 interpret（内存/耗时外推见 README 14:24 节）。
  - fp8_no_scale 严格链：64x40 三配置真机 14/14 0 mismatch（857 节点，inst 84–89ms+launch 15ms）；320x240 设备==本地 14/14 0 mismatch（447MB）；vs `fsr4_ref_fp8` 差异归因 host 顺序累加。
  - fast 近似链 + 真实 GPU pre/post e2e：320x240 52.12dB、480x360 54.84dB、640x480 51.37dB；temporal3 52.80–54.84dB；GPU pre 0.2–0.5ms/post 0.2–0.4ms；墙钟主耗 runner 启动/IO。
  - exact 全链 + GPU pre/post（task-29）：320x240 83.91dB、64x40 84.89dB、480x360 temporal f0/f1/f2 83.91/63.94/61.76dB（1-ulp 经 int8/history 级联，非 bug）。
- **交付物**：workspace `tools/`（xmnpu_*、test_xmnpu_*、fsr4/e2e* 等）、`notes/xmnpu-*`、`artifacts/xmnpu/{...}`；SDK `sdk/xmnpu/` 清理旧副本并平铺同步（274M，无 tmp）。

### 16.2 复现命令（终稿）
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py            # 本地 26/26，~35s
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_device_smoke.sh           # 真机冒烟 18 项，~2min（持锁）
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --shape 960x544 --verify   # 960 exact 全链（~90s）
tools/mlvenv/bin/python tools/xmnpu_fsr402_full.py --shape 1920x1080 --compile-only
tools/mlvenv/bin/python tools/xmnpu_fsr402_fp8_full.py --verify --preset balanced --seed 0
tools/mlvenv/bin/python tools/test_xmnpu_fsr4_fp8.py --device            # fp8 真机（--no-full-chain 可选）
```

### 16.3 未解限制与后续方向（可选）
1. **1080p 真机**：当前 runner 每次加载 63k in-files（预计 6–10min/次），需 `timeout 3600s`；优化方向=常驻 runner、权重只读一次/少 hex 文件、分段合并、异步。
2. **全量本地 interpret** 1080p 需 38GB 逻辑 buffer，未跑（当前仅 compile-only + final_ref）。
3. **fast/exact 近似**：fast 链与 exact 链有 PSNR 差（47.87–54.84dB 级）；temporal3 因 1-ulp 经 recurrent 级联导致特征翻转但图像误差不发散；depth/velocity 未实现（仅 pan）。
4. **GPU 侧 wall**：pre/post kernel 本身 0.2–0.7ms，但 DeviceRunner 进程/IO/传输使端到端 3–15s，常驻 runner 是最大优化方向。
5. **未移植**：FSR 4.1.0/4.1.1 Full、4.0.2 fp8 的 480+ 真机（需 arena/分块）、dwConv 原生（f16 不可行、仅 f32 探针路径）、stride2/dilation/非方核通用卷积（当前用相位拆解/stock stride1）、scatter 图节点、跨节点融合/常驻 kernel。
6. **精度**：exactconv 成对通道累加 vs host 顺序累加造成 1-LSB 差异（320x240 fp8 vs `fsr4_ref_fp8`、128x80 p5 等），如需 0 mismatch 需统一参考累加顺序。
7. **心跳/限制（保持）**：设备只 root 不刷分区，写操作仅 `/data/local/tmp/fsr4_npu` 与 `/tmp`，NPU 运行持 `.devlock`；未解锁 bootloader；不改系统分区。

### 16.4 任务终态
- tree-ac58dd6671a9e29b（玄戒 O3 通用内核编译器逆向）：`kc-fsr402-port`、`kc-conv-general`、`kc-gather` 及各子任务（kc-isa/loader/elf/asm/tiler/isa2/cvt/tile/multiblock/kgraph/mix/onnx/conv/convraw/convraw2/dwconv/fp8/fsr402-p0/p36/ct2d/body/exact-e2e/exact-ct2d/full/fast/scale/review/e2e-demo/e2e-fast/qa/960-540/fp8-device/fsr410/fsr411 等）均 **done**；本文件和 SDK 为终稿。

---

## 17. P0 完成与 P1 启动（2026-12-21）

设备安全约束已固化进 `AGENTS.md`：**BL 锁定、仅 KernelSU 软件 root、重启后 root 消失、禁止修改任何系统分区、禁止未验证内核/图导致崩溃重启、真机操作持 `.devlock` 串行并带 timeout**；写操作仅 `/data/local/tmp/fsr4_npu` 与 `/tmp`。

### 17.1 P0 成果（全部本地通过，已提交）
- 规格/模型库：`notes/xmnpu-v1-spec.md`、`models/`（18 模型 prepare、ORT golden、`tools/xmnpu_model_lib.py` 7/7）；3 个模型按预期限制（mobilenetv2_int8 QLinearAdd、shufflenetv2_int8 u8 MaxPool、tinyyolov3 控制流）。
- Graph IR v2 / importer v2：`tools/xmnpu_ir.py`、`tools/xmnpu_onnx_importer.py`（71 ops，29/29 测试；15/18 真实模型可导入，3 个结构化诊断 `E_*`）；`to_legacy_ir` 目前仅 15 个 P0 可降级算子。
- CLI：`tools/xmnpu_compile.py`（17/17）：`compile_model()` / `--onnx`，输出 IR v2/plan/compile_report；P0 限制：仅 f16 权重/输入与旧 conv 约束，f32 模型需 P1 lowering（f32→f16 + 通用 Conv/结构算子）。
- 静态守卫：`tools/xmnpu_guard.py`（39/39；`scan` 328 targets 0 ERROR；豁免按文件 SHA-256 精确匹配；hard 错误永不豁免）；缺口表 `notes/xmnpu-isa-gaps.md`（16 项）。
- 回归：`artifacts/xmnpu/qa/run_local_tests.py` 本地 26/26。

### 17.2 P1 任务分派（M1 目标：mnist / super_resolution / mobilenetv2 / squeezenet11 / resnet18_v2）
- `p1-frontend`（kc-ir，task-38）：`tools/xmnpu_lowering.py` 通用 lowering（IR v2→xkg、f32→f16、结构消除、NCHW/NHWC 布局跟踪、广播逐点/Clip/LeakyRelu、Gemm/MatMul/Conv/GAP 融合接入）。
- `p1-conv`（kc-conv，task-40）：`tools/xmnpu_convgen.py` 通用 f16 Conv 辅助（C/OC pad、group/depthwise 零权重展开、p5+p6<0x80000 行块切分 + halo、MatMul/Gemm→conv、GAP+分类头全窗 conv、权重 hex）。
- `p1-layout`（kc-elem，task-41）：NHWC 通道 pad/slice、Concat/Split、Transpose、zero Pad 原语（graph compiler 节点 + interpret + 测试）。
- `p1-elem`（kc-asm，task-39）：f16 池化内核（MaxPool 2x2s2/pad0、MaxPool 3x3s2/pad1、AvgPool/GAP）与图编译器池化节点，本地仿真后真机最小验证。
- `p1-smoke`（kc-model，task-42）：`tools/xmnpu_e2e_model.py` M1 端到端框架（golden 比较 f16 容差、guard、持锁真机）+ 5 模型验收。
- `p1-guard`（kc-guard，task-43）：`tools/xmnpu_preflight.py` 设备前严格校验（plan+ELF）与流程集成。
- P1 设备纪律：先本地 `interpret/--local-only` 与 guard 0 ERROR，再真机持 `.devlock`、`timeout`、最小规模；任何异常先停并离线分析。

## 18. P1/P2 进展（2026-12-21 21:00，kc-elem）

- **P1 布局（task-41）**：`tools/xmnpu_layout_ops.py`（layout_pad/slice/concat/split/transpose_nhwc_nchw/
  nchw_nhwc/pixel_shuffle_nhwc 等 10 节点 → copy2d/gather 展开；`LO.expand_ir` 挂 GC L520 与
  interpret L1068）；`test_xmnpu_layout_ops.py` 本地 25 + 真机 25 PASS；`notes/xmnpu-layout-ops.md`。
- **P2 TileIR v0/v1（task-45/48）**：`tools/xmnpu_tileir.py` / `xmnpu_tileir_ops.py` /
  `test_xmnpu_tileir.py` / `test_xmnpu_tileir_ops.py`；GC 挂钩 L49/L574-575/L907-911/L1290-1292/
  L1762；27 v0 ELF + 15 v1 ELF（`artifacts/xmnpu/tileir/v1/`，guard 白名单）；真机 v1 15/15 PASS。
- **TileIR reduce + v2（task-56）**：`tile_reduce`（`notes/xmnpu-tileir-reduce.md`，14 ELF 入
  guard §9.16，真机 15/15 PASS ×3 + 80/80）；v2 `rowparam(index)` + f32→u8/i8 输出
  （`notes/xmnpu-tileir-v2.md`，6 ELF `artifacts/xmnpu/tileir/v2/`，本地 32/32、真机 21/21
  PASS ×3；新 ELF 待 kc-guard 白名单）。QA 本地 26/26 PASS。
- 教训：`a20→a00` 同窗口（C）可见，但 store 后到 reload 需 `SYNC7` **且** `SYNC3`（或 NOP）——
  缺 SYNC3 时偶发读到 stale SMEM（~5% 概率，R≥2 时表露）；s32 min/max `602/1d/1f` 探针异常
  未采用，f32→u8/i8 用 f32 域 clamp + `756/0c` 配方。

### 18.1 TileIR v2b / 宽行多 tile（task-59，2026-12-22 01:35）

- **v2b（② i8 min/max/relu/clamp + ③ f16→i8/u8/f32）**：离线 41/41 + 真机
  `--device-only --include-v2b` **8/8 逐字节 PASS**（2026-12-21 22:04–22:06，c21–c28，
  对拍 `GC.interpret`；`notes/xmnpu-tileir-v2b.md` §4）；8 ELF 在
  `artifacts/xmnpu/tileir/v2b/`，kc-guard task-62 入 `REVIEWED_P1_ELF_SHA256`
  （`notes/xmnpu-guard.md §9.19/§9.23`）。未用 `602/1d/1f`。
- **① 宽行（width>512）列向多 tile**：`TileFunc.validate` pointwise v1 放宽到
  `width<=65535`；`TO.node_nodes` 拆 `ceil(W/512)` 个 tile（`subbuf` 别名
  `nid__t<t>_a/b/c`，TMA box 尾块截断 `Wt=min(512, W-512t)`）；GC tile 分支最小 hunk
  遍历多节点+别名+串行链；`canonical_func_key` 对宽行规范化（每 recipe 1 ELF）；
  本地 `test_xmnpu_tileir_ops.py --local-only` **51/51 PASS**（+2 宽例/负例），两 ELF
  `artifacts/xmnpu/tileir/wide/`（`tile_dbd4f042642e.elf`/`tile_755d2fda1724.elf`，
  重 emit 逐字节一致）；kc-guard task-68 复核入册（`notes/xmnpu-guard.md §9.23`；
  guard 82/82、preflight 23/23；c30 `--template-policy` PASS、c31 plain `--allow-waiver`
  PASS）。**真机待 lead 队列放行**（`wide/device/run_device.sh` 已备好，持锁/timeout/
  boot_id/cmp 逐字节）。
- **v2c（TMA 多行 box / row_tiles）已撤除**：真机 c29 失败（行起点=blockIdx 单位步长、
  重叠），代码/产物/白名单（task-66 §9.20）全部回退；教训写入 `notes/xmnpu-tileir-v2.md`
  §7。**内核内循环/TMA 迭代不支持**（与 kc-asm 对齐：ops/TileIR 均 plan 级展开；
  stock `counted_loop_v1` 仅 copy/fill 特例）；P2 缺口清单见同 note §12。
- 测试/回归：`test_xmnpu_tileir_ops.py --local-only` 51/51；guard 82/82；preflight
  23/23；QA 26/26（不涉前端/lowering 改动）。

## 19. 2026-12-22 04:05 更新（kc-asm：P1 ops / f16 池化 / convSplitHW 机制 / task-74 Phase1）

- **P1 f16 池化（task-39）**：`tools/xmnpu_kernels_pool.py` + GC 池化节点（MaxPool 2x2s2p0、MaxPool 3x3s2p1、
  AveragePool、GlobalAveragePool；copy2d/tile_* / stock 复用）；`test_xmnpu_pool.py` 本地 13/13、真机 5 模型 PASS
  （mnist/resnet18/mobilenetv2/avg13/squeezenet；`notes/xmnpu-pooling.md`）。
- **P1 逐点/缺失算子（task-53）**：`tools/xmnpu_ops.py` 挂 GC（`XOPS.expand_ir`）实现 reduce/pad_reflect/
  resize_nearest/div_bcast/exp/softmax/instance_norm/lrn；`test_xmnpu_ops_kernels.py` 本地 8/8 groups PASS
  （LRN 13 例、IN 6 例，含大 C/alpha=0/N=2 等；显著修复：rsqrt FMA term/iter=6、IN N>1 copy2d offset、LRN band
  pad 归一化、two-pass 方差；大偏置 `off=100±0.2` 5 ULP、`1024±0.5` 327 ULP，见 `tools/xmnpu_ops.py`）。
  任意 cols 软最大/exp 多项式走 f32 原语 plan 展开，不新增 ELF。
- **convSplitHW 几何机制（task-58）**：`notes/xmnpu-convsplithw-mechanism.md` 解释 K1 OH=11 OW=14 OC=512 等：
  固定引擎按 `align16(OW)` 行跨距写 output（p6 按 `align512(OW*OC*2)` 分配），溢出部分落到权重 smem C-block0
  （512B/16OC tile，t0=4*(OH-8)）；H=11→tile12 起覆盖、H=12→tile16、H=13→tile20、H=14→tile24；仅写 w<14 的
  14 个分块，故每 tile 14 个坏 OC、2 个保留权重；P1 因 Cascade t24..31 二次污染（112 unmatched）；P5 OC384
  稀疏 pattern 尚未完全解释。kc-guard 的 K1 判据/kc-conv2 宽 pad 规避与此一致。
- **task-74 Phase1（large fma/scale 固定 512-lane f32 pointwise）**：
  `tools/xmnpu_kernels_vecpoint.py`、`artifacts/xmnpu/kernels/tile_pointwise_f32.elf`
  （3936 B，SHA256 `192de77ff9f2509bf8570653a846f87ff57660a6ed2562672e9bbea93ee34cfb`，2 内核
  `tile_6d9f40a85c` affine / `tile_ed0fe47577` scale）、`tools/xmnpu_graph_compiler.py` 最小 hunk
  （fma_f32/scale_f32 `len>4096` 路由；`len<=0`/R>65535 报错）、`tools/test_xmnpu_vecpoint.py` 6 组 PASS。
  回归：lowering 99、compile 17、QA 26/26、ops 8/8、guard 90 tests PASS。
  `--dry-run --models all`：15 个可编译模型中仅 densenet121 plan 改变（1972…→`0ab231787ced5737…`），diff 仅 3 个
  scale 节点（len 100352/50176/25088 → R=196/98/49、dispatch 同）及对应 6 个 buffer 大小，其它模型 SHA 全不变。
  densenet local PASS（max_abs 0.02159，atol_rtol 通过），guard preflight 当前因 ELF 未入册报 4 errors，
  待 kc-guard task-76 入册后随队列做真机；Phase2（elem_affine）暂缓。详见 `notes/xmnpu-tileir-vecpoint.md`。

## 20. 2026-12-22 06:30 里程碑（M1 15/15、TileIR 真机、P2 探针）

- **M1 达标**：18 模型库中 15 个真机逐字节/容差 PASS（`models/reports/m1_*.json`，plan SHA 见各报告）：
  mnist、super_resolution、mobilenetv2、resnet18_v2、squeezenet11、tinyyolov2、densenet121、emotion_ferplus、
  googlenet、inceptionv1、candy、mosaic、shufflenetv2、ultraface_rfb320、efficientnet_lite4。剩余 2 个 int8 模型
  （mobilenetv2_int8 / shufflenetv2_int8，task-79 进行中），tinyyolov3 属 v1 非目标（控制流）不移植。
- **根因修复回顾**：resnet18_v2/squeezenet11 的 NaN/失败最终归因 stock convSplitHW 几何（K=1 未 width_pad 与
  宽 pad 规则），统一 width_pad+slice 修复后全 15 模型真机 PASS；LRN/softmax 标量 fma 超时由 `elem_affine_f32`
  向量路径替代；densenet121 f16 两次舍入改用 BN f32 + tile_pointwise 后默认容差 PASS。
- **P2 TileIR 真机**：`--tile-backend tileir` 物化 `tile_<12hex>.elf` + recipe（`tools/xmnpu_tileir_provenance.py`，
  kc-guard builder 重放 provenance）；googlenet（plan `b89729e8…`，max_abs 4.986e-4 ULP6，17.6s 含编译）与
  densenet121（plan `74a6edaf…`，max_abs 0.023545 fail0，35s 含编译）真机 PASS，off 与 tileir 输出逐位一致。
- **P2 探针**：P-M1-loop `aluLoopProbe`（counted loop + ALU，sha256 `6502085d…`）真机单次 PASS
  （StreamSync=0/DeviceSync=0，1.206ms，out[:8]=1..8，4096/4096 字节一致）；P-L1-pack（3 TMA 描述符 + 2-pass body）
  本地通过但 guard 拒绝（需 `multi_tma_pass_v1` 模板，待 kc-guard 落地），真机待下窗口。详见
  `notes/xmnpu-p2-probes.md`、`notes/xmnpu-p2-loop-semantics.md`、`notes/xmnpu-p2-tileir-interface.md`。
- **守卫/回归**：`test_xmnpu_guard.py` 114/114、`test_xmnpu_preflight.py` 35/35、`run_local_tests.py` 26/26
  （本地独立复跑 PASS）；新增 `E_GATHER_THREADS`（gather K/线程块上限）、`E_CONV_GEOMETRY`（convSplitHW 不安全
  几何）、TileIR 动态 ELF provenance；task-70/71 收尾中。
- **int8 路线**：发现 onnxruntime 1.32 CPU QLinearConv 对通道对 int16 饱和与 ONNX 规范差 1（REF136/ORT135）；
  量化 golden 改用 ONNX ReferenceEvaluator/直接 int32 公式（kc-model task-80 重生成），kc-asm task-79 实现
  QLinearConv/QLinearAdd/QLinearGlobalAveragePool/QLinearMatMul/u8 MaxPool 的前端/lowering/内核（进行中）。
- **真机状态**：设备健康（boot_id `26dedf3e…`、uptime 354k s、root 正常），M1/P2 队列均持 `.devlock` 串行执行。

## 21. 2026-12-22 18:10 里程碑（P3 1080p FSR4 PASS、IO A/B、int8 离线、v1.0 收尾）

- **FSR4 4.0.2 exact 全链真机**：1920x1080 paired packed plan（sha256 `c1d51098…`，118,404,990B，62 段自动分段）14/14 逐位 0 mismatch，final fnv `d9e5a5d1054db4f9`==ref；inst 25.1 s + launch 11.0 s + device 167.9 s；960x544 新 plan（`79185970…` unpacked / `1952a35b…` packed，12 段）同样 14/14 PASS（88.9 s）。证据 `models/reports/p3_fsr4_1080p_device_3.json`、`artifacts/xmnpu/fsr402_full/`。
- **P3 IO/内存**：memplan 默认 15 模型 top buf 6093→3651 MB（-40.1%，1.67×）；`--memplan-regions` 设计 1210.8 MB（5.03×）但真机抽验 **FAIL**（mobilenetv2 s_cwidth_573/582/591/510 带 pad 全 payload 读、copy2d 行内 2 列未写，regions 复用残留；根因已定位、修复设计已记录；默认关闭、实验性、不进 bench，`p3_regions_spotcheck.json` 保留）。IO A/B（`p3_fsr4_io_bench.json`，6 变体全部 14/14 逐位 0 mismatch）：opt_warm vs legacy 960 46.7→36.7 s（-21.4%）、1080 260.7→196.2 s（-24.7%），stage -54~-55%，runner -20~-28%，warm upload 1.82GB→0；`--batch` 64x40 2 job PASS（`p3_batch_64x40_smoke.json`）。
- **P2 生成内核**：TileIR v2b 8/8 真机 PASS；aluLoop 计数循环真机 PASS；reduce_anyd **行带化后 8/8 真机 PASS（18:37，rb2 R=600 prefix sha `15ea185c…`、452 节点、inst 43.3ms + launch 8.2ms，health ok）**——根因确认为 stock tile_reduce 大 grid（R=600）失败，已实现 R>7 行带化（MAX_R_PER_NODE=7/BAND_ROWS=4，本地 406/406）；新 ELF `tile_1179fe1d8031.elf` 入册、旧 rb2 ELF `tile_69281184bb4f`/plan `d0090cf0…` fail-closed、`TILE_REDUCE_MAX_DISPATCH=7` 规则生效（task-101 完成）。`tma_loop_v1` P-L2a v2a 真机 FAIL 冻结（`DEVICE_FAILED_ELF_SHA256/PLAN_PL1_DEVICE_FAILED`）。
- **int8 P1-d 离线**：语义 lowering+interpret 两模型 0 mismatch（max_abs=0），`E_INT8_COMPILE_NOTIMPL` 仍在；exactconv_int8/merge/DD v480 单节点真机 PASS（15:59，ndiff=0，sha `76572381…`）；QAdd/QMM/QGAP/QDQ 切片离线 0 mismatch（QMM mobile 336/shuffle 270；QGAP 4 节点；QDQ 112 core/175 生产化），Shuffle/ReduceMean/MaxPool 设计验证；**QDQ quant 2 项倒数近似被真实 scale 反例否决（shuffle v_409 x=0.035825423896312714 → golden 2/原型 1；mobile v_input_quantized x=-0.5131072998046875 → golden 87/原型 86），生产口径=严格 DD 除法待实现**；见 `notes/xmnpu-int8-p1d-status.md`、`notes/xmnpu-int8-lowering.md` §10–§12。
- **守卫/测试**：guard **166/166**、preflight **53/53**、QA 26/26、reduce_anyd 406/406、tileir loopgen 391 PASS、p3_compare 17/17；v2a/旧大 R ELF fail-closed；TileIR v1/v2/v2b/行带 reduce/elem_affine/quant/dense/int8 slice/FSR4 等 ELF provenance 入册。
- **验收/交付**：`notes/xmnpu-v1-acceptance.md`（逐条+限制）、`notes/xmnpu-p4-final.md`（15 模型真机表+bench）；README 根文档已更新 v1.0 现状；SDK 快照同步与最终 commit 收尾；int8 严格 DD quant 内核离线 PASS（未真机/未登记，不计验收 PASS）。
- **设备**：全程 boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变、root uid=0、未重启、未改系统分区；最近真机操作 17:58（IO A/B 结束）。
