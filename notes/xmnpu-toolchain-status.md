# xmnpu 工具链状态速览（一页版，2026-12-18 14:30 终稿）

> **口径说明（14:30 终稿）**：§1–§15 为按时间追加的历史记录；当前状态与任务清单以 **§16 终稿**、`sdk/xmnpu/README.md`
> 顶部状态块与最新增补为准。§1 表中的“未实现/gather/scatter”等过期行已被 §10–§16 覆盖（§4 历史遗留清单见
> `notes/xmnpu-integration-qa.md` §4，已完成项不再跟踪）。
>
> **最新口径（2026-12-28，ULP Path C）**：用户 m27439 授权 lead 抉择；v1.0 模型级 f16 验收采用声明 atol/rtol（默认 0.02/0.02，mobilenetv2 0.05、candy/mosaic 0.6 特例）；严格 ≤2 ULP 保留为诊断指标（`tools/xmnpu_ulp_report.py`，当前全量 strict Fail），Path A 列为 v1.x；验收 2 状态=**PASS（Path C 口径）**、验收 3/4 仍 PARTIAL；详见 `notes/xmnpu-p4-ulp-fix.md` §0。AB2b 探针 D 单窗获用户 m27439 批准（先离线设计/guard 审查）。
> **最新增补（Round 62，2026-12-25）**：主机/离线集成 ScatterND 常量索引 host MVP + ULP 审计 probe（`ice/integrate-scatternd-ulp @ 06359ba` 基线）。
> cherry-pick `ice/scatternd-const-mvp @ 26f60cb`：`tools/xmnpu_onnx_importer.py` `_op_ScatterND`、`tools/xmnpu_ir.py` ScatterND 注册+`Graph.interpret` 最小 helper、`tools/xmnpu_lowering.py` 显式 fail-closed `E_LOWERING`（host importer/interpret MVP only, no device/runtime lowering）、`tools/test_xmnpu_onnx_scatter.py` 12/12、`notes/xmnpu-p1-scatternd-mvp.md`。
> 语义（已测）：ScatterND reduction=none、indices 常量 int64 initializer、全静态 shape、K==rank(data)、负索引归一化、越界 `E_INDEX_OOB`、重复索引 `E_SCATTER_DUPLICATE_INDEX`；动态 indices/reduction!=none/K!=rank/非静态等清晰诊断。**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver 改动**。
> cherry-pick `free-beam/ulp-audit @ c0ea128`：`notes/xmnpu-p4-ulp-audit.md` + `tools/xmnpu_ulp_probe.py`（诊断，不改阈值/门禁/验收口径）；probe(seed=1/2/42,loop,relu6+hswish,N=4096) max_abs=2.441e-04/7.629e-06/1.192e-07, max_ulp_all=1；审计结论 strict Fail/atol Pass（atol=2e-2 特例），Path A/C 未决。
> 仅主机/离线，未触设备/adb/su/NPU，未真机。全量回归（`.tmp_r62/logs/`，全部 RC=0）：py_compile PASS；scatter 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26；spot gather 12/12 slice 8/8。见 §115 与 `notes/xmnpu-p3-sdk-sync-20261225-r62.md`。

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
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py                                 # 全部本地 test_xmnpu_*（30 项，~38s；R128+；历史轮次 26 项见各轮记录；runner gitignored，见 notes/xmnpu-v1-local-qa-versioning-proposal.md）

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
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py            # 本地 30/30（M1 后 QA 清单），~38s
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
- **守卫/测试**：guard **171/171**、preflight **56/56**、QA 26/26（37.7 s）、reduce_anyd 406/406、tileir loopgen 391 PASS、p3_compare 17/17；v2a/旧大 R ELF fail-closed；TileIR v1/v2/v2b/行带 reduce/elem_affine/quant/dense/int8 slice/FSR4 等 ELF provenance 入册；`int8_quant_dd.elf`（3,776 B sha 35ad9ba5…）builder provenance + SHA pin 入册，slice 两 plan preflight PASS（ waived=22，无 waiver 仍 FAIL）、登记时 device NOT RUN（task-105，§9.42；后续 20:45–20:54 三探针真机 PASS，见 §31）。
- **验收/交付**：`notes/xmnpu-v1-acceptance.md`（逐条+限制）、`notes/xmnpu-p4-final.md`（15 模型真机表+bench）；README 根文档已更新 v1.0 现状；SDK 快照同步与最终 commit 收尾；int8 严格 DD quant 内核离线 PASS（未真机/未登记，不计验收 PASS）。
- **设备**：全程 boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变、root uid=0、未重启、未改系统分区；最近真机操作 17:58（IO A/B 结束）。

## 22. 2026-12-22 20:00 里程碑（P3 fusion 真机 A/B 归档、融合后续设计、1080p runner 构成）

- **task-108（kc-model）真机 A/B**：按 lead option (b) 复用既有 P3 队列证据（源
  `models/reports/p3_device_20261222_1134.json` sha256 `1a86ff53…`，2026-12-22 03:33–03:39Z，status pass），
  **未新开设备窗口**；新报告 `models/reports/p3_fusion_ab_20261222.json`（sha256 `422c0935…`）。densenet121
  tileir f16：base plan `74a6edaf…`，device max_abs 0.023545/ULP10554/fail0/36.245s；affine plan
  `36e44683…`，device max_abs 0.027706/ULP10428/fail0/30.575s；device A/B 932/1000 diff、max_abs
  0.01953125、ULP13081、fail0（声明非逐位，容差内）；local fresh rebuild plan sha/bytes 与 local outputs sha
  与设备报告一致；raw 输出副本 `artifacts/xmnpu/p3fusion/device_outputs/`。历史队列 runner_args 含
  `--split-nodes 3000 --no-inspect`（非 M3 无手工 split 口径，base/affine 同参数，A/B 有效）。
  `notes/xmnpu-p3-fusion.md` §4.4 已补真机 A/B 并更正“未触设备”旧述。
- **融合后续量化**：`artifacts/xmnpu/p3fusion/fusion_next_survey.json`（sha256 `431196ad…`）+
  `survey_fusion_next.py`：15 模型中仅 5 个有 `FusedPointwise` 链；default 142 组/409 子算子/省 264.27MB
  流量 → affine 71 组/208 子算子/省 174.05MB（densenet121 121→62 组，占 affine 流量 97.0%；emotion 13→3、
  mnist 2→0、tinyyolov2 1、ultraface 5 不变）；设计/验收/TileIR 约束与分阶段计划见
  `notes/xmnpu-p3-fusion-next.md` §1（尚未实现新融合内核，densenet 3 输入链与 Div/Exp 需 TileIR 扩展）。
- **FSR4 1080p runner 构成**：`opt_warm` `runner_s=103.987s`（wall_s 196.2，stage_s 19.162，pull_s 1.779，
  runner_seconds 128.0）日志分解：instantiate 25.603s + launch/sync 11.024s + 未计时残余 67.36s（64.8%）；
  残余与 71.7MB 逐行日志/2.17GB post-run fnv/1.84GB 输入/118MB plan 解析相关，但无逐阶段计时不能精确归因；
  `--batch` 仅复用 Rt/模块，不缓存 plan/graph/buffer。常驻/异步方案与收益上限（R0 计时/quiet → R1 常驻 →
  R2 IO/流式 → R3 异步）见 `notes/xmnpu-p3-fusion-next.md` §2，**未改 runner C++、未新上机**。
- **回归（task-108 本地复跑）**：`test_xmnpu_passes` 24/24、`test_xmnpu_p3_compare` 17/17、
  `test_xmnpu_p3_compat` 5/5、`test_xmnpu_guard` 171/171、`test_xmnpu_preflight` 56/56、QA 26/26 全 PASS。
- **设备**：无新真机操作；历史证据 boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、health ok；
  task-108 仍为 local-only 收尾（无 C++/设备改动）。

## 23. 2026-12-22 20:45 里程碑（P3 调度 R0 runner 计时/quiet、R1 常驻设计）

- **task-110（kc-model）**：`tools/npu/src/xmnpu_kgraph_run.cpp` 新增 opt-in `--timing`/`--quiet`，默认
  one-shot/batch 输出不变。`--timing` 输出 `TIMING {json}`（schema `xmnpu.runner.timing.v1`，阶段
  plan_parse/build/instantiate/input_load/launch/stream_sync/device_sync/post_fnv/dump/write/graph_destroy/
  buffer_free/mod_unload/alloc/alloc_init/module_load/inspect + counters）及 batch `BATCH_TIMING`；
  `--quiet` 抑制逐节点/alloc/图/buf 日志并跳过全量 post-run fnv/changed 扫描（`fnv_skipped=1`），保留摘要、
  错误与 `RUNNER_EXIT`。`upload_ms` 固定 0（host adb 侧不计入 runner）。
- **主机验证**：`tools/test_xmnpu_kgraph_runner_cli.py` **7/7 PASS**（mock libxnumd + host runner；默认/--
  timing/--quiet/--quiet --timing/--iters 2/batch/--help）；旧源码 vs 新源码 host 二进制在默认、`--iters 2`、
  `--split-nodes 1`、`--dump out:8`、`--clobber-after-add`、`--chain`、`--no-inspect`、`--verbose` 下归一化
  输出全部相等。旧二进制备份 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_old_6cccfb7a`（179,896B，sha256
  `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`）；新交叉编译
  `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r0`（AArch64 PIE，189,504B，sha256
  `2302b996521c4bd4cdbfa992c89faa6499866e52b8464f85889f2d527da1fbc0`，构建命令见
  `notes/xmnpu-p3-fusion-next.md` §3）。`tools/npu/out/xmnpu_kgraph_run` 未覆盖。
- **R1 结论**：常驻 runner（R1）只完成设计与评估，未在 task-110 实现最小 `--reuse`；需把 62 段
  graph/exec 句柄与 353,855 buffer/alias 映射跨帧持有并重构 per-job 清理，风险超出离线小补丁，建议先经
  lead 批准 R0 真机窗口确认 25.603s instantiate + 67.36s 残余归因后再另立任务实现。设计见
  `notes/xmnpu-p3-fusion-next.md` §2.4/§2.5（含 R1 句柄/每帧缓冲重置/协议/内存风险拆解；R2/R3 后续）。
- **文档/证据**：`notes/xmnpu-p3-fusion-next.md` §2.4/§3/§4 更新（R0 已实现、R1 仅设计）；`notes/xmnpu-p3-bench.md`
  §3.4 补 R0 使用/回滚/证据；`artifacts/xmnpu/p3fusion/runner_r0_evidence.md` 记录 host 测试、构建命令与
  二进制 sha256。
- **设备**：未触设备；R0 真机 A/B 命令、预期（输出逐位一致、TIMING 阶段分解、quiet 日志 KB 级）与回滚
  （push 回旧二进制备份，仅 `/data/local/tmp/fsr4_npu`，不改系统分区/root/ABI）已写入 notes，待 lead 批准。
- **回归**：host runner 7/7；默认/旧源码等价性对比 8 种模式全相等；`test_xmnpu_p3_compare` 17/17、
  `test_xmnpu_p3_compat` 5/5、`test_xmnpu_guard` 171/171、`test_xmnpu_preflight` 56/56、QA 26/26（见本次汇报）。

## 24. 2026-12-22 21:45 里程碑（P3 内存写覆盖证明修复：默认 memplan 4.11×）

- **task-104（kc-p3）**：修复 §21 记录的 regions 真机 FAIL 根因。`tools/xmnpu_memplan.py` 新增按 kernel 精确读写几何
  （TMA3 box / `convSplitHW` VA5 blob / `gather*TmaSt` / `Quant_In*_Gen` / asm ABI 内核，含 `quant_u8/i8` 稀疏写；
  未识别/不可解码 → fail-closed 回退全视图读、不写）；写覆盖证明在 `--memplan` 下**始终开启**：每个读区间须被严格更早
  节点写区间并集覆盖才进 arena（解锁 existing_subbuf_parent/multi_producer/zero_written/read_before_write 软 pin），
  否则 TEMP 顶层 pin `needs_fresh:<reason>`（保留初始零）；`--memplan-regions` 成为兼容别名（同 plan）；
  `tools/xmnpu_compile.py` docstring/CLI help 已同步（与 kc-ir 协调后最小 hunk，仅文档）。
- **结果**：15 个 M1 模型 top-level buf **6093.2→1482.3 MB（-75.7%，4.11×）**（旧默认 3651.4MB/1.67×、旧 regions
  1210.8MB/5.03× 但真机 FAIL）；15/15 模型 base vs 新默认 memplan 本地 e2e **bitwise_equal=True**、全回归通过
  （memplan 37/37、p3_compare 17/17、compat 5/5、compile 28/28、passes 24/24、ir 34/34、lowering 99/99、
  conv_guard 11/11、guard 171/171、preflight 56/56、QA 26/26、fsr402_full/chunks/autosplit 通过）。
  未证明 TEMP 均为真实越界读（gather payload+4096 slack、conv +4096 slack；mnist 14、mobilenetv2 50、densenet 0 等）。
- **文档**：`notes/xmnpu-p3-memory.md` §3.8/§4/§5、`notes/xmnpu-p3-bench.md` §1.1/§4/§5、README P3 行更新。
- **设备**：本轮未触设备；新默认 memplan 真机抽验见 §26（2026-12-22 22:08–22:13 完成，6/6 PASS）。旧 regions FAIL 记录保留于
  `p3_regions_spotcheck.json` 与 §3.7.4。

## 25. 2026-12-22 21:45 里程碑（P3 调度 R0 真机 A/B 通过、残余 67.36s 归因）

- **task-110（kc-model）R0 真机 A/B**：lead 批准单次窗口内执行 `artifacts/xmnpu/p3fusion/r0_device_ab.py
  --run-device --window-approved`，`verdict=pass`、`issues=[]`、A/B 输出逐位相等且 14/14 与 baseline
  raw sha256/declared size/+4096 tail zero/decoded fnv64 一致；preflight/postcheck OK，boot_id
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变，MemAvailable 9,256,652kB、/data free 182,838,468kB；
  旧 runner 未覆盖，新二进制仅 `/data/local/tmp/fsr4_npu/xmnpu/fsr402_full/xmnpu_kgraph_run_r0`（sha
  `2302b996…`）。证据 `artifacts/xmnpu/p3fusion/evidence/r0_20261222_2140/`（result/summary/health/
  timing/runA.log.gz/runB.log/sha256sums）。
- **Run A（`--timing`）**：host_wall 100.917s，TIMING total 100.599s，log 71,703,003B/798,077 行；
  instantiate 23.571s、launch+sync 10.988s、graph_destroy 43.578s、build 12.150s、input_load 4.696s、
  plan_parse 2.554s（含嵌套 alloc 0.918s）、post_fnv 2.853s、write 0.059s、buffer_free 0.092s、未归属
  0.049s。**Run B（`--timing --quiet`）**：host_wall 97.259s，TIMING total 96.887s，log 2,836B/22 行；
  quiet=true、fnv_skipped=1、post_fnv=0；输出仍 14/14 逐位一致。quiet 节省 host -3.658s（-3.62%）、
  TIMING -3.712s（-3.69%）、日志 -71,700,167B（-99.996%），其中 post_fnv 2.853s。
- **残余 67.36s 归因**：graph_destroy 43.58s + build 12.15s + input_load 4.70s + plan_parse 2.55s +
  post_fnv 2.85s + write/其他 0.15s；launch/sync 11.0s 与 instantiate 23.6s 单列。R1 第 2 帧起理论上限：
  省 plan_parse+build+instantiate+graph_destroy+buffer_free/mod_unload≈81.96s，保留 input_load 4.70 +
  launch/sync 10.99 + write 0.06（quiet；默认再加 post_fnv 2.85）≈15.8s/18.6s，需 R1 实现与多帧逐位/
  冷启动验证；单次采样有波动。
- **文档/工具**：`artifacts/xmnpu/p3fusion/r0_timing_parse.py` 增加 decoded prefix fnv64 校验并修正
  alloc/alloc_init 嵌套重复计算（unattributed 转正；已用保存日志重算 result）；`r0_device_ab.py` 支持
  dry-run/selftest 与 double-gated 真机执行；`notes/xmnpu-p3-fusion-next.md` §2.4/§2.6/§3/§4、
  `artifacts/xmnpu/p3fusion/runner_r0_evidence.md` 已更新。本轮未改其他工具；未提交 git。

## 26. 2026-12-22 22:15 里程碑（P3 内存 task-104 真机抽验 6/6 PASS）

- **窗口**：lead 批准单次窗口（22:08–22:13），仅 `mnist` / `mobilenetv2` / `densenet121` 的 base（无 `--memplan`）vs 新默认
  `--memplan` 各一次，共 6 次 device 运行；驱动 `/tmp/kc_p3_run/dev_window_memplan_t104.py`（先 `--check` 本地 dry-run
  PASS；`E2E.run_case(mode="device", timeout=600, allow_extended_device=(densenet121))`，持 `.devlock` flock + timeout；
  每次前后 health：uid=0、boot_id 必须 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime 单调、无残留 runner；失败即停）。
- **记录**：22:03 首次 preflight 因驱动 `health()` 键名 bug（`root_uid0` vs 实际 `root_ok`/`root_id`）中止、`models=[]`、
  0 次 device 运行，保留 `models/reports/p3_memplan_spotcheck_aborted.json`；22:08 首轮（mnist/mobilenetv2 4 次 PASS；
  densenet121 因缺 `allow_extended_device` 被 extended-suite gate 拦截、未触设备）保留 `p3_memplan_spotcheck.json`；
  加 `--resume` 合并后最终报告 **`models/reports/p3_memplan_spotcheck_2.json`**（status=pass），证据
  `models/reports/evidence/p3_memplan_20261222_221209/`（6 份 device.log/report.json + driver.py + report + sha256sums）。
- **结果**（base → memplan；6 次 device rc=0、device compare pass、local interpret vs golden pass、输出逐位一致 0 mismatch；
  plan sha 均可区分）：
  - mnist（off）：plan `5c650c47…` → `57a9f87f…`，plan bytes 26,354→29,615，top buf 650,336→435,296B，
    compile 0.0054→0.0113s，device run 0.148→0.139s，push 0.48→0.52s。
  - mobilenetv2（off）：plan `04a6102f…` → `8fd64076…`，plan bytes 6,862,858→7,727,965，top buf 257,008,572→142,326,328B，
    compile 1.2054→2.8060s，device run 6.232→5.265s，push 11.76→11.87s；旧 regions 失配不复现。
  - densenet121（tileir）：plan `74a6edaf…` → `e3ad7dde…`，plan bytes 4,357,751→4,917,540，top buf 677,481,492→269,134,928B，
    compile 2.137→3.687s，device run 5.013→4.712s，push 19.44→17.73s。
  - 健康：pre/post ok、boot_id 全程不变、root_ok True、uptime 411,461.86→411,772.42s 单调、MemAvailable 9,372,716→8,913,300 kB、
    /data free 182,828,676 kB、other_runner_pids=[]；只写 `/data/local/tmp/fsr4_npu/xmnpu/m1_e2e` 与 `/tmp`，未触系统分区。
- **文档**：`notes/xmnpu-p3-memory.md` 新增 §3.8.1 并更新 §3.8/§4/§5；`notes/xmnpu-p3-bench.md` 头部/§4/§5；README P3/M3 行；
  本文件 §24/§26。默认仍不开启 `--memplan`、冻结 plan sha 未变；task-104 待 lead 确认后 complete；未 git commit。

## 27. 2026-12-22 22:45 里程碑（P3 常驻/复用 runner R1 离线实现完成，未触设备）

- **task-112（kc-model）R1 常驻/复用 runner 离线实现**：`tools/npu/src/xmnpu_kgraph_run.cpp` 新增显式
  opt-in `--reuse N`/`--serve N`（与 `--batch` 互斥、要求 `--iters 1`，默认 one-shot/batch 不变）：
  plan/模块/函数/段句柄（graph/exec）与 353,855 buffer/alias 映射一次性解析/构建并跨帧持有；每帧
  `reset_all_bufs_for_reuse`（in pattern、out/sentinel 0x55、zero 0）→ 重读输入 → 逐段 launch+sync →
  post/write；frame>=1 `inst_calls=0/mod_loads=0/alloc_calls=0`；输出 `FRAME_TIMING`
  （`xmnpu.runner.frame_timing.v1`）逐帧、`REUSE_TIMING`（`xmnpu.runner.reuse_timing.v1`）末尾；
  `{frame}` 输出占位符；instantiate/launch 失败 rc=7/8 统一释放。
- **主机测试**：`tools/test_xmnpu_kgraph_runner_cli.py` 扩为 mock libxnumd（计数/模拟 k0 copy+k1/k2 xor/
  instantiate/launch 故障注入）**12/12 PASS**（原 R0 7 项 + R1 5 项：多帧逐位一致/单次 create+instantiate+
  module load、split 两段、quiet+init 重置、失败清理无泄漏、选项冲突）。
- **交叉编译**：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1`，AArch64 ELF64 PIE，221,992 B，sha256
  `5d80c232c20a40bceec5100422ee0960ae74802d088a83a264da11e5069fb0f7`；复编 sha 一致；仅 4 个原有
  unused-function warning。旧备份 `xmnpu_kgraph_run_old_6cccfb7a`（179,896B）、R0 `xmnpu_kgraph_run_r0`
  （189,504B）与 `tools/npu/out/xmnpu_kgraph_run` 均未覆盖。
- **回归（22:44–22:45）**：p3_compare **17/17**、p3_compat **5/5**、guard **184/184**、preflight **60/60**（当时；22:55 起 65/65 见 §28）、
  QA **26/26** 全 PASS；证据 `artifacts/xmnpu/p3fusion/evidence/r1_offline_20261222/`（runner_cli_test.txt、
  regressions.txt、sha256sums.txt）。
- **文档**：`notes/xmnpu-p3-runner-r1.md`（新增，实现/测试/构建/真机窗口计划/局限）；
  `notes/xmnpu-p3-fusion-next.md` §2.5.1/§4、`artifacts/xmnpu/p3fusion/runner_r0_evidence.md` R1 节、
  `notes/xmnpu-p3-bench.md` §3.4/§4 已更新。
- **未执行**：真机多帧（先 64x40/960x544 快速逐位，再 1080p 冷启动+≥2 稳态帧）**待 lead 精确批准单次窗口**；
  计划只 push 独立 `xmnpu_kgraph_run_r1` 到 `/data/local/tmp/fsr4_npu/xmnpu/fsr402_full/`，持 `.devlock`、
  `timeout`、前后健康检查（boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变），1080p 复用 R0 staging
  并用含 `{frame}` 的新 out_list 逐帧对照 baseline `output_sha256`/fnv64；回滚=继续用旧/R0 runner。
  R1 未真机验证前不宣称收益，15.8–18.6s/帧仍为 R0 阶段扣除后的估算上界。

## 28. 2026-12-22 22:55 里程碑（task-105 item3：P-G1 `gemm_probe_f32` 守卫登记，离线；v3a 已冻结）

- **v3a 冻结**：P-L2a v3a 候选 ELF `7d922e37…b14ff` / plan `1355c70c…4f3ad` 2026-12-22 21:50 单次真机
  FAIL（rc=8，StreamSync/DeviceSync=14，12.070 ms，无输出；control stock unary PASS 1.018 ms，设备健康
  boot_id 不变）。已加入 `DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256`，从 REVIEWED/TEMPLATE
  移出，checker 仅留 forensic；control 保持可用。详见 `notes/xmnpu-guard.md §9.44`。
- **P-G1 gemm 探针登记**（task-103 kc-elem 产出，task-105 item3 kc-guard2 审计；**device NOT RUN**）：
  ELF `artifacts/xmnpu/p2gemm/probe_ProbeGemmOuterF32_9b1b771b76.elf`
  sha `9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66`（2560 B，96 words，86 逻辑）；
  plan K=1/2/3 sha `463ccf1e…3957e` / `7749646a…a6bb0` / `29fbb9ae…5f51a`（与 `arg=u64:1/2/3` 一一绑定）。
  guard 新增 `gemm_probe_f32` 精确 SHA 结构契约（prefix/suffix、A/C 描述符 slot0/2、loop 两次 a00+单 wait+
  f32 MUL/ADD、post a20、markers、count、SYNC7/SYNC3、NOP pad）、plan 精确 SHA 绑定及
  `PLAN_GEMM_PROBE_*` nonwaivable 码、REVIEWED/TEMPLATE 登记、CLI/preflight 支持；未注册/篡改
  `ProbeGemmOuterF32` 报 hard `TEMPLATE_SHA_UNKNOWN`，不可 waiver。详见
  `notes/xmnpu-p2-gemm-audit.md` 与 `notes/xmnpu-guard.md §9.45`。
- **回归数字**：`test_xmnpu_guard.py` **184/184 PASS**；`test_xmnpu_preflight.py` **65/65 PASS**；
  `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**；kc-elem `test_xmnpu_p2_gemm_probe.py` 119/119 PASS，
  `xmnpu_p2_gemm_probe_device.py --check` → LOCAL PREFLIGHT PASS（dry-run）。既有 15 模型/冻结 plan SHA 未变；
  未触设备、未 git 提交。
- **风险与窗口建议**：gemm 与冻结 v3a 共享 stock unary prefix/count word/A_SETUP/`d4c/06` markers/
  计数循环+回边/循环后 SYNC7+SYNC3/stock C_SETUP+`f10`/EXIT+suffix；v3a、v2a 均 FAIL，共享循环/同步
  语义从未真机 PASS。建议先由 kc-elem 做无回边静态展开对照；若 lead 要跑，**仅批准 count=1 单探针首窗口**
  （ELF `9b1b771b…` + `gemm_probe_count1.xkg` `463ccf1e…`），count=2/3 待 count=1 PASS 后另开窗口；
  任何 FAIL 即冻结实际 ELF/plan SHA。当前**未批准/未放行**任何设备窗口。

## 29. 2026-12-22 22:59 R1 真机窗口 1 preflight 失败（已停止，未触运行）

- lead 批准 R1 单次窗口后，`artifacts/xmnpu/p3fusion/r1_device_ab.py --run-device --window-approved`
  在 preflight 阶段失败并停止：960x544 staging 的 14 个 `io_cache` pool 输入文件缺失（设备 io_cache 仅剩
  55 个 1080p 输入；1080p in_list 55/55 在，960 plan sha `1952a35b…`/13 ELF/基线输出均在）；未 push R1、
  未运行任何帧、未尝试 1080p、未重试；old/R0 runner 与基线输出未覆盖；健康正常（boot_id
  `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uid=0、MemAvailable 9,304,684kB、/data free 182,864,864kB、
  runner_pids=[]）。证据 `artifacts/xmnpu/p3fusion/evidence/r1_20261222_2258/`；待 lead 指示下一步。

## 30. 2026-12-23 08:08 R1 真机窗口 2（1080p）失败——runner SIGSEGV（已停止，未重试）

- lead 执行 `r1_device_ab.py --run-device --window-approved --shapes 1080p`（单次、持锁、timeout 900s、
  前后健康检查；1080p 62 段基线 plan `c1d51098…`）：**RUNNER_EXIT=139（SIGSEGV）**，host_wall 9.764s；
  日志 302B，打印 `plan: ../plan.xkg nodes=185541 edges=558244 bufs=353855` 后崩溃；0 帧输出
  （0/14×3）、无 FRAME_TIMING/REUSE_TIMING。preflight PASS、postcheck PASS（boot_id 不变、uid=0、
  runner_pids=[]）。证据 `artifacts/xmnpu/p3fusion/evidence/r1_1080p_20261223_0808/`；远端失败 run_dir
  已清理；R1 二进制（221,992B sha `5d80c232…`）保留但不覆盖 old/R0；未重试。
- 判定：R1 新复用路径在 plan 解析/阶段初始化段 segfault，未进入 NPU launch/sync；非内核崩溃、设备未重启。
  下一步：kc-model 离线根因并出新候选（新文件名/新 SHA）；P3 常驻 runner 收益在本轮窗口未验证。

## 31. 2026-12-23 08:18 补记（int8 task-109/112 设备探针真机 PASS 归档；task-105 §9.42/§9.43 叙述同步）

- **真机结果（2026-12-22 20:45–20:54，lead 批准单次窗口，各单次）**：`quant_dd_shuffle`（plan
  `c4c83c7e…6999`，0.254/1.293 ms）前 90,944 B bitwise == golden（trim sha `26a16286…`，ndiff=0；
  尾 192 B 全 0x00 = zp；首轮比较脚本 bug 的误报经离线复核，未重跑）；`quant_dd_mobile`（plan
  `59ba1761…f370`，0.282/1.416 ms）150,528 B sha `51c86f9b…` == golden（ndiff=0）；`qadd_v339`
  4 节点（plan `ba213683…1f76`，0.557/1.337 ms）75,264 B sha `ca24b00c…` == golden（ndiff=0）。
  boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 始终不变，uid=0，uptime 单调 +0.4~0.6s，
  无 timeout/fault/重启；仅写 `/data/local/tmp/fsr4_npu/xmnpu/int8probe/` 与 `/tmp`。
  证据 `artifacts/xmnpu/int8/device_probes/evidence/{quant_dd_shuffle_20261222_204530,quant_dd_mobile_20261222_205320,qadd_v339_20261222_205405}/`；
  详见 `notes/xmnpu-int8-p1d-status.md §9/§10`。
- **守卫/文档同步**：`notes/xmnpu-guard.md §9.42` 原“device NOT RUN”限定为 19:10 登记时历史状态，
  并指向 §9.43 后续 PASS；`§9.43` 标题与正文补记三探针 PASS（仅覆盖该三条 plan/输入，不等价于通用
  DD quant 语义证明）。`int8_quant_dd.elf`（3,776 B sha `35ad9ba5…9073`）的 provenance/SHA pin
  fail-closed 登记不变；guard **184/184**、preflight **65/65**、QA **26/26** 当前基线未变。

## 32. 2026-12-23 08:14 P-G1 gemm 探针 count=1 真机单次窗口 FAIL（已停止，未重试）

- lead 批准仅 **count=1** 单次窗口（m13995；count2/3 不跑）。执行前 08:13–08:14 复验：
  `xmnpu_guard.py` sha `9f1e2a78…` / `notes/xmnpu-guard.md` sha `e7154932…` 未变；
  `test_xmnpu_guard.py` **184/184 PASS**、`test_xmnpu_preflight.py` **65/65 PASS**；
  `xmnpu_p2_gemm_probe_device.py --check` → `LOCAL PREFLIGHT PASS`（日志
  `artifacts/xmnpu/p2gemm/evidence/check_pass_pre_window.log`）。
- 实际执行（DEV_DIR `/data/local/tmp/fsr4_npu/xmnpu/p2gemm`，`.devlock` flock，timeout 30，
  ELF `9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66` +
  count1 plan `463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e`）：
  **runner rc=8**，`midaModuleLoadData -> 0`、`midaGraphInstantiate -> 0 (0.257 ms)`、
  `LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 (3806.604 ms)`、`graph-launch FAILED`、
  `graph run failed rc=8`；**无输出生成/未比对**；adb 封装 3.92s。与 v3a（`StreamSync=14`/12.070 ms）同为
  launch 后 sync 失败但错误码/耗时不同。
- 健康：before/after boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变；uptime
  `447829.41 → 447833.72` 单调；`su -c id` 前后均 `uid=0(root)`/`u:r:ksu:s0`。
  失败即停、未重试、count2/3 未跑、无其它设备操作。
- 证据：`artifacts/xmnpu/p2gemm/evidence/result.json` sha
  `db1facb772b838b920479b564203cfdb997f0dbbcac06ace57f740bf7f34e1e5`、`count1_runner.txt`
  `04a2ceb3…`、`run_count1.sh` `06fca04b…`、`failure_summary.txt` `27c8f1a5…`。
  已报 lead（08:21）并请 kc-guard2 冻结实际 ELF `9b1b771b…` + count1 plan `463ccf1e…`
  （建议共享同一 ELF 的 count2/3 plan 一并冻结；待 kc-guard2 更新 §9.45）。
- 文档：`notes/xmnpu-p2-gemm-probe.md` §0/§5/§8–§10 已更新（含失败证据、离线线索、无回边静态展开对照
  S1/S2/S3 设计、gemm_v1 替代路径 A–D）；`notes/xmnpu-p2-reduce-gemm-design.md` 顶部补记 P-G1 FAIL。
  后续只离线；任何新 ELF/plan 须先 guard 登记 + lead 新窗口批准。

## 33. 2026-12-23 08:24–08:50 P-G1 gemm ELF/plan 冻结（kc-guard2，fail-closed；不触设备）

- 依据 §32 真机 count=1 FAIL（08:14，runner rc=8/无输出，设备健康），lead 指示冻结实际 ELF
  `9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66` 与三个 plan：
  `463ccf1e…957e`（K=1，executed FAIL）、`7749646a…6bb0`（K=2，NOT executed）、
  `29fbb9ae…f51a`（K=3，NOT executed）；K=2/3 与 FAILED ELF 共用 86-word 逻辑体/计数循环骨架。
- `tools/xmnpu_guard.py`：`DEVICE_FAILED_ELF_SHA256`/`DEVICE_FAILED_PLAN_SHA256` 加入上述 SHA；
  从 `REVIEWED_P1_ELF_SHA256`、`TEMPLATE_ELF_CONTRACTS`、`TEMPLATE_CONTRACTS` 移除
  `gemm_probe_f32`；删除 `_validate_elf_with_template_policy`/`validate_template_policy_elf`/
  `_tp_run_contract`/`validate_template_elf` 的 gemm 自动/显式通路（显式合同报
  `TEMPLATE_CONTRACT_UNKNOWN`，CLI `--contract gemm_probe_f32` argparse rc=2）；`GEMM_PROBE_*`、
  checker、plan hook 与 waiver reason 仅留 forensic 注释。control stock unary
  （`9c2db867…`/`70117471…`，control PASS）保持可用。
- 实测行为：gemm ELF `validate_elf` 4 种 waiver/template_policy 组合全 FAIL（errors=13：
  `ELF_DEVICE_FAIL_RECORDED` + ISA_SYNC×10 + ISA_CTRL×2，waived=0）；三 plan `validate_plan`
  全组合 FAIL（errors=15：`PLAN_PL1_DEVICE_FAILED`×2 + `ELF_DEVICE_FAIL_RECORDED` + ISA findings，
  waived=0）；preflight 所有 aw/tp 组合 FAIL、waived=0。
- 测试改写为 fail-closed：`TestGemmProbePolicy`（guard 7 项 / preflight 5 项）原正例全改为拒绝
  断言、forensic checker 负例保留、tampered/合同/CLI 全部拒绝。回归：
  `test_xmnpu_guard.py` **184/184 PASS**、`test_xmnpu_preflight.py` **65/65 PASS**、
  `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（38.7 s，`FAILS: []`）；15 模型/既有冻结
  plan SHA 未变。
- 文档：`notes/xmnpu-guard.md §9.45` 顶部 UPDATE 记录 FAIL/冻结与风险；
  `notes/xmnpu-p2-gemm-audit.md` 顶部 UPDATE + §9 冻结记录；本 note §33。未改 kc-elem/kc-asm 文件；
  未触设备；未 git 提交。
- 风险：v3a（rc=8/StreamSync=14/12.070 ms）与本 gemm count=1（rc=8/StreamSync=10/3806.604 ms）
  先后在计数循环写回探针上 FAIL；共享计数循环/`d02/13`+`d4c/02` 回边/TMA 自动推进与同步语义
  仍无真机 PASS 证据。后续任何新探针（如静态展开对照）须新 ELF/plan SHA、重新登记、lead 新窗口。

## 34. 2026-12-23 08:30 资产通用性再审计完成（`notes/xmnpu-generality-audit.md`；文档口径修正）

- 产出 `notes/xmnpu-generality-audit.md`：实测清点（186 tools、76 test_xmnpu 文件/291 测试、175 notes、
  18 模型=15 f16 真机 PASS+2 int8 仅离线语义+1 非目标；IR 接受 75 op vs `lowering_ops()` 33）、
  分层结论（L1 f16 静态 CNN 子集可用；L2 生成式内核早期；L3 int8 垂直切片；L4 动态/控制流/非 CNN 未开始）、
  关键阻塞（TMA/计数循环探针 v2a/v3a/P-G1 均 FAIL；R1 1080p SIGSEGV；int8 整图
  `E_INT8_COMPILE_NOTIMPL`；P2 GEMM/Conv/Transpose 生成内核与 P3 融合/常驻未交付）与补齐顺序。
- 文档口径修正：`README.md` 更新为 guard 184/184、preflight 65/65、int8 DD quant 3 探针真机 PASS
  （仅 3 plan/输入）、memplan 默认 4.11×/旧 regions FAIL 默认关闭、P-G1/v2a/v3a 冻结、R1 SIGSEGV、notes 175 篇；
  `notes/xmnpu-v1-acceptance.md` 头部加 2026-12-23 更新注（正文为 12-22 16:22 历史快照）；
  `notes/xmnpu-p3-runner-r1.md §4.2` 记录 R1 1080p FAIL。
- 新增离线工作（不触设备）：task-113 kc-elem P-G1-S1 无回边静态展开对照探针；task-114 kc-conv2 int8 剩余
  算子原型；task-107 kc-ir int8 图级集成（重试）；task-102 kc-asm v2b（v4 生成器在写）；task-112 kc-model
  R1 SIGSEGV 根因。当前真机无放行窗口；所有新内核/plan 需 guard 登记 + lead 批准单次窗口。

## 35. 2026-12-23 08:57 task-114：int8 语义层健壮性/负例诊断补齐（kc-conv2）

- `tools/xmnpu_onnx_int8.py`：`_OP_ALIASES` dtype 中性 op 别名解释器支持；Q/DQ 标量与
  per-axis（负 axis、标量参数 axis 范围、scale>0、u8/i8）严格校验；`lower_int8_graph`
  对 Q/DQ、MaxPool（auto_pad/dilations/storage_order/pads/kernel/u8-i8 输入）、ReduceMean
  （仅 f32）、Reshape（allowzero+元素数）、Transpose（perm）、Concat（axis+形状）、Split
  （axis/split/等分）提前 fail-closed 抛 `E_INT8_*`；解释器运行时同类 `E_INT8_RUNTIME`
  检查；修复 per-axis scale 常量字节解析。
- 测试：`test_xmnpu_onnx_int8.py` **3/3 PASS**（mobile/shuffle golden bitwise 0/1000
  mismatch + 负例/边界）；`test_xmnpu_int8_*.py` 全部 PASS；`run_local_tests.py` **26/26**
- 未改 guard/lowering/GC/ir、未触设备、未 git commit。整图 int8 仍阻塞于
  `E_INT8_COMPILE_NOTIMPL`（kc-ir task-107）与生产化/guard/真机窗口；详见
  `notes/xmnpu-int8-lowering.md §14`、`notes/xmnpu-int8-p1d-status.md §11`。

## 36. 2026-12-23 10:30–11:14 P-L2a v4 探针两轮真机窗口：cleanup2 FAIL / static2 输出错误；guard 冻结（lead）

- 10:30 单窗口 `cleanup2`（`803393d3…`/`4721dc01…`）：rc=8、StreamSync=14/DeviceSync=14 11.020 ms、
  无输出；health OK。10:46 临时解冻 `static2`（`9d6c2735…`/`cc44a9c6…`，核对 stock unary 前导 0..7 +
  计数读取 + 8 行 A/C setup 字节一致、本地 169/169）仅作单次诊断；10:53 运行 rc=0、无 stream 错误、
  设备健康，但**输出错误**：4096 B，got sha `fca7197b…`，want `a4618f45…`；row0 全 1.0、row1
  lanes 320..447=2.0（输入无 1.0）→ loop 去除后 A/TMA 数据通路仍异常；最可疑为 P3 行=2 与 stock unary
  8 行 setup（f00=0x1700c、A 8 行偏移 v0/v2..v8）几何不匹配，或 v4 单行 a00/a20 T=4/5 与 sync 配方。
- 冻结（10:31、11:13）：v4 家族四 ELF/四 plan 全部进 `DEVICE_FAILED_*`；static2 从 REVIEWED/baseline
  移除；guard `test_xmnpu_guard.py` **184/184 PASS**（11:14 复跑）。`.bss=0x20000` 修复与去除循环均未
  解决失败——`.bss` 非根因结论已写入 guard §9.46 / v4 note §7–§8。
- 下一步：task-116（kc-asm）离线构建 v5 `static8`（P3 行=8/8 行 setup/静态展开 8 行）+ 逐词对照
  stock 真 TMA-in-loop（elf17/elf50/Softmax）给 `loop8` 候选；所有新候选需 guard 登记 + lead 批准
  单次窗口。当前无放行真机窗口。证据：`artifacts/xmnpu/p2tmaloop_v4/evidence/`。

## 37. 2026-12-23 13:18–13:22 P3 R2 常驻复用 1080p 真机 PASS；P2 static8 真机 PASS（lead）

- **P3 R2**：`--reuse-stream`（每段 R0 式 graph+exec 重建、instantiate→launch→同步→销毁，
  buffers/modules 常驻）单帧 1080p 单次窗口 PASS：runner_exit=[0]、R2P 517、输出 14/14 与 R0 逐位
  一致、host_wall 96.716 s（frame_total 93.34 s）、health OK、remote run_dir 清理。
  证据 `artifacts/xmnpu/p3fusion/evidence/r2_1080p_20261223_1320/`（详见
  `notes/xmnpu-p3-runner-r1.md §4.7`）。R1b 根因=32k handle 耗尽（R1c subgraph 为 1/14 输出，
  已记录为非默认路径）。
- **P2 v5 static8**：修正 runner `--in-file NAME:PATH` 参数顺序后单次窗口 PASS：runner rc=0，
  instantiate 0.352 ms、launch/sync 2.209 ms，输出 sha `06d97fbc…` 与 expected 逐位一致，
  health OK、清理完成。证据 `artifacts/xmnpu/p2tmaloop_v5/evidence/evidence_20261223_132237/`
  （详见 `notes/xmnpu-p2-tmaloop-v5.md §10`）。loop8 仍 offline-only、未登记、未执行。
- 之前 13:21:50 的 static8 窗口因脚本 `--in-file file:a` 顺序错误在 runner 解析层 rc=1 拒绝
  （`cannot open in-file a`，未执行内核），已记录并修正后重跑一次；两次均健康、无重试。
- **guard**：§9.48 登记 gemm S1/S2（`a1d1ffc0…/a0b307e5…/111d70b2…`）与 static8
  （`61bfad37…`）及四个 plan；`test_xmnpu_guard.py` 184/184、新登记回归
  `test_xmnpu_guard_gemm_v5_registry.py` 5/5 PASS；loop8 保持 fail-closed。
- 尚未真机：gemm static S1/K2/K4（窗口脚本 kc-elem 在做）、loop8（offline-only）。
- 下一步：gemm S1 单窗；int8 整图 compile 接入（kc-ir 进行中）；P4 交付与本地提交。

## 38. 2026-12-23 13:35 P1 int8 整图 compile 接入（kc-ir task-107）

- `tools/xmnpu_int8_ops.py` 新增 `lower_graph(ir)`：语义 IR（xmnpu_int8_semantic_v1，
  `interpret_ir` 精确参考）保持不动；compile 期唯一展开入口，子 IR 局部名重命名 g_*，
  丢弃未引用旧常量；qconv→proto exactconv、qadd/qgap→DD 原型、qmatmul→1×1 qconv、
  reshape→字节保持 copy2d；未覆盖 op 抛 E_INT8_OP_UNSUPPORTED。
- `tools/xmnpu_compile.py` 量化路由在 compile 前调 lower_graph（line ~639），保留
  E_INT8_* 结构化诊断；`--analyze-only` 不再 KeyError；compile_node 仍按 per-node hook
  抛 E_INT8_COMPILE_NOTIMPL（保留语义路径契约）。
- 端到端（无设备）：mobilenetv2_int8（69 节点）compile_model → status ok，
  native_qdq_converted=3、int8_native_expanded=69、GC 节点 190,564；plan 102,254,277 B
  sha 54303e13822c87dd0b6e1fa557f1c5099a326f37a3cc90585076530b67c8cdca；按 io_layout
  注入 NHWC 后 GC.interpret 输出与 golden 逐位 0 mismatch（golden sha 08e522ed…）。
  QDQ 真实参数切片 plan 4261 B sha 044caf56…，0 mismatch；--opt/--memplan 一致。
- 负例：shuffle 整图在 maxpool_u8 抛 E_INT8_OP_UNSUPPORTED（hint），CLI exit 2、
  无 Traceback/plan；per-axis QDQ→E_INT8_QDQ_UNSUPPORTED 等。
- 回归：graph_compile 9/9、onnx_int8 3/3、p3_compat 6 OK、guard 184、preflight 65、
  QA 26/26（35.0s）；全部 test_xmnpu_int8_*.py PASS。
- 未覆盖：shuffle 的 transpose/concat/split/maxpool/reduce_mean；非 per-tensor QDQ、
  非 0 权重 zero_point、batch!=1/channels_last=1 QGAP、非 1×1 QMM。102 MB plan/190k
  节点真机前需 guard 审核与最小超时冒烟（本轮未触设备）。

## 39. 2026-12-23 14:30 P2 gemm S1b 几何匹配对照真机 FAIL（冻结）

- S1b：80 词内核与 S1 逐词相同（无回边/无计数循环），A/C box 改 8 行（与 stock unary
  setup 一致）、input/output 16 KiB，仅比较 row0；expected 按真实 elementwise 语义
  `acc=+0.0; prod=rn(row0*row1); out=rn(acc+prod)` 独立重算（row0 常量 -1.5）。
- 单次窗口 14:30：runner rc=0、instantiate 0.234 ms、launch/sync 38.876 ms、无
  StreamSync/DeviceSync 错误；但 row0 511/512 f32 不同（got `40014d20…` vs want
  `6d7cef74…`，含 -inf/NaN/1e34 量级，rows1..7 为 0）；设备健康、清理完成、无重试。
- 结论：TMA setup 与 box 行数不匹配的几何假设被证伪；根因转向内核数据通路
  （a00 T=4/5、load-wait/同步、init 地址/几何、MUL/ADD 写回、.dsmem 符号缺失等），
  kc-elem 离线复盘；S1/S1b/K2/K4 全部冻结，static8 仍为真机 PASS 基线。
- 证据：`artifacts/xmnpu/p2gemm_static/evidence_s1b_20261223_143049/`；guard §9.51。

## 40. 2026-12-23 15:01 v5safe 静态链审查登记（P2）

- kc-guard3 独立审查 `notes/xmnpu-guard-review-v5safe.md`：v5safe ELF `34c7a8f9…` 144 词
  与真机 PASS 的 static8 `61bfad37…` 逐词相同（仅 kernel/module 名不同）；8 个链式 plan
  （chain1..chain8）结构/参数/buffer/expected 均通过独立复核；未登记 strict 仅 policy-only
  （d4c/06×2 + d60 sync×16）；loop8 保持拒绝/offline-only；多节点共享 ELF/shared 复用是
  最大剩余风险。
- lead 登记 ELF 与 8 个 plan（guard §9.52）；strict PASS（waived=18），`--no-waiver` FAIL；
  guard 184、preflight 65、registry 7、v5safe 1189、v5safe `--check/--audit` rc0。
- 下一步：kc-asm 写 v5safe 单窗设备脚本（chain1 先行，独立 pin ELF/plan/input/expected、
  持锁、timeout 30、健康检查、单次、清理），lead 批准单窗；PASS 后才批准 chain2。

## 41. 2026-12-23 15:21 v5safe chain1 真机 PASS（P2 静态链）

- v5safe 审查/登记完成（guard §9.52；ELF `34c7a8f9…` + chain1..8 plans；
  `test_xmnpu_guard_v5safe_registry.py` 6/6）。
- chain1 单窗（15:21:51，evidence
  `artifacts/xmnpu/p2tmaloop_v5safe/evidence/evidence_20261223_152151/`）：runner rc=0、
  launch/sync 1.171 ms、1 node/2 bufs `b0/b1`、out 16384 B sha `9a406d16…` == expected；
  health OK（boot_id 不变、uid=0）、cleanup ok、无残留、无重试；远端 runner
  `ae37d85a…`（171072 B）已验证。
- 修正：kc-asm 设备脚本初稿 pin 旧仓库 runner `6cccfb7a…`，lead 以设备锁只读实测远端
  `ae37d85a…` 后改 pin；repo `tools/npu/out/xmnpu_kgraph_run`（6cccfb7a）未推送/未使用。
- 下一步：脚本扩展 chain2（2 node/3 buffer、plan `d93ea5d1…`、input `0f4a593b…`、
  expected `a1faee8d…`），离线 check PASS 后 lead 批准单窗；PASS 后再评估 chain3..8。

## 42. 2026-12-23 15:30 v5safe chain2 真机 PASS（P2 多节点静态链）

- 脚本扩展 chain2（34/34 tests、--check chain2 PASS；chain3 仍 rc=4 拒绝）。
- 单窗 15:30:07（evidence `artifacts/xmnpu/p2tmaloop_v5safe/evidence/evidence_20261223_153007/`）：
  plan 2 node/3 buffer b0..b2、deps n0->n1、同一 ELF/fn 2 次、shared 0x20000；instantiate
  nodes=2、launch/sync 1.014 ms、out 16384 B sha `a1faee8d…` == expected；health OK
  （boot_id 不变、uid=0）、cleanup ok、无残留、无重试。
- 结论：同一 ELF 多节点（N=2）复用/依赖调度在真机通过；下一步分阶段批准 chain3..8
  （每窗单次），重点看 N=8 时 shared/DSMEM 资源与执行时间；loop8 保持拒绝。

## 43. 2026-12-23 15:37 v5safe chain3..8 真机全部 PASS（P2 N=1..8 静态链）

- 脚本支持 chain1..8（40 mock tests；check 全 PASS；loop8 rc=4 拒绝）；lead 逐窗单次执行
  chain3..8，全部 runner rc=0、out 16384 B 与 expected 逐字节一致、instantiate 0.56–1.16 ms、
  launch 1.07–1.68 ms、health OK（boot_id 不变、uid=0）、cleanup ok、无残留、无重试。
  N=3..8 out sha 依次 `141ca349…`、`b1b547ee…`、`a25ddfdf…`、`0f1b2012…`、`c6dec91d…`、
  `8054f25a…`；证据 `artifacts/xmnpu/p2tmaloop_v5safe/evidence/evidence_20261223_1537*/`。
- 结论：同一 ELF 的 N=1..8 依赖链（8 节点×shared 0x20000、9 buffer 144 KiB）真机逐位通过，
  多节点实例化/调度/shared 预算未发现问题；静态链不能宣传为 loop8 替代，loop8 继续拒绝。
- 回归：test v5safe 1230、v5safe_device 40、v5 278、v4 174、guard 184 全 PASS。

## 44. 2026-12-23 16:09 S1c a 真机 PASS、b 真机 FAIL（P2 gemm 数据通路根因）

- a（3 参数/u64@slot4，static8 144 词核体不变）：单窗 PASS，instantiate 1 node、launch/sync
  1.374 ms、out 16384 B sha `06d97fbc…` == expected；health OK、cleanup ok、无残留。
  证据 `artifacts/xmnpu/p2gemm_static/evidence_s1c_a_20261223_160906/`。
- b（仅 word8 `d44`→`d02/13` count read）：单窗 FAIL，launch/sync 39.750 ms、out 16384 B
  sha `3035aac5…` ≠ `06d97fbc…`，4096 个 f32 全为 1.0（A 窗口未加载）；health OK、cleanup
  ok、无残留。证据 `artifacts/xmnpu/p2gemm_static/evidence_s1c_b_20261223_160917/`。
- b ELF `9991c0f1…`/plan `ec5fbf76…` 已移入 guard DEVICE_FAILED（§9.54）；a 保持 PASS 登记；
  c 已审查登记但未执行（device NOT RUN）；S1b/S1/K2/K4/loop8 状态不变。
- 结论：3 参数布局排除；word8 `d02/13` 位于 TMA setup 前并替换 `d44` forward branch 是已确认
  的破坏因子；S1b 的失败至少含此因子；c 的数据体因子待定（暂停，待决策）。

## 45. 2026-12-23 16:10 S1c c 真机 FAIL（P2 gemm 根因收窄）

- c（stock 骨架 + S1b 20 词数据体，无 count read）：单窗 FAIL，instantiate 1 node、launch/sync
  1.069 ms、row0 2048 B sha `1bc8b4d8…` ≠ expected `6d7cef74…`（511/512 不同，6 NaN/55 inf），
  rows1..7 全部非零垃圾；health OK、cleanup ok、无残留。证据
  `artifacts/xmnpu/p2gemm_static/evidence_s1c_c_20261223_161032/`。
- c ELF `9a471c35…`/plan `be9fe559…` 移入 guard DEVICE_FAILED（§9.55）；S1c 三路结果：
  a PASS（3 参数/u64@slot4 无害）、b FAIL（word8 count read 破坏 TMA/控制流）、c FAIL（S1b
  数据体本身错）。S1b 失败由 b 因子 + c 因子共同解释；`a00 T=4/5`/body TMA-sync-MUL 为剩余
  根因；S1/S1b/S1c_b/S1c_c/loop8 全部 fail-closed。

## 46. 2026-12-23 17:57–17:59 S1d 真机 PASS、S1f 真机 FAIL（GEMM 根因收敛）

- 前置：kc-guard3 审查 S1d–S1g（`notes/xmnpu-guard-review-gemm-s1x.md`，235 行
  sha `1193d1c4…`），结论可登记、无 hard finding；lead 登记 guard §9.56（ELF/plan 四对）；
  设备脚本 main guard 错位由 lead 修复，test 重跑 72/72；`--check s1d..s1g` 均 PASS。
- **S1d 单窗 PASS**（17:57:29，evidence `evidence_s1d_20261223_175729/`）：runner rc=0、
  instantiate 0.312 ms、launch/sync 1.477 ms、1 node/2 buf、out 16384 B sha `41410b51…`、
  row0 2048 B sha `6d7cef74…` == expected、health before/after OK（boot_id `26dedf3e-…`
  不变、uid=0）、cleanup ok、attempts=1/retry=false。S1c_c 数据体仅把 word47 load-wait
  low 0x7000→0 即通过 ⇒ **H1 成立：word47 low 0x7000 是 S1c_c 失败根因**。
- **S1f 单窗 FAIL**（17:58:01，evidence `evidence_s1f_20261223_175801/`）：runner rc=0、
  instantiate 0.292 ms、launch/sync 37.868 ms、out 16384 B sha `3035aac5…`（4096 个 f32
  全 1.0）≠ expected `06d97fbc…`；health/cleanup ok、attempts=1、无重试。
  v5 static8 仅 word8 d44→NOP 即 TMA load 未生效 ⇒ **word8 d44 是必需指令，H2 被否定**。
  S1f ELF `cecfef5a…`/plan `4f45f79f…` 已移入 guard DEVICE_FAILED（§9.57）。
- S1e（low=0x1000）按审查规则不执行（s1d PASS 后跳过）；S1g 登记保留但暂停（s1f FAIL
  后不换 variant 续跑）；S1/S1b/S1c_b/S1c_c/S1f/loop8 全 fail-closed；S1e/S1g device NOT RUN。
- 结论：2×a00 `T=4/5` + MUL/ADD 数据体在 stock 4 参数/word8 d44 骨架、word47 low=0
  下 row0 正确（S1d）；d44 不可删、不可换 count read（S1f/S1c_b）；3 参数/u64@slot4
  无害（S1c_a）。下一步 kc-elem 离线做完整 8 行 S1h 探针与 d44 语义分析（不触设备）。

## 47. 2026-12-23 18:15–18:21 R2M 多帧（`--frames 3`）真机 PASS（P3）

- 门禁：`r2m_device_ab.py --check --frames 3` PASS（mock suite 18/18），`--preflight-only`
  PASS；runner 新二进制 `xmnpu_kgraph_run_r2m` sha `69fe00f0…`（245,152 B），旧 R0/R1/R1b/R1c/R2
  二进制均未覆盖。evidence `artifacts/xmnpu/p3fusion/evidence/r2m_1080p_20261223_1816/`。
- 真机单窗：64x40 smoke PASS → 1080p 3 帧 runner exit 0；R2P 1523 条，末条
  `R2P end frames_ok=3 requested=3 rc=0`；host_wall 285.8 s，setup 3.313 s，frame totals
  92.893/96.077/92.839 s，teardown 0.159 s；frame0 alloc 1469 次/2.174 GB，frame1/2
  alloc_calls=0、mod_loads=0；每段 `open_fds=1496 need<=12016 budget=32704`。
- 输出 3 帧 ×14/14 与 R0 baseline 逐位一致（sha256/fnv64），`all_frames_bitwise_equal_baseline=true`；
  postcheck/cleanup OK（boot_id `26dedf3e-…` 不变、uid=0、无残留 runner、run_dir 已清理）。
- 结论：R2 `--reuse-stream --frames 3` 多帧复用真机 PASS；每帧仍按 62 段重建 graph+exec。
  R1c `--reuse-subgraph` 输出错误仍待隔离实验；1080p 默认继续 R2 `--reuse-stream`。

## 48. 2026-12-23 22:21–22:25 int8 整图真机 PASS（shuffle/mobile；xpad copy2d 行广播修复）

- 补记 S1h（P2 GEMM 探针，18:42:41 单窗 PASS，evidence
  `artifacts/xmnpu/p2gemm_static/evidence_s1h_20261223_184241/`）：expected 8 行均
  等于 row0（sha `6d7cef74…`），仅验证 row0 探针数据而非完整 8 行 GEMM；详见
  `notes/xmnpu-p2-gemm-static.md` §17.8 与 guard §9.58。
- int8 终版 xpad/copy2d 修复：旧 `_make_xpad_recipe` 的 `src_row=1, copy=Wp*C`
  行广播被 TMA p1/p2 张量宽截断（每行只写 1 字节）；改为等宽 strip 常量 +
  等宽 copy2d，`xmnpu_graph_compiler.py` 对 `src_row<seg_max` / `dst_row<seg_max`
  的 copy2d 直接拒绝。前置 memplan written-const pin 与 gate const-bundle
  `--in-file` 覆盖校验一并生效（详见 `notes/xmnpu-int8-p1d-status.md` §19）。
- 真机双模型 PASS（attempts=1/retry=false，health OK、boot_id `26dedf3e-…` 不变、
  cleanup OK）：
  - shuffle：plan `81787c59…` / 47,400,113 B，manifest `562a700e…`，consts=2,228，
    tar `922036f4…`；out 4096 B（compare 4000 B）sha `3f13694c…`，diff=0、max_abs=0；
    22:21:02–22:21:43，`artifacts/xmnpu/int8_full/evidence_shuffle_int8_20261223_222102/`。
  - mobile：plan `1c4e92dd…` / 113,337,583 B，manifest `9a56bed3…`，consts=4,645，
    tar `1ae894c7…`；out 4096 B（compare 4000 B）sha `08e522ed…`，diff=0、max_abs=0；
    22:23:42–22:25:31，`artifacts/xmnpu/int8_full/evidence_mobile_int8_20261223_222342/`。
- 离线门：`xmnpu_int8_full_device.py --check --variant all` 两变体 CHECK PASS，
  guard strict errors=0（waived 4604/5651）；`test_xmnpu_int8_ops_proto.py` PASS
  （108 层 QConv host interpret 0 mismatch），`test_xmnpu_int8_graph_compile.py`
  13/13 PASS，`test_xmnpu_int8_qdq.py` 6/6，本地 QA 26/26 PASS（34.9 s）。
- 待收尾：最终 SDK 二次同步（kc-p4）、README/路线图口径更新与本地 git commit；
  artifacts 二进制不提交。R1c 1500 节点链单窗已于 22:36 执行（见 §49），结果否定
  IB 阈值假设并暴露 subgraph 早期错配，后续先离线查根因。

## 49. 2026-12-23 22:35:57–22:36:00 R1c 1500 节点链真机单窗——split=256 即错配（阈值假设未复现）

- 前置：修正 `artifacts/xmnpu/p3fusion/r1c_chain_isolation_device.py` 门禁健康检查的
  toybox flock 用法（`flock -n PATH true` 恒报参数错；改 `exec 0<LOCK; flock -n 0`）
  与 `preflight_issues` 取 `health` 字段的 bug；`--check` 18/18 PASS、preflight PASS。
- 真机窗口 evidence `artifacts/xmnpu/p3fusion/evidence/r1c_chain1500_20261223_223600/`：
  baseline R2（split 3000）1 段 exit 0、out_y 4096 B == expected（sha `d1c8a877…`）；
  R1c split=256（`--reuse-subgraph`）6 段全部 instantiate/launch rc=0、无崩溃/超时，
  但 out_y sha `3a621276…` 仅后 3584 B 匹配，**前 512 B 错配**。split=256 最大段 IB
  67,584 B < 114,688 B 阈值，故 IB-chain 假设未被复现（首错即停；512..3000 未跑）。
  boot_id `26dedf3e…` 未变、health/postcheck OK、无 runner 残留、run 目录清理、栈保留。
- 结论：R1c subgraph 复用路径在阈值以下已错误，根因转向段间状态/输出回写映射；
  R2/R2M 结论不变，查清前不再用 R1c 跑大段。详见 `notes/xmnpu-p3-runner-r1.md` §4.13。

## 50. 2026-12-23 23:03 R1c 1500 节点链 barrier 修复真机单窗 PASS（split 256..3000 全逐位一致）

- 离线根因（kc-model，§4.14）：R1c `create_reuse_subgraphs` 连续 `midaSubgraphAddKernelNode`
  后未追加 `midaSubgraphAddBarrierNode(mode=0)`，libxnumd subgraph 路径不自动推导
  kernel→kernel TMA store→load RAW 依赖；末节点读到 reset 前驱缓冲（0x5555+c=0x5556）。
  修复：`tools/npu/src/xmnpu_kgraph_run.cpp` dlsym `midaSubgraphAddBarrierNode`（缺符号
  `--reuse-subgraph` exit 2）、每 kernel 节点后追加 barrier（queue 同 `subGridId`，当前全 0；
  失败销毁并 exit 7）、`R1P ... barriers_added=K` 标记、诊断开关
  `--reuse-subgraph-no-barrier`（默认关闭，仅复现旧行为）。未改 guard/编译器/内核；
  R0/R1/R1b/R2/R2M 行为不变。
- 离线验证：`tools/test_xmnpu_kgraph_runner_cli.py` **19/19 PASS**；新增 test 19 mock
  4 节点/2 段/2 帧：barrier 路径输出==输入（s_barrier=4）、`--reuse-subgraph-no-barrier`
  输出==reset 零（s_barrier=0）、barrier 失败清理路径 exit7；独立 A/B 日志
  `/tmp/r1c_barrier_ab.log`（默认 `c5e97a2f…`==输入、无 barrier `374708ff…`）。
- 新二进制：`artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_barrier`（AArch64 PIE，
  245,848 B，sha256 `d8d6f1ed162dcf442640a4c48555f96a70b76d4a5cd3519ee42b76e2f1b2dbe7`），
  NDK r27c 交叉编译 RC=0，仅 4 个既有 unused-function warning；旧二进制均未覆盖。
  门禁副本 `artifacts/xmnpu/p3fusion/r1c_chain_isolation_barrier_device.py` 更新 runner pin；
  `--check` PASS（18/18 链单测、pins/plan 校验），`--preflight-only` PASS（boot_id
  `26dedf3e-…`、root、devlock、MemAvailable 9,072,460 kB、/data 183,118,908 kB）。
- 真机单窗 23:03:11–23:03:19（evidence
  `artifacts/xmnpu/p3fusion/evidence/r1c_chain1500_barrier_20261223_230311/`，remote 窗口
  `.../run_20261223_230312` 已清理、栈保留；attempts=1/retry=false）：
  - baseline R2 split=3000：exit 0、out_y 4096 B sha `d1c8a877a31d…` == expected，
    host_wall 0.835 s。
  - R1c 7 个 split（256/512/768/1024/1500/2048/3000）：全部 exit 0、instantiate/launch
    rc=0；out_y 4096 B 均 sha `d1c8a877a31d…` == expected（`mismatch_bytes=0`、
    `first_mismatch_offset=null`）；host_wall 0.335–0.372 s/split。run.log 与 markers.txt
    含 `barriers_added=节点数`（如 s256 各段 `nodes_added=256 barriers_added=256`）。
  - health before/after：boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、uid=0、
    devlock free、无残留 runner；postcheck OK、cleanup OK。gate 的
    `verdict=not_reproduced` 表示“IB 链阈值错配假说未复现”（全输出一致），非失败。
- 结论：R1c subgraph 1500 节点链 256..3000 全 split 逐字节 PASS，验证 barrier 修复；
  R1c 1080p 62 段全图正确性/性能与每节点 +8 B IB 的开销尚未真机复验，默认仍用 R2
  `--reuse-stream`；旧 r1c 二进制仍禁用。详见 `notes/xmnpu-p3-runner-r1.md` §4.15。

## 51. 2026-12-24 02:03 R1c cache flush 修复：1080p 全图 62 段 14/14 真机 PASS

- §50 的 barrier-only 二进制 `xmnpu_kgraph_run_r1c_barrier`（sha `d8d6f1ed…`）在完整 1080p
  62 段/185,541 节点上仍只有 13/14 输出正确（p0–p12 对，p13 错；split=3000 p13 got
  `8e0da519…` vs baseline `ebba8f15…`；split=2000 p13 got `de1ed670…`，1107/3240 tile 错、
  NaN 7,978、±Inf 286,744）。错误 tile 大量整块复制历史 baseline tile（0/190/523 等）或
  5×2-row band 拼接，非数值舍入。
- 离线定位：memplan 跨 tile 复用 p13 中间 exactconv 输出（n3/n11 offset 22519808 起
  842 tiles）等 buffer；12 节点 2-tile 最小计划（q/idx 非周期）显示仅共享 exactconv 输出
  的 `shareA` 让 t1 读到 t0 旧值（p13_n13/n16 = `ced18394…`/`7e79db96…`，期望
  `2bf2a332…`/`6642a980…`），`shareB`（仅共享 gatherFloat 输出）与 R2 graph 模式正确。
  barrier mode=0/1、重复 1/2 次均无效；每节点 barrier 后追加
  `midaSubgraphAddCacheFlushNode`（参数 `l1c_mode=4,l2c_mode=2,cache_type=20,va/len=0,
  l1b/l2b_invalid=0`，模板来自 xnnl/libxnumd）后修复。最小证据保留于
  `artifacts/xmnpu/p3fusion/r1c_flush_diag_20261224/`。诊断 runner 加 flush 后 1080p
  全图 01:57 PASS（evidence `.../evidence/r1c_flush_diag_full_20261224_0158/`）。
- 生产实现：`tools/npu/src/xmnpu_kgraph_run.cpp` 的 R1c `--reuse-subgraph` 默认每节点
  `sub_add → barrier(mode 0) → cache_flush`，新增 `--reuse-subgraph-no-cache-flush` 仅作
  ablation；缺 flush 符号时 fail-closed；`R1P` 增 `cache_flushes_added=N`。
  `tools/test_xmnpu_kgraph_runner_cli.py` 19/19 PASS（校验 12 字段参数、计数与失败清理）。
  新二进制 `artifacts/xmnpu/p3fusion/xmnpu_kgraph_run_r1c_flush`（246,888 B，sha256
  `e3fd69a295fd3315194f69e8f1bddc662297b0ce6265a2fedf0fdf21d904cefe`），旧二进制未覆盖。
- 真机生产单窗 02:03:10–02:04:09（evidence
  `artifacts/xmnpu/p3fusion/evidence/r1c_flush_1080p_20261224_020313/`，gate
  `artifacts/xmnpu/p3fusion/r1c_flush_1080p_device.py`）：smoke 64x40 19 节点/19 barrier/
  19 flush PASS（0.146 s）；全图 62 段 185,541 节点、r1p 393 条无错误，**14/14 输出 sha
  逐位等于 R0 baseline**（p13 33,181,696 B sha `ebba8f15…`、fnv64 `d9e5a5d1…`、tail zero）；
  frame total 43,763.128 ms、launch_sync 32,853.109 ms、setup 5,089.959 ms、host_wall
  44.425 s（barrier-only 失败窗 42.753 s，新增约 1.7 s 量级，单次测量）。health
  before/after boot `26dedf3e…` 未变、root/devlock OK、无残留 runner、cleanup OK。
- 结论：R1c 共享 alias stale TMA 需 barrier + cache flush，生产 runner 已通过 1080p 全图
  14/14 真机验证；R1c 仍为 `--reuse-subgraph` opt-in，常驻默认推荐仍为 R2
  `--reuse-stream`。旧无 barrier/仅 barrier 的 r1c 二进制勿用于共享 alias 全图。详见
  `notes/xmnpu-p3-runner-r1.md` §4.16。

## 52. 2026-12-24 02:45 P4 非 CNN 5 模型真机单窗 5/5 PASS（M1 f16 默认门控）

- 目标：补齐 2026-12-23 P4 非 CNN/异形状模型（`mlp_tabular`、`attn_pool`、
  `wide_deep_rec`、`seq_tagging_mlp`、`embedding_lookup`）的**真机**证据；此前仅主机
  compile+interpret 5/5（`tools/test_xmnpu_noncnn.py` 52/52）。
- 工具/门禁：新增 `tools/xmnpu_noncnn_device.py`（prepare/dry-run/run-device，需
  `--window-approved`，一次单模型）与 `tools/test_xmnpu_noncnn_device.py`（13/13 PASS，
  host mock）；kc-p4 完成脚本、5 模型 plan/ELF 清单、guard 审查与 artifacts
  （`artifacts/xmnpu/p4_noncnn/` 103 files/1.3 MB）；`--prepare` ready=5 blocked=0，
  `--dry-run` all_ready=true、adb_used=false。guard 正式（既有 ELF policy waiver）
  5/5 ok、errors=0、missing=0、warnings=0、`required_new_elf_pins=[]`；no-waiver 仅
  既有 ELF policy waiver 码，plan errors=0。lead 核对并接受 5 个新 plan sha（未改 pin 表）。
- 门禁安全：每模型运行前 guard recheck、plan/ELF/输入/golden 校验、设备健康探测
  （adb/root/boot_id/uptime/boot_completed/devlock/data 空间/runner sha），持
  `.devlock` 单次 `flock -x`+`timeout 60s`，运行后 health/cleanup；失败冻结、不重试。
  本地 runner `tools/npu/out/xmnpu_kgraph_run` sha256 `6cccfb7a…`。
  探测 bug：toybox `flock` 不支持旧语法，02:42:58/02:43:45 两次 health blocked
  （`ran=False`，未触 runner、无 FROZEN）；改为
  `su -c "{ flock -n 0; } 0< /data/local/tmp/fsr4_npu/.devlock && echo free || echo busy"`
  后测试 13/13、窗口正常。
- 真机结果（2026-12-24 02:44:48–02:45:53，逐模型单窗、无重试；15 次健康检查均 boot
  `26dedf3e…` 不变、uptime 递增、devlock free、data≈183 GB，cleanup 全 OK，无 FROZEN）：

| 模型 | plan sha256 | bytes/nodes/ELFs | 输出 (payloadB, sha256 前 16) | max_abs | max_ulp 诊断 | 门控 |
|---|---:|---:|---|---:|---:|---|
| `wide_deep_rec` | `18fd46ccb47243b1` | 3,941 / 5 / 3 | `logits` 32 B `b90ca5f7567d8701` | 7.4965e-04 | 119 | 16/16 PASS |
| `attn_pool` | `7424e04f839ee0fe` | 29,868 / 82 / 11 | `embedding` 32 B `3facaf1a99bd9d80` | 3.4100e-04 | 1 | 16/16 PASS |
| `mlp_tabular` | `635826fdb67b785f` | 31,315 / 84 / 12 | `probs` 20 B `b1b6b8d5415bd835` | 3.4802e-05 | 1 | 10/10 PASS |
| `seq_tagging_mlp` | `ac4a53669a56979e` | 3,183 / 5 / 3 | `logits` 64 B `b8f7983f015699c0` | 2.4940e-04 | 16 | 32/32 PASS |
| `embedding_lookup` | `3eb844ea77c3c45d` | 767 / 2 / 2 | `embeddings` 128 B `231f16cc8f2a4b6e` | 5.4389e-05 | 0 | 64/64 PASS |

  以上均 runner exit 0、`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`，launch 分别为
  1.012/2.500/2.136/1.305/1.063 ms，单次 run step 0.094–0.143 s。详细 JSON：
  `artifacts/xmnpu/p4_noncnn/<model>/device_result_20261223T1844xx.json`、`device/`、
  `evidence.json`；笔记 `notes/xmnpu-p4-noncnn.md` §11。
- 口径：通过条件是 M1 默认 f16 `atol=rtol=0.02` 对比 ORT golden（compare 的
  `dtype_ok=false` 仅表示 device f16 vs golden f32 的 schema 差异）；`wide_deep_rec`/
  `seq_tagging_mlp` 的 max_ulp 119/16 表明 **strict ≤2 ULP 未通过**（G4 未关闭）。
  5 模型均为仓库内合成模型、非公开基准；`xmnpu_e2e_model.py` 注册表当时仍 18（G5 未扩；
  已于 2026-12-24 修复，见 §53），
  P4 的其余真实模型/最终验收结论不变；本次未触 P1/P2/P3 内核、未新增 guard pin。

## 53. 2026-12-24 03:15 P4 23 模型 e2e 注册表统一（离线，无设备）

- 目标与改动：把 `models/models.json`（23 模型）与 `tools/xmnpu_e2e_model.py`
  registry 对齐：`ALL_MODELS`/`MODEL_SPECS` 18→23（manifest 顺序：原 18 +
  `mlp_tabular`/`attn_pool`/`wide_deep_rec`/`seq_tagging_mlp`/`embedding_lookup`），
  `EXTENDED_MODELS=18`，`TARGET_MODELS=5` 与默认 `--models` 仍为 M1 5 个。
  非 CNN 仅以 `suite=extended` 纳入 host compile/interpret/dry-run registry，**未并入**
  v1 的 15/18 device 验收矩阵（device 门禁仍独立为 `tools/xmnpu_noncnn_device.py`）。
- 实现：新增 5 个 `_MODEL_ROWS`（IO 名称/shape/dtype/layout 按真实 manifest 与 golden）；
  tolerance 声明为 f16 `atol=rtol=0.02`、`provisional=false`、`strict_ulp` 仅诊断
  （明确不声称 ≤2 ULP）；`embedding_lookup` 的 int64 输入规则写入元数据；更新 18
  硬编码、CLI help/提示和测试（27→29）。
- 验证（均离线、无 adb/设备）：`tools/test_xmnpu_e2e_model.py` **29/29**；
  `tools/test_xmnpu_noncnn.py` **52 passed / 0 failed**（5/5 compile+interpret）；
  `tools/test_xmnpu_noncnn_device.py` **13/13**；QA **26/26**；`--list-models`
  23 行（M1 5 / extended 18）；`--models all --dry-run --no-report` 产生 23 条报告
  （22 条 `dry_run=true`，`tinyyolov3` 既有 `E_COMPILE_ERROR`，属 v1 非目标）。
- 生成报告：重跑 noncnn 测试会更新 `models/reports/p4_noncnn_matrix.json` 中这 5 个
  模型的 tolerance 字段（`declared=false→true` 等 40 行，无其它变化），仅根仓库、
  不随 SDK 同步。`models/models.json` 顶层 `e2e_summary.model_count=18` 仍为历史快照
  （见 `notes/xmnpu-p4-noncnn.md` §10 item 10）。
- 文档/同步：`notes/xmnpu-p4-noncnn.md`（G5 标记已修复、§10.4、10 item10、§11 边界）、
  根 `README.md` 与 SDK `README.md`/`CHANGELOG.md` 已更新；离线同步记录见
  `notes/xmnpu-p4-sdk-sync-20261224-e2e23.md`。

## 54. 2026-12-24 P4 CI 注册表门禁与文档校准（离线，无设备）

- 新增自包含测试 `tools/test_xmnpu_e2e_registry.py`（无 prepared/ONNX/golden/artifacts
  资产依赖，无 adb）：校验 `models/models.json` 与 `tools/xmnpu_e2e_model.py` 的 23 模型
  ID/顺序/IO 契约、M1 5（`TARGET_MODELS`）与 extended 18（`EXTENDED_MODELS`）划分、
  P4 新增 5 个非 CNN 的 `suite=extended`/f16 atol=rtol=0.02/`strict_ulp_passed=false`/
  device 独立门禁声明，以及 `--list-models` 23 条离线 JSON。实测 **3/3 PASS**。
- CI `.github/workflows/xmnpu-local-ci.yml`：`host-local` 自包含回归新增该测试；另加
  “完整 e2e harness”条件步骤，仅在未入库基线模型资产存在时运行
  `tools/test_xmnpu_e2e_model.py`（干净 clone 为 `::notice` 跳过，注册表子集已覆盖）。
  已通过 PyYAML safe_load 与 shell `bash -n` 校验；未在 GitHub 远端触发。
- 文档校准：`models/README.md` §9 改为 2026-12-24 主机+真机 5/5 口径（补真机列、独立门禁、
  ULP 119/16 仅诊断、e2e 注册表已 23）；`notes/xmnpu-p4-noncnn.md` §8 更新三个自包含回归与
  条件步骤。已知限制不变：5 个非 CNN 未并入 15/18 device 矩阵；`models/models.json` 顶层
  `e2e_summary` 仍历史 18 快照；无设备操作。

## 55. 2026-12-24 03:38 tinyyolov3 控制流诊断修复（离线，无设备）

- 问题：`tinyyolov3` 的 `Loop` 带 `body`（GraphProto）属性；importer 旧顺序先解码属性，
  `_decode_attrs` 在 `AttributeProto.GRAPH` 抛 `E_ATTR_VALUE`，导致 v1 非目标控制流被报成
  “子图属性不支持”，且与无 body 的 `Loop/If/Scan` 已有 `E_UNSUPPORTED_OP` 诊断口径不一致。
- 修复：`tools/xmnpu_onnx_importer.py` 将不支持算子的 handler 检查前置于 `_decode_attrs`，
  支持算子仍走属性解码与既有 `E_ATTR_VALUE` 校验；`Loop` 现报
  `E_UNSUPPORTED_OP`（node/op 保留，hint 提示 control-flow ops (If/Loop/Scan) outside v1 scope；
  unroll the loop at export time）。`If`/`Scan` 的既有 hint 不变。
- 回归与验证：`tools/test_xmnpu_ir.py` 增加带 `body` GraphProto 的 `Loop` 用例，
  `test_real_models_prepared` 的 `tinyyolov3` 预期错误码 `E_ATTR_VALUE→E_UNSUPPORTED_OP`；
  `tools/test_xmnpu_ir.py` **34/34** 通过；`xmnpu_compile` 文本模式与 `--json` 对 tinyyolov3
  均输出上述 E_UNSUPPORTED_OP 诊断（无崩溃、无旧码）；`git diff --check` 通过；
  离线 QA 回归结果见同步记录。
- 边界：仅修正错误分类/诊断顺序；不实现控制流（`If/Loop/Scan` 仍 v1 非目标）；
  未改 runner/ELF/guard/模型/端侧设备，无新真机窗口。

## 56. 2026-12-24 03:47–03:52 v1.0 验收口径校准与 guard/preflight 夹具隔离（离线，无设备）

- 触发：P4 非 CNN 真机证据新增 `artifacts/xmnpu/p4_noncnn/<model>/elfs/convSplitHW.elf`
  副本后，根回归中两个夹具测试受全局 artifact 索引影响：
  `tools/test_xmnpu_guard.py::TestBaselinePlans::test_missing_elf_in_baseline_plan_is_waived`
  不再触发缺失引用的 waiver 分支；`tools/test_xmnpu_preflight.py::TestBaselineTargets::test_convSplitHW_alias_can_be_disabled`
  在禁用别名后仍由 artifact 副本解析到 `convSplitHW.elf`。
- 修复（仅测试夹具，不改 guard/preflight/门禁语义，不删除 P4 evidence）：guard 测试以
  `tempfile.mkdtemp` 空目录作 `elf_root`，用后清理；preflight 测试用 `self.tmp` 下空目录作
  `elf_root`，并确认 `convSplitHW.elf` 在 missing 列表（`any`，其余缺失由同一空根产生）。
- 回归（根仓库、离线）：`test_xmnpu_guard.py` **184/184**、`test_xmnpu_preflight.py` **65/65**、
  QA **26/26**（34.7s）、`test_xmnpu_e2e_model.py` **29/29**、
  `test_xmnpu_e2e_registry.py` **3/3**、`test_xmnpu_noncnn.py` **52/0**、
  `test_xmnpu_noncnn_device.py` **13/13** 通过；无 adb/设备操作。
- 文档校准：`notes/xmnpu-v1-acceptance.md` 更新头部时间/适用范围、当前更新注与 §0 一页结论
  （15/15 f16、int8 两整模型、P4 非 CNN 5/5 独立门禁、23 模型注册表/CI、R1c cache-flush 14/14、
  默认 memplan 4.11×、P2/诊断与 03:47 回归基线），并把 §1–§5 明确标为 2026-12-22 历史快照；
  未改 `models/models.json` 顶层 `e2e_summary` 的 18 历史快照。
- SDK：本轮 4 个改动文件（acceptance、toolchain-status、两个测试）及同步记录追加至
  `notes/xmnpu-sdk-sync-20261224-diag.md`（03:52 节），无新增文件；SDK 仍为
  **209 tools / 197 篇 notes（notes/ 200 文件）**、1,287 文件 / 294,399,553 B；
  artifacts/二进制不随 SDK 同步。

## 57. 2026-12-24 04:02–04:51 P2 GEMM S1i 8 行独立探针与 loop8 安全性分析

- **S1i（P2 静态 GEMM 探针）**：新 `artifacts/xmnpu/p2gemm_static/s1i/`（ELF
  `69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515` 3,264 B、
  plan `cba8309f90cedbe647b5c1f831f4830308d408f47851e30a9d92cd6e0e1b28aa` 500 B、input/expected
  16,384 B、全 8 行独立逐行 `x[r,i]*x[r,0]`）。注意：该探针是**逐行 elementwise 乘积**，
  不是 A·B 点积 GEMM。kc-guard3 独立复核并登记（新模板契约 `gemm_probe_static_s1i_f32` +
  负例测试，`notes/xmnpu-guard-review-gemm-s1i.md`、guard §9.61）；guard 188/188、
  gemm 1145/1145、device 74/74、preflight 65/65、registry 7/7；`--check --variant s1i`
  rc=0（strict PASS、waived=26；no-waiver 仍 FAIL 26，仅 device-only policy）。
  **真机单窗 PASS（2026-12-24 04:50:10，唯一窗口，无重试）**：`--run --confirm-window --variant s1i`；
  evidence `artifacts/xmnpu/p2gemm_static/evidence_s1i_20261224_045010/`；输出 16,384 B
  sha `ff0d658117e6f77e4377a37f4ebd8163ba0325e9ec0b80ae63c9711fc127fb0e` 与 expected
  逐字节一致；runner rc=0（LaunchGraphAsync/StreamSync/DeviceSync 均 0，1.064 ms）；
  health 前后 ok、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、清理 ok。
- **loop8/计数循环（纯离线分析）**：新增 `notes/xmnpu-p2-loop8-analysis.md`（215 行）。
  结论 `REJECT_DEVICE_COUNTED_LOOP`：loop8 不能被登记/执行；四个阻断项（word8 `d44` 被
  `d02/13` 替换破坏 A 通路、copyKernel/stock TMA 计数骨架无对齐样本、ELF 无 zero-trip/上界、
  逐轮 TMA/sync 组合未验证），且 `meta_loop8.json` guard_contract 与实际 d00 词存在矛盾。
  可行替代仅为无运行时循环的静态展开 N=1..8；未来有界计数循环须先补 d44/d4c/d02/d00 语义
  与 E0–E4 分窗实验。guard 维持 loop8 fail-closed（strict errors=13）；未触设备、未改
  guard/冻结件。
- **下一步设计**：`notes/xmnpu-p2-gemm-next.md`（360 行）明确真实 A·B 路线 AB0（M=3,K=2,N=512）
  →AB1a/AB1b；**AB0 离线候选由 kc-elem 用新文件隔离实现**（`xmnpu_p2_gemm_ab*`，
  不覆盖 S1i/S1d/S1h 冻结件，不触设备；随后登记、真机 PASS 与新增 runner 见 §58）。
- 证据：`artifacts/xmnpu/p2gemm_static/evidence_s1i_20261224_045010/`、
  `notes/xmnpu-p2-gemm-static.md` §18、`notes/xmnpu-guard-review-gemm-s1i.md`、
  `notes/xmnpu-p2-loop8-analysis.md`、`notes/xmnpu-p2-gemm-next.md`。

## 58. 2026-12-24 05:06–05:23 AB0 真实 A·B 探针 guard 登记与真机单窗 PASS

- **候选**（kc-elem，离线）：`notes/xmnpu-p2-gemm-ab.md`（初始 381 行），新隔离文件
  `tools/xmnpu_p2_gemm_ab.py`（927 行）、`tools/test_xmnpu_p2_gemm_ab.py`（583 行）、
  `tools/xmnpu_p2_gemm_ab_device.py`（335 行，check-only 无 adb）、
  `tools/test_xmnpu_p2_gemm_ab_device.py`（245 行）及 `artifacts/xmnpu/p2gemm_static/ab0/`
  6 文件。144 词 M=3,K=2,N=512 f32 真实 A·B：预打包 A 窗口 8 行（2 行 B + 6 个 A 标量），
  每行 `2×a00 T=4/T=5 + sync4 low=0 + MUL/ADD`（同一 v1 累加）→ `a20 T=8`，无 count read/
  回边/B descriptor；**仅计算并比较 out[0:6144]（rows0..2）**，rows3..7 未定义不比较。
  ELF `probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf` sha `30b9ed37…`（2664 B/144 词），
  plan `gemm_ab0_m3k2n512.xkg` sha `07001206…`（466 B），input `d9a8b8d8…`（16384 B），
  expected `c49be999…`（6144 B），meta `3ad4c29f…`，SHA256SUMS `4ba7aa87…`；`--emit`
  重放 6/6 byte-identical；AB0 250/250、AB0 device 66/66、`--check --skip-guard` PASS。
- **guard 独立复核与登记**（kc-guard3）：`notes/xmnpu-guard-review-gemm-ab0.md`（sha
  `a3212998…`，211 行）；guard §9.62；`tools/xmnpu_guard.py` 新增 AB0 精确 ELF/plan SHA、
  `gemm_probe_ab0_f32` 模板契约（144 词/6144 B 比较范围）、`_tp_check_gemm_ab0`、
  `_ab0_plan_node_check`、`PLAN_GEMM_AB0_*` nonwaivable 与负例测试。19 个 strict error 为
  `2×d4c/06 + 17×d60`（均 S1i 24 变体子集，无新形式，未改 `VERIFIED_SYNC`、未加 waiver）；
  登记后 strict PASS（waived=19；no-waiver 仍 19 policy-only）。回归：guard 192/192、preflight
  65/65、AB0 250/250、AB0 device 66/66、gemm static 1145/1145、gemm static device 74/74、
  registry 7/7；`xmnpu_p2_gemm_ab_device.py --check`（不 skip guard）PASS。
- **真机单窗 prep 工具**：新增 `tools/xmnpu_p2_gemm_ab_run.py`
  （host `--check` / `--run --confirm-window`；`.devlock` flock、timeout 30、health 前后、
  boot_id `26dedf3e-…`、单 attempt/无 retry、只比前 6144 B、cleanup）与
  `tools/test_xmnpu_p2_gemm_ab_run.py`（6/6 PASS）；`xmnpu_p2_gemm_ab_run.py --check` →
  `AB0 RUN PRECHECK: PASS`。该 runner 不修改 guard、冻结表或 AB0 产物。
- **唯一真机窗口 PASS（2026-12-24 05:23:43，lead 执行）**：
  `tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_run.py --run --confirm-window`；
  evidence `artifacts/xmnpu/p2gemm_static/evidence_ab0_20261224_052343/`（result.json、
  runner.txt、health_before/after.json、out.bin、run_ab0.sh、guard_summary.txt、sha256sums.txt）。
  attempts=1、retry=false、runner adb_rc=0/rc=0、elapsed 0.108 s；instantiate 0.347 ms，
  LaunchGraphAsync/StreamSync/DeviceSync 全 0（1.109 ms，1 iter）；out_bytes=16384
  （output_size_ok=true），`out[0:6144]` sha `c49be999…` == expected；full out sha
  `fae179aa…`；health 前后 ok、boot_id 未变、uid=0、remote cleanup ok。窗口后
  `meta.device_verified=false` 保留（冻结产物 SHA 不改；结果记录于 evidence 与 notes §10）。
  结论：K=2 同一 v1 两对 A·B 乘加+T=4/5 偏移+stock 同步/ABI/仅 3 行写回真机成立；
  rows3..7 未定义且未比较；Gate M2 仍未达（静态度量最小探针；AB1a/AB1b、更大 M/K、动态
  gather、f16/int8、性能矩阵未做）。
- 证据：`notes/xmnpu-p2-gemm-ab.md` §10、`notes/xmnpu-guard-review-gemm-ab0.md` §9、
  `notes/xmnpu-p2-gemm-next.md`、`artifacts/xmnpu/p2gemm_static/ab0/`。

## 59. 2026-12-24 06:11–06:30 P2 AB1a 注册与真机单窗 PASS

- **候选**：AB1a（M=8,K=1,N=512 f32）A 窗口 4B uniform 广播探针，验证
  `a00 T=9` 的 `0x800+4m` 偏移在 A 窗口/2 描述符/4 参数 ABI 下工作，8 行 C 全部有效
  （16384 B）。kc-elem 交付新隔离文件 `tools/xmnpu_p2_gemm_ab1.py`（1,081 行）、
  `tools/test_xmnpu_p2_gemm_ab1.py`（840 行）、`notes/xmnpu-p2-gemm-ab1.md`，
  产物 `artifacts/xmnpu/p2gemm_static/ab1/` 6 文件（192 词 ELF 3,184 B，sha
  `85a8761e…`；plan 511 B sha `af07251a…`；input sha `be6462bb…`；expected sha
  `086e8886…`；meta `f5161976…`；SHA256SUMS `2b9b8978…`）。测试 454/454；无设备。
- **guard 独立复核与登记**（kc-guard3）：`notes/xmnpu-guard-review-gemm-ab1a.md`、
  guard §9.63；新增 `gemm_probe_ab1a_f32` 模板契约/精确 SHA 映射/`_ab1a_plan_node_check`/
  `PLAN_GEMM_AB1A_*` nonwaivable；登记前 26 条 policy-only strict error（2×d4c/06 +
  24×d60，无新形式、未加自动 waiver）。登记后 strict `PASS (errors=0 waived=26)`；
  `--no-waiver` 仍 FAIL 26。回归 guard 196/196、preflight 65/65、AB1a 454/454、
  AB0 250/250、AB0 device 66/66、S1i static 1145/1145、S1i device 74/74、registry 7/7。
- **专用单窗 runner**（lead）：新增 `tools/xmnpu_p2_gemm_ab1_run.py`（host `--check` /
  `--run --confirm-window`；设备 `.devlock` flock、timeout 30、health 前后、boot_id
  `26dedf3e…` 不变、push/pull、全 8 行 16384 B 比较、拒绝重试/变体切换、失败写 FROZEN）
  与 `tools/test_xmnpu_p2_gemm_ab1_run.py`（8/8）；`--check` 为
  `AB1a RUN PRECHECK: PASS`。
- **唯一真机窗口 PASS（2026-12-24 06:29:10，lead 执行）**：
  evidence `artifacts/xmnpu/p2gemm_static/evidence_ab1a_20261224_062910/`；attempts=1、
  retry=false、runner adb_rc=0/rc=0（0.104 s）；out 16384 B、output_size_ok=true、
  `out[0:16384]` sha `086e8886…` == expected、8 行全部逐字节相等（undefined_rows=[]）；
  health 前后 ok、boot_id 未变、uid=0、remote cleanup rc=0；无 FROZEN。
- **结论**：AB1a 新组合真机成立；AB1b（M=8,K=7 累加）与 AB2（3 描述符/更大 K）
  仍未实现/未验证；Gate M2 仍未达。证据：`notes/xmnpu-p2-gemm-ab1.md` §10、
  `notes/xmnpu-guard-review-gemm-ab1a.md` §9、`notes/xmnpu-guard.md` §9.63、
  `artifacts/xmnpu/p2gemm_static/ab1/`；设备未重启。

## 60. 2026-12-24 07:13 P2 AB1b 注册与真机单窗 PASS

- **候选**：AB1b（M=8,K=7,N=512 f32 静态顺序累加探针），576 词 ELF；A 窗口
  rows0..6 为 B[k,:]，row7 为 k-major A 标量（`0x3800+4*(8k+m)`）；每行
  7×(`a00 T=4` B + `a00 T=9` A + `sync4 low=0` + MUL + ADD)，末尾
  `a20 T=8` + `sync4 low=0x7000`，8 行 C 全写；无 FMA，两次 f32 舍入。
  kc-elem 交付 `tools/xmnpu_p2_gemm_ab1b.py`、`tools/test_xmnpu_p2_gemm_ab1b.py`、
  `notes/xmnpu-p2-gemm-ab1b.md` 与产物 `artifacts/xmnpu/p2gemm_static/ab1b/` 6 文件
  （ELF 6,256 B sha `6ee0522e…`；plan 520 B `32f90eb3…`；input `3a373d15…`；
  expected `2d33285c…`；meta `7cfb50f1…`；SHA256SUMS `042d7618…`）；测试 342/342。
- **guard 独立复核与登记**（kc-guard3）：`notes/xmnpu-guard-review-gemm-ab1b.md`、
  guard §9.64；新增 `gemm_probe_ab1b_f32` 模板/词表/精确 SHA/plan 硬门与
  nonwaivable codes；登记前 74 errors（2×`d4c/06` + 72×既有 `d60` 形式）均为
  policy-only，无新形式/无新 waiver；登记后 strict `PASS (waived=74)`，
  `--no-waiver` 仍 FAIL 74；guard 200/200、preflight 65/65。
- **专用 runner**（lead）：`tools/xmnpu_p2_gemm_ab1b_run.py` 与
  `tools/test_xmnpu_p2_gemm_ab1b_run.py`（9/9）；pin 六文件、`--check` 需
  guard strict PASS（无 skip-guard）、`.devlock`、timeout 30、health/boot_id、
  全 16384 B 比较、失败冻结且不重试/不切换；`--check` 为
  `AB1b RUN PRECHECK: PASS`。
- **唯一真机窗口 PASS（2026-12-24 07:13:24，lead）**：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_ab1b_20261224_071324/`；attempts=1、
  retry=false、variant_switch=false；runner adb_rc=0/rc=0（0.118 s）；out 16,384 B、
  `out[0:16384]` sha `2d33285c…` == expected，全 8 行逐字节相等
  （undefined_rows=[]）；health 前后 ok、boot_id `26dedf3e…` 未变、uid=0、
  remote cleanup rc=0；无 FROZEN。
- **回归（2026-12-24 07:13–07:17 复跑）**：QA 26/26（34.6 s）、guard 200/200、
  preflight 65/65、registry 7/7、AB1b 342/342、AB1b runner 9/9、AB1a 454/454、
  AB1a runner 8/8、AB0 250/250、AB0 device 66/66、gemm static 1145/1145、
  gemm static device 74/74。
- **结论/边界**：AB1b 证明单 A 窗口下 K=7 静态顺序累加、row7 标量打包与
  T=9/sync/store wait 组合成立；仍是预打包静态探针，K>7、AB2（3 描述符）、
  动态 A gather、f16/int8、通用 GEMM/性能与 Gate M2 均未达。S1f 等冻结表、
  loop8 fail-closed、S1e/S1g device NOT RUN 不变；设备未重启。
- **文档/SDK**：回填 AB1b/guard/review 笔记、本文件、acceptance 与 README；
  SDK 补同步记录 `notes/xmnpu-p2-sdk-sync-20261224-ab1b.md`。

## 61. 2026-12-24 08:27 P2 AB2a 注册与真机单窗 PASS

- **候选**：AB2a（3 描述符 DemoAdd ABI，M=8,K=1,N=512 f32），128 词 ELF 2,672 B
  sha `7cca64e1…`；plan 757 B sha `ac50c5c5…`；input 32,768 B sha `3efc6fd9…`；
  expected 16,384 B sha `e751b161…`；meta `ca6769d2…`；SHA256SUMS
  `a91c8cf1…`。product `artifacts/xmnpu/p2gemm_static/ab2/`。语义：
  3 描述符 slots 0/2/4 + u32 6/7/8、3 TMA + 3 u32、box 512×1 + dispatch=8；
  A tensor 8 行每行 lane0=A[m,0]（T=9 4B uniform）；B tensor 8 行均复制
  B[0,:]；C 8 行全写；expected 全 16,384 B 比较，无 FMA。
- **lead 决策**：保留已验证的 DemoAdd 三描述符前缀（word8 为 load-config，
  d44 在 12/75）；不以“字面 word8 d44”为门，但 guard 锁 d44@12/75、前缀/后缀
  切片、3 描述符 ABI/slots、body 55..70，禁 d02/13、d4c/02、回边/计数循环。
- **guard 独立复核与登记**（kc-guard3）：`notes/xmnpu-guard-review-gemm-ab2.md`、
  guard §9.65；新增 `gemm_probe_ab2a_3desc_f32`、精确 ELF/plan pin 与 plan 硬门；
  11 errors 全为既有 policy-only（2×d4c/06 + 9×d60 既有 variant），无新形式；
  登记后 strict `PASS (waived=11)`，`--no-waiver` 仍 FAIL 11；guard 204/204。
- **专用 runner**（lead）：`tools/xmnpu_p2_gemm_ab2_run.py` 与
  `tools/test_xmnpu_p2_gemm_ab2_run.py`（9/9）；pin 六文件、`--check` 为
  `PASS (waived=11)` / `AB2a RUN PRECHECK: PASS`；单窗持锁、timeout 30、
  health/boot、全 16,384 B 比较、失败冻结不重试/不切变体。
- **唯一真机窗口 PASS（2026-12-24 08:27:28，lead）**：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_ab2a_20261224_082728/`；attempts=1、
  retry=false、variant_switch=false；runner adb_rc=0/rc=0（0.125 s）；plan
  nodes=1 edges=0 args=6 dispatch=8；out 16,384 B、`out[0:16384]` sha
  `e751b161…` == expected（8 行逐字节）；health 前后 ok、boot_id `26dedf3e…`
  未变、uid=0、cleanup rc=0；无 FROZEN。
- **回归（2026-12-24 08:28–08:29 复跑）**：QA 26/26（34.7 s）、guard 204/204、
  preflight 65/65、registry 3/3、AB2a 269/269、AB2 runner 9/9、AB0 250/250、
  AB0 device 66/66、AB1a 454/454、AB1b 342/342、gemm static 1145/1145、
  gemm static device 74/74、AB1 run 8/8、AB1b run 9/9。
- **结论/边界**：AB2a 真机证明 3 描述符 ABI/slots、3 TMA + 3 u32、box 512×1 +
  dispatch=8 行选择、A 窗口 T=9 4B 标量读取、A/B 共享 32,768 B 父 buffer 的
  subbuf 绑定与 8 行 C 全写/全比较。AB2a 不是 full AB2：B 8 行是复制（掩盖 B
  行映射错误）、A rows2/3 ±0 输出均 +0，未验证 B box8、3 描述符 8 行 C_SETUP、
  K=8 累加；AB1b 仍为已知最大 K=7 静态累加；Gate M2 未达。S1f 旧冻结表、
  loop8 fail-closed、S1e/S1g device NOT RUN 不变；设备未重启。
- **文档/SDK**：回填 AB2a/guard/review 笔记、`notes/xmnpu-p2-gemm-next.md`、
  本文件、acceptance 与 README；SDK 同步记录见
  `notes/xmnpu-p2-sdk-sync-20261224-ab2a.md`。

## 62. 2026-12-24 08:49 P2 S1g 计数读隔离真机单窗 PASS

- **候选/前置**：S1g（`gemm_probe_static_s1g_f32`，static8 保留 word8 d44，
  word35 插入 `d02/13 0x6004` count read；160 词，4 参数 box 512×8）；
  ELF 3,264 B sha `517223ed…`；plan sha `17513d04…`；guard §9.56 已登记，
  `--check --variant s1g` strict PASS waived=18。S1f 旧冻结表不变，
  S1e 保持 device NOT RUN。
- **唯一真机单窗（2026-12-24 08:49:03–08:49:04，lead）**：evidence
  `artifacts/xmnpu/p2gemm_static/evidence_s1g_20261224_084903/`；attempts=1、
  retry=false、variant_switch=false；runner adb_rc=0/rc=0；plan nodes=1
  args=4 dispatch=1 block=512 shared=0x20000；instantiate 0.260 ms、
  launch/sync 1.462 ms；out 16,384 B 全 8 行逐字节等于 expected，out sha
  `06d97fbc…`；health 前后 ok、boot_id `26dedf3e…` 未变、uid=0、
  cleanup rc=0；无 FROZEN。
- **结论**：保留 word8 d44 时，A_SETUP 后插 count read 不破坏 A/C 静态
  8 行通路；结合 S1f（仅 d44→NOP FAIL）与 S1c_b（word8 被 count read
  替换 FAIL），S1c_b 失败可归因于 word8 d44 缺失/替换，而非 count-read
  本身。未证明 A_SETUP 前 count read、非零 count、分支/回边、zero-trip
  或 loop/TMA 循环体；loop8 仍 fail-closed。
- **回归（2026-12-24 08:50–08:55 复跑）**：QA 26/26（36.9 s）、guard 204/204、
  preflight 65/65、gemm static 1145/1145、gemm static device 74/74、
  AB2a 269/269、S1g `--check` strict PASS waived=18。
- **文档/SDK**：回填 `notes/xmnpu-p2-gemm-static.md`、guard §9.56 补记、
  `notes/xmnpu-p2-loop8-analysis.md`（E2 完成）、本文件、acceptance 与
  README；SDK 增量同步记录见 `notes/xmnpu-p2-sdk-sync-20261224-s1g.md`。

## 63. 2026-12-24 09:06 P2 AB2b B box8 探针离线 blocker（未生成候选/未登记/未上机）

- **任务**：`tree-c43a0226bbe946e6` / `ab2b-offline`（Team task-10，kc-elem）：
  M=1,K=8,N=512 f32 三描述符探针，验证 B 的 8 行 TMA box（16 KiB 窗口）并
  保留 AB2a 已验证的 A/C box1 几何与 DemoAdd ABI。
- **结论**：**BLOCKED（缺少可审计推导，按 fail-closed 停止，不猜 TMA）**。
  只读扫描 `artifacts/**/*.xkg|*.plan` 195 个文件（167 个含 TMA 参数）：
  **1,900,273 个 3-TMA node / 5,700,819 个 TMA 参数项，所有 3-TMA node 的
  P3[1] box 行数均为 1**；带 `tma:b` 的 3-TMA node 只有 3 个
  （`artifacts/xmnpu/onnx_demo/demo.plan:16,17`、AB2a `gemm_ab2a_m8k1n512.xkg:9`），
  全部 box1。无任何 3 描述符 B box8 的 plan/ELF 实例。
- **字段证据**：f00/f10 是未完整解码的 17–18 bit CFG；2 描述符 A/C 8 行
  `f00/f10=0x1700c/0x100c`，3 描述符 box1 为 A `0x1b010`、B `0x10`、
  C `f10=0x1006`（rowparam、DemoAdd、AB2a 一致）。A/B 同 box1 已不同，
  A/C 随行数 1→8 改变，setup 块亦不对称（DemoAdd A 22 词、B 15 词），
  无法从 stock A/C 8 行或 AB2a 推出 B box8 的 f00/cfg/窗口。
- **未做的探针**：AB2b 候选 ELF/plan/input/expected/meta/SHA256SUMS 一律未生成；
  `tools/xmnpu_p2_gemm_ab2b.py`、`tools/test_xmnpu_p2_gemm_ab2b.py` 未创建；
  未登记 guard、未加 waiver、未开真机窗口、未重试任何失败探针。
  **无 AB2b SHA/guard 预检结果**（不适用）。
- **证据文件**：新增 `notes/xmnpu-p2-gemm-ab2b.md`（163 行，sha256
  `ebf0bcf030ef8cbb47314d0d38eef053fb85c22e9347f06093ea13f4bb40678d`）；
  该笔记列明 6 个冻结证据文件 SHA、扫描复现脚本与已排除捷径。
- **解除条件**：解码 f00/f10/3 描述符 B setup CFG，或取得权威可审计的
  3 描述符 B box8 参考 ELF/plan 及 16 KiB 目标窗口证据；之后另立任务并
  按“先无 ALU 搬运控制、再 M=1,K=8 顺序累加、C_SETUP 8 行/M=8 独立”
  顺序验证。静态探针/Gate M2 仍未达成；AB1b/AB2a 基线不变。

## 64. 2026-12-24 09:42 P2 loop8 E0 语义补齐（纯离线；loop8 仍冻结）

- **任务**：`tree-68568ca40b3dca2a` / `e0-decode`（kc-asm）交付
  `notes/xmnpu-p2-loop8-e0.md`（227 行，sha256
  `d91a034d602318b8005b433378c8270215c3360ba9fc987f49e987f9fa588627`）；仅新增该笔记，
  未生成 ELF/plan、未改 guard/tools/既有 notes、未触设备、未 commit。lead 复核了
  SHA/行数/引用与文件范围，结论为 **E0 证据成立、E1 建议可执行**，但 loop8 原 ELF 与
  任何 TMA 运行时计数循环继续冻结；e0-review done，后续 E1 另开
  `tree-e567ae9465fb4ded`（纯 VMEM）。
- **语义结论**（均有笔记中的逐词/行号证据）：
  - `d44/02`：TMA A 通路必需；S1f 与 static8 仅 word8 `d44→NOP` 单变量差异即导致
    全 1.0/37.868 ms FAIL；保留 d44 的 static8/S1g/AB1a/AB1b/AB2a 均 PASS。**精确条件
    与“必需副作用”仍未解**；AB2a 的 DemoAdd 3 描述符前缀 word8 为 load-config，
    d44 位于 word12/75，属不同模板位置。
  - `d4c/02`：回边；全语料 14,050 条、targets_oob=0，reg=fa，谓词仅推断为
    `s250!=0`，无 delay slot 证据，零/负/异常行为未证。`d4c/06` 是精确 marker
    （`d4c00f0600000000`，G-03 按 fallthrough），不是条件分支、不可替代 d44。
  - `d02/13`：count 初读 `0x6004`/尾更新 `0xc004`；count 必须 u64@slot4 且 word5=0
    （u32+dummy 或 slot8 已有 `StreamSync=14` 反例）；非零/0/上界/异常与扣减语义未证。
    `loop8` 入口无 zero-trip、无上界（v4/v5 每轮 +0x800，9 次超 8 行窗口），guard
    strict 仍 13 errors、未登记，禁止真机。
  - **copyKernel 先例**：`artifacts/mac-analysis/kernels/elf07_copyKernel.elf`
    kernels[8] 是 32 词 VMEM copy；len=0 输出保持 0x55、len=1/8 正常（stock 证据），
    是 VMEM 计数/早退先例，**不能外推 TMA**（686 stock 中 TMA 与 d02/13 交集为 0）。
- **S1g 边界**：保留 word8 d44 并在 A_SETUP 后插 `d02/13 0x6004` 的静态 8 行 TMA
  通路 PASS，只证明 count-read 隔离/归因，不证明非零 count、zero-trip、回边或循环体；
  S1g 的 PASS 不改变 loop8 冻结结论。
- **E1 最小后续**（另行执行，不触设备）：纯 VMEM 计数循环/零迭代早退探针，复用 stock
  copyKernel 早退链，不引入 TMA/f00/f10/a00/a20/C_SETUP/8 行 box；count 限制
  `{0,1,2}`、必须 u64@slot4+word5=0；完整 canary 输出、逐档 SHA pin、严格 guard
  登记与 lead 单窗。E1 通过前不得构造 TMA 计数循环。
- **回归/文档**：本任务无代码/设备改动；文档补记本 §64、acceptance/loop8 分析链接与
  README（SDK 同步随收尾记录）。

## 65. 2026-12-24 10:15 P2 TMA f00/f10 字段解码（纯离线；AB2b blocker 维持）

- **任务/交付**：`tree-d4fae5e896a78092`（Team task-12，kc-elem）→ 仅新增
  `notes/xmnpu-p2-tma-cfg-decode.md`（440 行 / 29,130 B，sha256
  `9aeead840b9ad440ccb9e879ac86edd90292ed9bb3b3f89df15258ccfb1d35d0`）；
  未生成 ELF/plan/工具/测试/artifact、未改 guard/旧 notes、未触设备、未 commit。
  lead 复核 sha、22 行 SHA 表 22/22、关键代码行并接受结论。
- **证据**：对 3 描述符 plan 引用的 (ELF,kernel) 去重 996 个、992 个可定位；
  这 992 个核 `f00/f10` 恒为 A `0x1b010`、B `0x10`、C `0x1006`，A/B/C setup
  与 DemoAdd 一致，所有 3 描述符节点 `P3[1]=1`；无 B box8/box>1 样本；
  缺 2 个 ELF：`elem_4054c048.elf`、`elem_6f13dfe9.elf`（4 对未核对）。
  `f00/f10` 低字段语义仍未解码；3 描述符 B 窗口基址推断 0x2000、C 0x4000
  （B box8 16 KiB 约 0x2000..0x5fff，会进 C 窗口，窗口/字段语义未解）。
- **反例与修正**：1 描述符 gather store 的 box 行 1→128 时 `f10` 恒
  `0x1a00e`，且 K=63/64 真机 PASS（K>64 失败是 kernel Y≤64 上限，不是几何）；
  旧“f00/f10 与 box 行数强相关”降级为未证实经验相关。另更正：stock unary
  144 词 `f10` 在词 127（`0x100c`）；`f10@561` 是 576 词 AB1b 的索引。
  旧 `notes/xmnpu-p2-gemm-static.md` §12.2、`notes/xmnpu-p2-gemm-ab2b.md`、
  `notes/xmnpu-p2-gemm-next.md` 已由 lead 加 2026-12-24 校准/复核注。
- **结论**：**维持 AB2b blocker**（3 描述符 B box8 setup 不可由现有证据推导）。
  `tools/xmnpu_guard.py:9312-9319` 不检查 P3[1]；`tools/xmnpu_kernels_tile.py:245-246`
  DemoAdd helper 拒绝 box_rows!=1。最小后续建议（未另立/未生成/未执行）：
  M=1,K=8,N=512 f32 独立 3 描述符探针，A/C box1、B box8、dispatch=1，保留
  DemoAdd 3 描述符 ABI/已知 f00/f10，显式几何，先 guard/lead 审查再唯一单窗；
  若 PASS 才重评 blocker。

## 66. 2026-12-24 10:31–10:32 P2 E1 纯 VMEM count∈{0,1,2} 三档真机单窗 PASS

- **任务/产物**：`tree-e567ae9465fb4ded`（e1-probe）；E1 生成器
  `tools/xmnpu_p2_e1_vmem_loop.py`（sha `2847fbb3…`）与产物
  `artifacts/xmnpu/p2e1/`：ELF 1560 B sha `4d94ea9a…`（32 词 stock copyKernel
  text sha `902a0ee8…` 逐词相同，仅 61 B 等长改名）、3 个 plan
  （`43c4f2c7…`/`d2fd47cb…`/`062df55f…`）、8B input/expected；runner
  `tools/xmnpu_p2_e1_vmem_loop_run.py` sha `697d0fc0…`。
- **guard 登记**：kc-guard3 Team task-14（审查笔记
  `notes/xmnpu-guard-review-e1-vmem-loop.md` 登记时 sha `ca36d3e0…`；
  回填终版 `e8a89a59…`，见 §68）：
  exact ELF SHA → `counted_loop_v1`；3 个精确 plan SHA + ELF 绑定硬门；
  `PLAN_E1_VMEM_SHA`/`PLAN_E1_VMEM_ELF_SHA` 加入 `NONWAIVABLE_CODES`；
  guard sha `e6b83cc4…`、guard 测试 sha `a9f88f81…`。负例全拒
  （count9、cap4、截断、arg 错序、TMA 注入、u32×2、注释删除、同 basename
  换 ELF）；strict/no-waiver errors=0（ELF warnings=0 infos=1）。回归：
  guard **209/209**、preflight **65/65**、E1 静态 **271/271**、E1 runner
  **17/17**；lead 复核 3 档 `--check` 全 PASS。
- **真机**：lead 按 count0→1→2 三个**独立**单窗执行（每次持锁、timeout 30、
  一次执行、完整 8B `out[0:8]` 比较、失败即冻结不重试）：count0
  `artifacts/xmnpu/p2e1_device/evidence_e1_count0_20261224_103138/`，out sha
  `e0b5711a…` = `5555555555555555`；count1 `.../evidence_e1_count1_20261224_103157/`，
  out sha `f47c4f46…` = `0155555555555555`；count2 `.../evidence_e1_count2_20261224_103206/`，
  out sha `b0630829…` = `0123555555555555`；三档 attempts=1、retry=false、
  adb_rc/rc=0/0、runner 0.103/0.119/0.106 s、health before/after ok、boot_id
  `26dedf3e…` 未变、cleanup rc=0、无 FROZEN。
- **边界**：仅证明 pinned ELF（stock copyKernel 改名）纯 VMEM count 0/1/2
  的安全早退/0x55 canary/完整 8B 输出；不证明 count>2、TMA/f00/f10/setup、
  loop8 或任何 TMA 计数循环、通用 M/K GEMM/Gate M2。S1g 边界、E0 loop8 冻结与
  AB2b blocker 均不变。

## 67. 2026-12-24 11:00 P4 ORT CPU 性能基线（23 模型，主机离线；非设备运行）

- **任务/交付**：`tree-559028cc97834dc4`（Team task-15，kc-p4，rev3 完成）新增
  `tools/xmnpu_ort_baseline.py`（1286 行，sha256 `02a48aa1…`）、
  `tools/test_xmnpu_ort_baseline.py`（601 行，sha256 `87c68ebd…`）、
  `notes/xmnpu-ort-baseline.md`（178 行，sha256 `958a6d20…`）、
  `models/reports/ort_cpu_baseline.json`（7922 行 / 213,212 B，sha256 `6b21ade4…`，
  `generated_at=2026-12-24T02:59:49Z`）。未改既有工具/notes/models、未触设备、未 commit；
  lead 独立复核并完成文档/SDK 同步。
- **复核**：lead 独立扫描工具无设备/网络调用（`socket` 仅取 hostname、`subprocess` 仅在测试
  中拉起本工具），复跑 unittest **26/26**（10.488 s）、`--models all --check` 23/23 ready
  （不推理）、独立全量重跑到 `/tmp/ort_cpu_baseline_lead.json` 23/23 ok；
  报告 SHA 与产物一致；`git status` 仅 4 个新文件，无既有文件改动。
- **配置/结果**：主机 Linux x86_64 / i5-10400F 12 vCPU / Python 3.11.2；ONNX Runtime
  1.32.0（CPUExecutionProvider）、`ORT_ENABLE_ALL`、intra=inter=1 线程、warmup=2、
  iterations=5；固定 golden 输入（`in::` 前缀映射，校验 shape/dtype/模型 SHA），无随机输入。
  23/23 `status=ok`、`failure_classes={}`；计时仅含 `InferenceSession` 构造与
  `session.run`（不含磁盘读/输入构造/SHA 校验）。golden 诊断 `match=21`、
  `reference_golden_diff=2`（`mobilenetv2_int8` max_abs 2.242024…、
  `shufflenetv2_int8` max_abs 1.206800…，golden 为 ReferenceEvaluator int32，不记失败）；
  `tinyyolov3` 在 ORT CPU 实际运行且 `match`（注意：xmnpu importer 仍拒其 Loop，
  不能据此改变 xmnpu 控制流边界）。单位毫秒取 `median`（示例）：mnist 0.0419、
  mobilenetv2 7.4057、super_resolution 54.1850、densenet121 63.0862、tinyyolov3 51.5853、
  embedding_lookup 0.0092；完整 23 行与统计见报告/笔记。
- **口径/限制**：这是**主机 CPU f32 参考基线**，与设备 `models/reports/p4_bench.json`
  的 f16 NPU 计时精度路径/执行单元/搬运/测量边界不同，**禁止直接相除宣称加速比**；
  仍无 ORT GPU/xnnl/手写或同精度设备 A/B、无逐算子/内存剖析、单线程单会话；
  小模型 ms 以下受调度/计时噪声影响；报告 SHA 绑定本次 `generated_at`（重跑会变）。
  `acceptance §0/§3` 已据此更新，但验收 3 仍 PARTIAL、Gate M2/M3 未达结论不变。
- **证据/文档**：`notes/xmnpu-ort-baseline.md`（说明/复现/限制）、
  `notes/xmnpu-p4-bench.md` 顶部交叉指针、`notes/xmnpu-v1-acceptance.md`、
  `README.md` 与 SDK 快照同步记录
  `notes/xmnpu-p4-sdk-sync-20261224-ort.md`；`models/reports/` 报告不随 SDK 快照同步。

## 68. 2026-12-24 11:20 验收口径复核（reduce_anyd 已真机；E1 审查笔记哈希时间注）

- **reduce_anyd 状态校准（无代码改动、无新增设备窗口）**：`notes/xmnpu-v1-acceptance.md`
  顶部当前口径与 P2 行 4 / §2 验收 Reduce 行 / §3.2 / §5 此前仍写 `reduce_anyd` 为
  “本地 360/360、8 ELF 待 guard 入册/窗口、任意轴 Reduce 未真机”。与
  `notes/xmnpu-reduce-anyd.md` §13.1（**2026-12-22 18:37 行带化后 8/8 真机 PASS**，
  `artifacts/xmnpu/p2reduce/device_results/`，rb2 R=600 走 150 bands/452 节点，
  guard task-101 已 completed）及 §9.40/§9.41 记录矛盾。已补：`notes/xmnpu-v1-acceptance.md`
  顶部 bullet + 相关条目 12-24 注记（历史数字保留）；`notes/xmnpu-reduce-anyd.md`
  顶部“待窗口”改为已 PASS 历史，新增 §14 复核。
- **边界不变**：`reduce_anyd_v1` 是 512-lane 图级组合 helper（`R>7` 行带，
  `MAX_R_PER_NODE=7`/`BAND_ROWS=4`），受 TMA u16 行跨度（`R>1` 时 `stride_a≤65535`，
  否则 `E_STRIDE_U16`）与 tail copy 16B 对齐（`E_ALIGN`）约束；不证明任意轴/ONNX 自动
  Reduce、TMA 计数循环、GEMM 或 Gate M2；旧大 R rb2 ELF 仍 fail-closed。
- **E1 审查笔记哈希时间注**：`notes/xmnpu-guard.md` §9.66 与 §66 所引
  `notes/xmnpu-guard-review-e1-vmem-loop.md` 的 `ca36d3e0…` 是 guard 登记/审查时 hash；
  lead 回填 §8 后终版文件 sha256 为 `e8a89a59…`（完整
  `e8a89a594178c5dee14f3eb49056e4dfd29cc773162b4bff86c5e3c06bf9e3a6`）。
  已在 `notes/xmnpu-guard.md`、`notes/xmnpu-p2-e1-vmem-loop.md`、本节与 §66 标注
  “登记时 vs 终版”，不修改历史审查记录/结论。
- **离线回归（2026-12-24 11:22，无设备操作）**：
  `tools/test_xmnpu_reduce_anyd.py --local-only` **406/406**（3.42 s）；
  `tools/test_xmnpu_guard.py` **209/209**（7.827 s）；`tools/test_xmnpu_preflight.py`
  **65/65**（2.956 s，rc=0）；`artifacts/xmnpu/qa/run_local_tests.py` **26/26**
  （34.3 s）。上述均全绿。
- **文档/SDK**：本次口径校准与哈希时间注同步记录
  `notes/xmnpu-p2-sdk-sync-20261224-reduce-calib.md`；SDK 计数与清单以该同步记录为准。

## 70. 2026-12-24 12:22 P1 Gather K>64 冻结单窗真机 PASS（既有 stock ELF，仅单 case）

- **前置/实现**：ONNX 前端常量一维索引 Gather 的 K>64 多段化已完成（主机/guard
  验证见 §69 前一轮记录）；`tools/xmnpu_onnx_min.py` 的 `Frontend._emit_gather_k64`
  将 K>64 拆为转置→每 64 索引一段 stock gather→`layout_channel_concat`→逆转置；
  K≤64 路径保持单节点。单 stock gather 的 guard `E_GATHER_THREADS` K≤64 上限、
  guard 规则、ELF 均未改。
- **单窗 runner 与独立复核**：新增
  `tools/xmnpu_p1_gather_k64_device.py`（720 行，sha `2d41bdad…4994`）与
  `tools/test_xmnpu_p1_gather_k64_device.py`（376 行，sha `4d0441a0…1a4`）；
  host 测试 **25/25 PASS**；`--check` PASS strict errors=0 waived=163（全为既有
  baseline，`--no-waiver` 仍 FAIL 163），无新 guard 规则/waiver；
  kc-guard3 只读独立复核 **PASS**（无阻断项）；详见
  `notes/xmnpu-guard-review-gather-k64.md`。
- **冻结与窗口前检查**：冻结 case `k70_f16_rank4_1x1x1_outer_inner1`（8 文件：
  plan 4 节点/3 边 2×stock `gatherHalfTmaSt` K=64/6 + 2×DemoAdd copy2d；Y 4096 B）；
  无历史 FROZEN/evidence；远端 runner sha `ae37d85af7f25167…`（171072 B，既有
  v5safe 审阅版）与 `.devlock` 就位；所有其他代理 inactive。
- **真机结果（2026-12-24 12:22:12）**：唯一单窗 **PASS**；evidence
  `artifacts/xmnpu/p1_gather_k64/evidence_gather_k64_20261224_122212/`；
  attempts=1、retry=false、variant_switch=false；adb_rc/runner_rc=0/0、0.104 s；
  out 4096 B，前 140 B == expected sha `289cbc11…`、尾 3956 B 全零
  （full sha `1bfb668b…`；result `out_sha256` 为前 140 B 前缀哈希）；health
  before/after ok、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变、cleanup
  rc=0、无 FROZEN。持锁 `.devlock` + `timeout 30`，只跑一次，无重试。
- **边界**：只证明此 f16 rank4 K=70 单 case 在既有 stock ELF 上逐位；不证明其他
  K>64 shape/i8、运行时索引 Gather/Scatter、通用 GEMM、TMA 计数循环/loop8 或
  Gate M2；K>65535、非末轴 rank>5 限制、AB2b blocker、S1f 冻结、S1e NOT RUN、
  loop8/TMA 计数循环冻结不变。文档见 `notes/xmnpu-gather-k64.md` §6、
  `notes/xmnpu-v1-acceptance.md` 12:35 更新与 `notes/xmnpu-guard.md` §9.67。

## 69. 2026-12-24 11:50 P1 Gather K>64 前端多段化（主机/guard 通过，未真机）

- **问题**：ONNX 前端常量一维索引 Gather 原先固定发射单个 stock `gather`，而
  lowering/guard 对单节点 K 上限 64（`E_GATHER_THREADS`）。`tools/xmnpu_layout_ops.py`
  自身的 `layout_gather` 上限 32，且仅 `layout_channel_concat` 可拼回。
- **实现（只改 `tools/xmnpu_onnx_min.py`，+63/-2）**：新增
  `Frontend._emit_gather_k64`；Gather 分支按 `K <= 64` 保留原单节点，K>64 时：
  物理轴非末轴则 `layout_transpose` 到末轴（rank<=5）→ 每 64 索引发射一个 stock
  `gather`（K<=64，idx i4）→ `layout_channel_concat(n=1,h=1,w=outer,dst_c=K)` 拼回
  → 必要时逆转置。NHWC 物理轴映射/负 axis/metadata 语义保持；`layout_*` 由既有
  `xmnpu_layout_ops.expand_ir` 展开为 copy2d，K<=64 单节点路径不变。
- **验证（纯离线）**：新增 `tools/test_xmnpu_onnx_gather_k64.py`（13 case + 1
  诊断；`OM.parse_model → GC.compile_graph → GC.interpret` 与 numpy 逐字节）—
  13/13+诊断 OK；覆盖 f16/i8、rank-1/4、axis 0..3、负 axis、outer/inner=1、
  K=65/70/130、K=64 单节点回归、NHWC Conv→Gather C/H K=70；最大展开 213 节点。
  既有回归：`test_xmnpu_onnx_gather.py --local-only` 12/12、
  `test_xmnpu_layout_ops.py` 30/30、`test_xmnpu_onnx_conv.py` 9/9、
  `test_xmnpu_onnx_slice.py` 8/8、`test_xmnpu_lowering.py` 99/99、
  `test_xmnpu_noncnn.py` 52/52、`test_xmnpu_ir.py` 34/34、guard 209/209、
  preflight 65/65、QA 26/26（34.7 s）。
- **guard 独立复核**：13 个生成 plan 使用既有 stock ELF 临时 ELF root 逐个
  `xmnpu_guard.py plan --summary --elf-root ...`，13/13 strict PASS（errors=0），
  仅既有 baseline waivers（单例 waived=163）；无新 ELF、无新 guard 规则/waiver。
- **限制/边界**：K>65535 仍不支持（`layout_channel_concat` TMA u16 `dst_c` 上限，
  明确 SystemExit）；非末轴 rank>5 不支持（`layout_transpose` 限制）；运行时
  indices Gather/Scatter 不在本题；展开节点数随 outer/rank/chunk 增长（最大测试
  213 节点）；**未真机执行 K>64 路径**，不构成 device PASS；guard 仍把任意单
  stock gather 的 K>64 视为错误（前端拆分而非放松 guard）。

## §71 P1 ConvTranspose（stride=1）主机 lowering 落地（2026-12-24 13:05）

- 实现（kc-lower，Team task-18；复核 kc-ir，Team task-19 PASS）：
  `tools/xmnpu_ir.py` `IR_OPS`/`EXTRA_OPS` 增 `ConvTranspose`（75→76，`OP_CATEGORY=conv`；
  `P0_LOWERABLE_OPS` 保持 15）；`tools/xmnpu_lowering.py` 识别 ONNX 权重
  `[Cin, OC/G, KH, KW]`，按组 reshape/转置/空间翻转成 `[OC, ICg, KH, KW]` 后复用 Conv
  路径；stride=1 时按 `effK=(K-1)*dil+1`、`effPad=effK-1-pad` 换算四侧（任一侧 <0 拒绝）。
  支持 group、dilation、非对称 pad、1×1/2×2/一般核、bias；ONNX `auto_pad`
  SAME_UPPER/SAME_LOWER 由 importer 解析为 pads，直接 IR 只接受 NOTSET。
  明确拒绝 stride≠1、output_padding≠0、动态权重/偏置、rank≠4、N≠1、负等效 pad、权重形状/分组不符。
  **无新 ELF、无 guard/runner 规则变更、未真机**；只 committed 主机 lowering/interpret 语义。
- 新增 `tools/test_xmnpu_convtranspose.py`（22 项，6 组数值+8 诊断；
  含 SAME_UPPER/SAME_LOWER、group2、rect+dilation、1×1 bias、负等效 pad 等）。
  lead 独立 ORT CPU f32 对照 12 组（stride=1；max_abs ≤5.99e-4）；kc-ir 独立只读复核 PASS：
  22/22、lowering 99/99、IR 34/34；独立 ORT 对照 max_abs 2.45e-4–2.80e-4；
  8 组 SAME pads 与 ORT 逐位一致（含 stride2 仅 importer 解析对照，不进 lowering）。
  非阻断备注：importer 既有 `w_shape[1] != w_shape[1]` 恒假条件；`_conv_weights` 的
  BN 折叠错误文案对 ConvTranspose 不可达。
- 本轮回归（2026-12-24 13:06，主机）：`test_xmnpu_convtranspose.py` 22/22、
  `test_xmnpu_lowering.py` 99/99、`test_xmnpu_ir.py` 34/34、`test_xmnpu_compile.py` 28/28、
  QA 26/26（34.2 s）；未触设备。
- 文档：`notes/xmnpu-convtranspose.md`（新）、`notes/xmnpu-lowering.md` §16、
  `notes/xmnpu-ir-v2.md` 覆盖表 76、`notes/xmnpu-v1-acceptance.md` 顶部更新注/§0、
  README；SDK 快照随后同步（`notes/xmnpu-p1-sdk-sync-20261224-convtranspose.md`）。

## §72 P1 Reduce 扩展（Mean/Sum/Max/Min + 单轴 H/W）主机 lowering（2026-12-24 13:48）

- 实现：`tools/xmnpu_lowering.py` 以 `Lowerer._lower_reduce` 支持
  `ReduceMean/ReduceSum/ReduceMax/ReduceMin`（rank-4 NCHW f16 输入、NLC 对齐缓冲）：
  空间 axes `{2,3}` keepdims 0/1（`outer=N, D=H*W, inner=Cp`）；
  单轴 `{2}`/`{3}` keepdims=1（分别为 `outer=N,D=H,inner=W*Cp` 与
  `outer=N*H,D=W,inner=Cp`）；空 axes 且 `noop_with_empty_axes=1` 直接 alias 输入
  （`reduce_noop` 统计，无新节点），空 axes 且 noop=0 按全轴拒绝。
  缺省/全轴、其他 axes 集合、单轴 keepdims=0、`ReduceProd`、NHWC logical view 均给
  结构化 `E_LOWERING`/`E_ATTR_VALUE` 诊断，不静默降级。
- 数值路径：`xmnpu_ops.reduce`，sum/mean 先用 f32 树形累加（mean 乘 `1/D` 再转 f16），
  max/min 用 f16 树形归约；全负数据测试确认无零 padding 泄漏。
- 边界：`inner > xops.MAX_DIM (65535)` 在调 `xops.reduce` 前报 `E_LOWERING`
  （TMA row-stride 限制；H-only `W*Cp` 与空间 `H*W*Cp` 均覆盖；合法边界 65520 通过）。
  该点由独立复核 MEDIUM 发现，已修复并 delta 复验。
- 测试：`tools/test_xmnpu_lowering.py` **114/114**（新增 15 check）、
  `test_xmnpu_ir.py` 34/34、`test_xmnpu_compile.py` 28/28、
  `test_xmnpu_guard.py` 209/209、`test_xmnpu_preflight.py` 65/65、QA 26/26（36.1 s）。
  kc-ir 独立复核（Team task-20/21）最终 PASS；独立 numpy 84/84、ORT 16/16、
  lowering 114/114、IR 34/34、guard 209/209、compile 28/28、preflight 65/65；
  报告 `notes/xmnpu-reduce-review.md`（sha256 `7de5a12b…`）。
- 限制：仅主机 lowering/interpret；**无新 ELF/plan、无 guard/runner 规则变化、未真机**；
  未支持任意 axes 组合、rank≠4、单轴 keepdims=0、ReduceProd、f32/i8 或动态 axes；
  直接 IR 重复 axes / keepdims 非 0/1 未校验（importer 已拦截，仅直接 IR 边界）；
  importer 缺省 axes+noop=1 的既有低风险差异未改（安全拒绝，不产错 plan）。
- 文档：`notes/xmnpu-p1-reduce.md`（新专题）、`notes/xmnpu-reduce-review.md`（复核）、
  `notes/xmnpu-lowering.md` §17、`notes/xmnpu-v1-acceptance.md` 顶部与 P1 归约行、README；
  SDK 快照随后同步（`notes/xmnpu-p1-sdk-sync-20261224-reduce.md`）。

## §73 P1 ConvTranspose stride1：CT16 唯一真机单窗 PASS（2026-12-24 14:35）

- case（冻结 `artifacts/xmnpu/p1_convtranspose_static/case16x16x16_f16/`，11 文件/10 PINNED）：
  ONNX ConvTranspose f16 3×3、stride=(1,1)、pad=(1,1,1,1)、C=OC=16，
  x `[1,16,16,16]`→y `[1,16,16,16]`，常量权重+bias；host vs ORT f32
  `max_abs=0.0036273003`（atol/rtol=0.02）。plan `9388dc0e…` 仅 2 节点/1 边
  （stock convSplitHW `1c11d990…` → DemoAddKernel `1a7f6db2…`），5 buffers，
  无新 ELF、无 guard 改动。
- 工具：新 runner `tools/xmnpu_p1_convtranspose_device.py`、
  `tools/test_xmnpu_p1_convtranspose_device.py`（35/35，host-only/mock adb）；
  `--check` guard strict PASS errors=0 warnings=0 infos=0 waived=42（9 CTRL_UNCONFIRMED +
  3 CTRL_UNVERIFIED + 30 SYNC_UNVERIFIED，均既有 stock baseline）；
  preflight targets=1/plans=1/elfs=2、unwaived=0 waived=42。
- 独立复核：kc-guard3（Team task-22）PASS，报告
  `notes/xmnpu-guard-review-convtranspose-ct16.md`（sha256 `c90df44b…`）；
  6 项 Low/Nit（cleanup 失败时 result.error 缺失、meta.json 无 pin、跨 timestamp 无全局
  FROZEN 检查、host 侧设备操作在 flock 外、uptime nan/inf、File 未关闭）记录为已知风险，
  不改已复核代码；单次窗口由流程强制。
- 真机唯一窗口：evidence
  `artifacts/xmnpu/p1_convtranspose_static/evidence_ct16_20261224_143457/`；
  attempts=1/retry=false/variant_switch=false；runner/adb rc0、elapsed 0.129 s、
  2-node graph launch 1.058 ms；8192 B out sha256 `31a475ae…` 全量 NHWC→NCHW
  f16→f32 比较 max_abs 0.0036273003、allclose .02、finite/shape 正确；
  health before/after root、boot_id `26dedf3e…` 不变、uptime 单调；
  cleanup ok、无 FROZEN.json。
- 回归（2026-12-24 14:37）：CT 22/22、lowering 114/114、IR 34/34、compile 28/28、
  CT runner 35/35、guard 209/209、preflight 65/65、CT16 --check PASS、QA 26/26（34.8 s）。
- 边界：仅此冻结 f16 case 端到端 PASS；stride>1、output_padding>0、rank≠4、N>1、
  动态权重、其它 shape/dtype、性能、生成内核、Gate M2/M3 均未达；不得重跑本 case。
  文档/SDK 同步随后（`notes/xmnpu-p1-sdk-sync-20261224-convtranspose-device.md`）。

## §74 P1 ReduceMean 主机 lowering 单窗真机 PASS（2026-12-24 15:14，4 stock ELF baseline）

- 背景：§72 已把 ONNX `ReduceMean/Sum/Max/Min` 的主机 lowering 扩到 rank4 NCHW
  空间 `axes={2,3}` 与单轴 H/W keepdims=1；本轮只冻结一个 ReduceMean 空间 axes case
  做端到端设备验证，**不改 lowering/IR/guard，不新增 ELF**。
- case：ONNX opset13 `ReduceMean(x[1,3,6,6] f32, axes=[2,3], keepdims=1)`
  → y `[1,3,1,1]`，编译 `precision=f16`；物理 x NHWC `[1,6,6,16]`（payload 1152 B，
  plan buffer 5248 B 零尾），y 逻辑 NCHW `[1,3,1,1]`（`v_y` 4096 B，仅前 32 B 有效）。
  plan `be9142d3…` 7077 B，20 nodes/25 edges/29 bufs；4 个既有 stock ELF
  （`dense_cvt.elf` `efb5ffeb…`、`demo_add_f32_copy.elf` `5913d2c3…`、
  `demo_add_f32_add.elf` `fdb457e0…`、`asm_param.elf` `953ad27f…`）。
  主机 ORT f32 vs f16 interpret `max_abs=1.0173767805099487e-5`，atol/rtol=0.02。
- guard/preflight：`xmnpu_guard.py plan --summary --elf-root ...` strict **PASS**
  errors=0 waived=88（16×ISA_CTRL_UNVERIFIED + 72×ISA_SYNC_UNVERIFIED，均为既有
  stock baseline；`ELF_BASELINES` 无 diff、无新 waiver/规则）；
  preflight `targets=1 plans=1 elfs=4 unwaived=0 waived=88 refs=20 missing=0` PASS。
- runner/复核：新增 `tools/xmnpu_p1_reduce_device.py`（sha `dee2e86d…`）及
  `tools/test_xmnpu_p1_reduce_device.py`（sha `0ed4cb48…`，host 35/35）；kc-guard3
  Team task-23 独立复核 PASS（`--check` PASS、PINNED 10/10、mock 测试、独立 ORT 值
  一致）。7 项 Low/Nit 已记录在 `notes/xmnpu-p1-reduce-device.md`（cleanup 错误字段、
  meta 非 PINNED、无全局 FROZEN、flock 范围、uptime nan、art_dir 未传、ResourceWarning），
  不阻断默认冻结路径；窗口前未改文件。
- 唯一窗口：`--run --confirm-window`，evidence
  `artifacts/xmnpu/p1_reduce_static/evidence_reduce_20261224_151450/`。
  `attempts=1/retry=false/variant_switch=false`；runner/adb rc0、elapsed 0.118 s；
  runner 日志 instantiate 3.584 ms、launch 1.529 ms；设备输出 4096 B，前 32 B 逻辑
  输出 finite、`max_abs=1.0173767805099487e-5`、`allclose(.02)=true`；
  boot_id `26dedf3e…` 未变、root 保持、uptime 559464.47→559464.96、cleanup ok、
  无 FROZEN/error。
- 回归：`test_xmnpu_p1_reduce_device.py` 35/35、`test_xmnpu_preflight.py` 65/65、
  `test_xmnpu_guard.py` 209/209、QA 26/26（35.x s，详见 acceptance 15:20 回归行）；
  未再触设备。
- 边界：仅此冻结 ReduceMean case；单轴 H/W、keepdims=0、noop、Sum/Max/Min 真机、
  任意 axes/多轴/全轴、ReduceProd、NHWC view、N>1/其它 shape、性能、生成内核/
  Gate M2/M3 未达；`notes/xmnpu-p1-reduce-device.md`；SDK 同步
  `notes/xmnpu-p1-sdk-sync-20261224-reduce-device.md`。

## §75 P1 ReduceProd 主机 lowering（2026-12-24 15:40，Round 21；仅主机/离线）

- 范围：`tools/xmnpu_lowering.py` 注册 `ReduceProd`（`LOWERING_OPS`、`_lower_reduce`
  mode map、dispatch、错误 hint）；`tools/xmnpu_ops.py` `reduce_f16` 支持 `mode=prod`
  （sum/mean/prod 统一 f32 累加；prod 用 `tile_mul_f32` 配对树、无 `1/D`；max/min 仍 f16）；
  `tools/test_xmnpu_lowering.py` 将 `reduce_prod_diag` 改为两个数值用例。未新增 ELF、
  未改 guard/preflight 规则或 waiver、未触设备。
- 支持边界与既有 P1 Reduce 一致：rank-4 NCHW f16，空间 axes `{2,3}` keepdims 0/1，
  单轴 `{2}`/`{3}` keepdims=1，空 axes+noop 恒等；其他 axes/全轴/单轴 keepdims=0/
  NHWC view 仍受控 `E_LOWERING`。
- 回归（2026-12-24 15:40）：`tools/xmnpu_ops.py --selftest` OK；
  `test_xmnpu_lowering.py` **117/117**（114→117）；`test_xmnpu_ir.py` 34/34（5.77 s）；
  `test_xmnpu_compile.py` 28/28；`test_xmnpu_guard.py` 209/209；`test_xmnpu_preflight.py`
  65/65（2.945 s）；QA 26/26（34.3 s）。
- 独立复核：kc-ir（Team task-24）**PASS**（无 HIGH/MEDIUM；自写 11/11 边界探针，
  奇 D/负值/零/keepdims=0/受控负例/既有四 Reduce），报告
  `notes/xmnpu-guard-review-reduceprod.md`（78 行，sha256
  `ac2d18b95a76be75cbeb839a76e30f32a5c02b782a51d17a78c627b7cf05a629`）。
- 当前改动文件 sha256：lowering `b7954b18…`、ops `a6e09728…`、test `4a76a5c8…`。
- 边界：仅主机 lowering/interpret；ReduceProd 及其它 axes/单轴模式未真机；不改变
  ReduceMean 15:14 单窗、AB2b B box8 blocker、loop8/TMA 计数循环冻结、E1 仅纯 VMEM
  count∈{0,1,2}、CT16 单 case 等既有结论。详见 `notes/xmnpu-p1-reduce.md` §5。

## §76 P4 健壮性诊断：E_REPORT / 错误 JSON 去 null / 确定性 fuzz（2026-12-24 16:15，Round 22；仅主机/离线）

- 改动（4 文件）：
  - `tools/xmnpu_compile.py`：`compile_model` 的 `segment_report` 写入 OSError 与 CLI
    `--report` 写入 OSError 统一为 `E_REPORT`（原 `E_INTERNAL`）；`--json` 时报告错误以
    `XmnpuError.to_dict()` JSON 输出 stdout，否则 stderr `[E_REPORT]`。
  - `tools/xmnpu_ir.py`：`Diagnostic.to_dict()` / `XmnpuError.to_dict()` 仅在非 None 时
    输出可选 `node`/`op`/`hint` 键；错误 JSON 不再含这些键的 `null`。`DIAGNOSTIC_CODES`
    12 个 IR 诊断码不变，`E_REPORT` 属 CLI/报告层码（同 `E_INTERNAL`）。
  - `tools/test_xmnpu_robustness.py`：`--report` 目录用例改为 `--json`+`E_REPORT` 并新增
    `--segment-report` 目录用例（23→24 定向）；新增固定种子 `0x584D4E5055` 的 15 个 ONNX
    变异 fuzz（5 截断/拼接 + 10 单字节翻转，`--analyze-only --precision f16 --json`），
    断言无 traceback、JSON 可解析、rc∈{0,2}、错误 `E_*`/diagnostics 非空/可选键无 null；
    总 **39** 例，报告顶层 `fuzz{seed,cases,passed}`；`_no_null_optional_fields` 也套用到
    原负例的 JSON 输出。
  - `tools/test_xmnpu_compile.py`：新增 `api_segment_report_dir`（编译 API `segment_report`
    传目录，断言 typed `XmnpuError.code=="E_REPORT"`）；28→29。
- 实测（2026-12-24 16:07–16:15）：`py_compile` OK；robustness **39/39 PASS**（~24 s；fuzz
  15/15，13 `E_MODEL_PARSE`、1 `E_SSA`、1 `E_UNSUPPORTED_OP`，全部 rc=2）；
  `test_xmnpu_compile.py` **29/29**；`test_xmnpu_ir.py` **34/34**（5.77 s）；
  `test_xmnpu_guard.py` **209/209**；`test_xmnpu_preflight.py` **65/65**（3.089 s）；
  QA **26/26**（36.4 s）；`models/reports/p4_robustness.json` 更新为 39 例
  （cases_passed=39，fuzz.passed=15）。无新 ELF/plan、无 guard/preflight/waiver 变化、未触设备。
- 独立复核：kc-guard3（Team task-25）**PASS**，无 HIGH/MEDIUM；报告
  `notes/xmnpu-guard-review-p4-robustness-r22.md`（150 行，sha256 `6c56e7c1…`），独立运行
  compile 29/29、IR 34/34、robustness 39/39。Low 发现：F1 out_dir
  `compile_report.json`/`segmentation.json` 写入仍 `except OSError: pass`（既有、本轮
  未扩大范围，已记入 `notes/xmnpu-p4-robustness.md` §3 缺口）；F2 可选键省略是有意
  schema 变化，外部严格 schema 需同步；F3 旧笔记中 `E_INTERNAL`/`E_REPORT_IO` 表述已在
  p4-robustness/acceptance 同步；F4 fuzz 未覆盖 rc=0 与 plan/ELF 变异。
- 边界：仅 CLI/报告错误路径与负例容错，不改 lowering/生成内核/运行期设备协议，不证明
  随机算子组合正确性，也不替代运行期故障注入。详见 `notes/xmnpu-p4-robustness.md`、
  `notes/xmnpu-ir-v2.md` §2.4、`notes/xmnpu-v1-acceptance.md` §0/§3.3/§3.9。

## §77 P4 健壮性 F1 关闭：out_dir 报告写失败 E_REPORT（2026-12-24 16:38，Round 23；仅主机/离线）

- 改动（3 文件）：
  - `tools/xmnpu_compile.py`：`compile_model` 自动分段 `segmentation.json` 写失败（716–724）
    不再是 `except OSError: pass`，改抛 `XmnpuError("E_REPORT", ...)`；CLI
    `<out_dir>/compile_report.json` 写失败（1123–1140）改经 `_emit_report_error(err, args.json)`
    （`--json` 输出错误 JSON 到 stdout，文本模式 stderr `[E_REPORT]`）；helper 位于 981–987。
    编译失败分支的 `--report` 写失败仍 best-effort（主错误优先）。
  - `tools/test_xmnpu_robustness.py`：新增 `compile_report_path_is_directory`
    （`--out` 目录内预建 `compile_report.json/` 目录，`--json` 断言 `E_REPORT`、JSON stdout、
    无 traceback）；总 39→**40**（25 定向 + 15 fuzz）；`models/reports/p4_robustness.json`
    更新为 `cases_passed=40`、`fuzz.passed=15`。
  - `tools/test_xmnpu_compile.py`：新增 `api_segmentation_summary_dir`（monkeypatch
    `compute_plan_segmentation` 使 `triggered=True`，预建 `segmentation.json/` 目录，断言
    typed `XmnpuError.code=="E_REPORT"`）；29→**30**。
- 实测（2026-12-24 16:30–16:35）：`py_compile` OK；robustness **40/40 PASS**（~24 s；fuzz
  15/15）、compile **30/30**、IR **34/34**、lowering **117/117**、guard **209/209**、
  preflight **65/65**、QA **26/26**（37.3 s）；`models/reports/p4_robustness.json` 重生成。
  无新 ELF/plan、无 guard/preflight/waiver 变化、未触设备。
- 独立复核：kc-guard3（Team task-26）**PASS，无阻断**；
  `notes/xmnpu-guard-review-p4-robustness-f1.md`（112 行，sha256
  `0cc25e13ff351d3d21db0e03fc1fba54ba8ce1dca76f0c6b5249a11c7d7f5f39`），独立运行
  py_compile、compile 30/30、robustness 40/40（`--no-write`）、IR 34/34；手工复现
  `--out` compile_report 目录、真实 `--out --split-nodes 1` 触发 segmentation 目录、文本
  `--report` 目录均 rc=2/`E_REPORT`。非阻断备注：编译失败时 `--report` 写失败仍被吞；
  分段失败前 `ir_v2.json` 可能已写入（out_dir 残留部分产物）；新增报告用例为 JSON/API 模式，
  文本模式暂仅手工验证（建议后续补非 JSON case）。
- 边界：仅 CLI/报告写失败路径，不改 lowering/生成内核/运行期协议；其余 fuzz/运行期缺口见
  `notes/xmnpu-p4-robustness.md` §3。同轮文档更新：`notes/xmnpu-p4-robustness.md`（40 例矩阵）、
  `notes/xmnpu-compile-cli.md`（out_dir 报告错误语义）、`notes/xmnpu-v1-acceptance.md` §0/§3.3。

## §78 P1 ReduceProd 冻结空间 case 唯一真机单窗 PASS（2026-12-24 17:09，Round 24）

- 目标与边界：Round 21 已实现的 ReduceProd 主机 lowering（`_lower_reduce`/`xmnpu_ops.reduce`
  mode=prod）首次用冻结 case 走单窗；只验证 rank-4 NCHW f16、axes `{2,3}`、keepdims=1、
  特定 `[1,2,3,5]` 形状/输入，不推广到其他 axes/dtype/keepdims=0/性能。
- 冻结产物 `artifacts/xmnpu/p1_reduce_static/case_prod_ax23_kd1_f16/`：
  - model 146 B sha256 `95e8a8b4…`；x `[1,2,3,5]` f32（seed 20261224 uniform(0.7,1.3)
    cast f16→f32，翻转 `[0,0,1,2]`/`[0,1,2,4]` 符号）→ ReduceProd axes `[2,3]` keepdims=1
    → y `[1,2,1,1]`；ORT CPU f32 reference。
  - plan 6,310 B（17 nodes / 22 edges / 20 buffers）sha256
    `53d908ede2ba5f8b8f9e11e493e3226e2c47af5f6c3ee5aec4b641e733b71664`；
    `in_x` 4,576 B（payload 480 B，余零），`v_y` 4,096 B（前 32 B 逻辑 f32 输出，
    其余 tail/padding 不比较）；3 个既有 stock ELF（各 2,600/2,600/9,200 B
    `dense_cvt`/`demo_add_f32_copy`/`demo_add_f32_mul`），无新 ELF；9 PINNED + 语义 meta。
  - guard strict `errors=0 warnings=0 infos=0 waived=88`；preflight
    `targets=1 (plans=1 elfs=3) unwaived=0 waived=88`；waiver 全 3 stock ELF baseline，
    no-waiver 仍有 88 个 policy-only；无 guard/preflight 规则/waiver 改动。
- 单窗 runner/tests：`tools/xmnpu_p1_reduce_prod_device.py`（933 行 sha256
  `c63014fd688e4c6f…84d740`）、`tools/test_xmnpu_p1_reduce_prod_device.py`
  （617 行、host **35/35** mock-only，sha256 `1914e138f6af87fb…cd589eb`）。
- 独立复核：kc-guard3 Team task-27 只读 **PASS、无阻断**；
  `notes/xmnpu-guard-review-reduceprod-device.md`（123 行，sha256
  `1e339c56036422dc…c08ff`）；7 项 LOW（cleanup.error、flock 等待边界、非默认 art_dir
  io、uptime 非有限值、远端目录预清理、meta 自述 SHA、open 未关闭），无阻断。
- 单窗前实测远端 runner：`/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` sha256
  `ae37d85af7f25167094d3710db9df04b2908f7554603f44238d6fa18001cf50c`
  （171,072 B，既有已审版本）、root、boot_id `26dedf3e…`、uptime 正常。
- 单窗结果（2026-12-24 17:09:40–41，
  `artifacts/xmnpu/p1_reduce_static/evidence_reduce_prod_20261224_170940/`）：
  `SINGLE-WINDOW REDUCE: PASS`；`attempts=1/retry=false/variant_switch=false/match=true`；
  out 4,096 B（前 32 B 比较）finite `max_abs=9.956955909729004e-05`（atol/rtol 0.02）；
  runner rc=0（0.114 s）；health before/after ok、boot_id 未变、uptime 单调、root 保持；
  cleanup ok、无 FROZEN。`out_v_y.bin` sha256 `21a6373dc91f867b…60de8c`；
  `result.json` sha256 `7af04b1b509f9f4a…7ac387`。
- 回归（host）：lowering 117/117、IR 34/34、compile 30/30、guard 209/209、
  preflight 65/65、robustness 40/40、QA 26/26（35.4 s）、prod runner 35/35。
- 文档：`notes/xmnpu-p1-reduce-prod-device.md`（新）、`notes/xmnpu-p1-reduce.md` §6、
  `notes/xmnpu-v1-acceptance.md` 17:10 口径、README/SDK 同步。
- 不改变：ReduceMean 15:14 仅其冻结 case；CT16 仅其冻结 case；AB2b B box8 blocker、
  loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 纯 VMEM 边界；无新增设备结论外推。

## 79. 2026-12-24 17:45 P1 Softmax rank-4 通道轴主机 lowering（Round 25；仅主机）

- **范围**：补齐 ONNX rank-4 NCHW Softmax 的通道轴 `axis=1`（含归一化 `axis=-3`）。
  物理缓冲仍为 NLC `[N,H,W,Cp]`；通道 C 连续且 `Cp=align16(C)`，复用既有
  `xmnpu_ops.softmax_f16`（f32 max/exp/sum，f16 输出），**无新内核/ELF、无 guard/
  preflight 规则/豁免变化、未触设备**。
- **实现**（`tools/xmnpu_lowering.py::_lower_softmax`）：rank-4 要求归一化 axis=1，
  `rows=N*H*W, cols=C, cp=align16(C)`；输出 ready 带 `rank=4,N,H,W,C,Cp,logical_shape`
  （NCHW 逻辑输出、无 `nhwc` 标记）。非通道轴（含默认 axis=-1 归一化为 3）报
  `E_LOWERING` 并提示显式 transpose；`rows>60000` 拒绝；rank2/3 最后一轴路径不变。
  独立复核 MEDIUM 后补：`_operand_ready_same` 后若 `r.get("nhwc")` 立即 `E_LOWERING`
  （防止 NHWC 逻辑视图被当作 NCHW 静默按 C 归一化）。
- **测试**：`tools/test_xmnpu_lowering.py` **122/122**（原 117；新增 `softmax_r4`
  `[2,7,3,4]` C 非对齐、`softmax_r4_c1`、`softmax_r4_axis_neg3`、
  `softmax_r4_axis3_rejected`、`softmax_r4_nhwc_flag_rejected`）。
  回归：IR 34/34、compile 30/30、guard 209/209、preflight 65/65、robustness 40/40、
  QA 26/26（35.7 s）；无设备/ADB 操作。
- **独立复核**：kc-ir Team task-28 PASS（独立 probe 17/17；C=7/1/17、axis=-3、下游
  ReduceMean+Conv1x1、rows 60000/60200、rank2/3 metadata）；发现 MEDIUM：
  `[1,8,8,8]` + dead `Transpose(perm=[0,3,1,2])` 触发 NHWC 启发式后，
  `Softmax(axis=1)` 旧路径静默按 C 归一化（max_abs 0.26595）。lead 加 guard/负例后
  task-29 delta PASS（原反例 `E_LOWERING`，NCHW `[2,7,3,4]` max_abs 2.91e-4 正常）。
  复核笔记 `notes/xmnpu-softmax-rank4-review.md` 最新 sha256
  `ecf4a3925a7576267d51fb6049d6e98602feefac62998ea20330bb272571452e`
  （原 task-28 正文 + Delta 段）。
- **边界**：仅主机 lowering/interpret；不覆盖 H/W 等非通道轴 Softmax、NHWC 逻辑视图、
  任意 axes/rank-5、f32/i8/fp8 通用 Softmax、真机 Softmax；不改变 rank2/3 既有语义与
  物理 padding 不参与归一化。详见 `notes/xmnpu-p1-softmax-rank4.md`、
  `notes/xmnpu-lowering.md` §18；SDK 同步记录
  `notes/xmnpu-p1-sdk-sync-20261224-softmax-r4.md`。

## 80. 2026-12-24 18:05 P4 CI 自包含主机回归扩展（Round 26；仅 CI 配置/文档）

- **范围**：仅修改 `.github/workflows/xmnpu-local-ci.yml` 的 host-local
  “Self-contained compiler regressions”步骤，并在 notes 中记录；无编译器代码、无新
  ELF/plan、无 guard/preflight 规则变化、**未触设备/ADB、未在 GitHub 远端触发**。
- **新增 6 项自包含测试**（不依赖 `artifacts/`、18 模型 baseline、prepared/golden 或网络；
  GitHub workflow 已安装 numpy/onnx/onnxruntime/pyyaml）：
  `test_xmnpu_ir.py` 34/34、`test_xmnpu_onnx_conv.py` 9/9、`test_xmnpu_onnx_gather.py`
  12/12、`test_xmnpu_onnx_gather_k64.py` 13/13 + 诊断、`test_xmnpu_onnx_slice.py` 8/8、
  `test_xmnpu_onnx_groupconv.py` 8/8。与既有 robustness 40/40、conv_guard 11/11、
  e2e_registry 3/3 合计 9 项。
- **验证**：PyYAML `safe_load` 解析通过；`git archive e16c61f` 干净树（无 artifacts/、
  无 prepared/golden、无 __pycache__）逐条运行 9 项全部 rc=0（合计约 55 s；
  robustness 27 s、其余每项 ≤5 s）。未做 GitHub Actions 实际运行；不改变
  `test_xmnpu_compile.py`（需 `elf22_DemoAddKernel.elf` 条件跳过）与
  `test_xmnpu_model_lib.py`（需 18 模型资产条件跳过）的既有边界。
- **限制**：`test_xmnpu_lowering.py` 等仍依赖未入库 MNIST/golden 的测试不在本次
  自包含步骤；CI 的 workflows 远端触发与 self-hosted device job 仍未验证。

## §81 P1 逐点（Max/Min/Neg/Abs）与 P3 simplify 扩展（2026-12-24 18:59，Round 27；仅主机/离线）

- **范围**：两个并行增量，均只改主机代码与测试，**未触设备/ADB、未改 guard/preflight
  规则或 waiver、无新 ELF/plan、未 commit**：
  1. P1 逐点（kc-lower / Team task-31，复核 kc-guard3 task-33）：
     `tools/xmnpu_lowering.py` 的 `ELEMENTWISE` 增加 `Max/Min`（复用
     `_lower_elementwise`：rank-4 NCHW / rank-3 NLC / rank-2 NC，常量广播与非常量
     同形约束，tilegen/legacy 双路径）；新增 `_lower_neg_abs`（`Neg = x * -1`；
     `Abs = max(x,-x)+0`，规范 `Abs(-0)=+0`）；`pack_input/unpack_output` 增补
     rank-3 NLC `[N,L,C]` → 物理 `[N,L,Cp]`。`tools/test_xmnpu_lowering.py`
     122→**135/135**。
  2. P3 `simplify`（kc-ir / Team task-32，复核 kc-model task-34/35）：
     `tools/xmnpu_passes.py` 增加 opt-in 的逐位安全规则——`Transpose(p)∘Transpose(p⁻¹)`
     对消（校验逆置换/shape/dtype/layout，尊重图输出与其它消费者）、`Max/Min(x,x)→x`、
     `Abs(Abs(x))→Abs(x)`（整数/浮点，排除 fp8/bool）。复核首轮 FAIL（MEDIUM：
     Abs 规则未校验内层单输出，可改接多输出 Abs 的另一输出）；lead 增加
     `len(p.outputs)!=1 or p.outputs[0]!=nd.inputs[0]` guard 与 `absmulti` 负例后
     delta 复核 PASS。`tools/test_xmnpu_passes.py` 24→**27/27**（25.05 s）。
- **回归（18:57–18:59，全部 rc=0）**：lowering **135/135**、passes **27/27**、
  IR **34/34**（5.64 s）、compile **30/30**、guard **209/209**、preflight **65/65**
  （3.033 s）、robustness **40/40**、QA **26/26**（34.8 s）。均为纯主机/离线。
- **独立复核记录与边界**：
  - `notes/xmnpu-p1-elementwise-review.md`（167 行 / 11,322 B，sha256
    `894266bbee9613293b65507826f550ba09e2df29124389a04cfde0ba77113c64`）PASS（无阻断）：
    F1 为既有 TileIR/legacy Max/Min `±0` tie-break 差异（不宣称逐位一致）；
    F2 `Neg` 物理 padding 为 `-0`（`unpack_output` 丢弃 padding，逻辑输出正确）；
    F3 新路径的 TileIR/NaN/±0/padding 测试覆盖不足；I1 3+ 输入 Max/Min 仍 `E_GRAPH` 拒绝。
  - `notes/xmnpu-p3-simplify-review.md`（141 行 / 11,592 B，sha256
    `14e50fd7ed5c7fc869e9e70dbc3177424e460b8057136794807ea2c1b0318471`）初判 FAIL（MEDIUM）
    后修复合入，delta PASS。LOW：Transpose 非自逆正例、ONNX→compile 端到端与
    f32/f64/uint 数值覆盖不足。
  - 真实 NPU 上的 NaN/±0/Inf、负零 padding 与 `Abs` 三步链时序/资源未验；仅记录主机
    语义。既有 AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、
    CT16/ReduceMean/ReduceProd 各仅其冻结单 case、E1 仅纯 VMEM count∈{0,1,2} 不变。
- **文档**：`notes/xmnpu-p1-elementwise-ext.md`、`notes/xmnpu-p1-elementwise-review.md`、
  `notes/xmnpu-p3-simplify-ext.md`（§4/§5）、`notes/xmnpu-p3-simplify-review.md`、
  `notes/xmnpu-lowering.md` §19、`notes/xmnpu-v1-acceptance.md`（18:59 注）、
  `README.md` 与本文件；SDK 同步见后续同步记录。

## §82 P1 Max/Min 变参（n>=2）主机支持（2026-12-25 01:20，Round 28；仅主机/离线）

- **范围**：仅改主机前端/图 lowering/优化校验与 3 个测试文件，**未触设备/ADB、
  无新 ELF/plan、无 guard/preflight 规则或 waiver 变更、未做真机验证**。
- **实现**：
  - `tools/xmnpu_onnx_importer.py`：新增 `_variadic_minmax_ctx`（约 line 841），
    `Max`/`Min` 支持 `n>=2` 输入，严格要求所有输入 dtype 一致（`E_DTYPE`）、
    逐级 NumPy 广播（失败 `E_SHAPE_INFER`）、全常量按输入次序 `np.maximum/minimum`
    折叠；1 输入仍 `E_GRAPH` 拒绝。
  - `tools/xmnpu_lowering.py`：`_lower_elementwise` 对 `Max/Min` 检查 n>=2，
    输入按序左折叠为二元 tile 链（legacy/TileIR 均可），中间结果用 scratch 缓冲，
    最后写输出缓冲；`tile_ops` 按实际二元步数递增。2 输入路径保持原行为。
  - `tools/xmnpu_passes.py`：`verify_shapes` 的 `Min/Max` 分支检查**全部**输入
    dtype 与广播形状；`_eval_fold_node` 的二元 folder 跳过 `len(inputs)!=2` 的
    `Max/Min`，避免 P3 常量折叠只算前两个输入而静默丢输入（全常量 n 元由导入器折叠）。
  - `tools/test_xmnpu_ir.py`、`tools/test_xmnpu_lowering.py`、
    `tools/test_xmnpu_passes.py` 增加覆盖并注册新 pass 测试。
- **回归（合并后主仓，01:20 左右）**：IR **35/35**（5.92 s）、lowering **138/138**、
  passes **28/28**（24.34 s）、compile **30/30**、guard **209/209**、
  preflight **65/65**（2.94 s）、QA **26/26**（34.6 s）、robustness **40/40**；
  全部 rc=0，纯主机/离线。逐项命令与覆盖见 `notes/xmnpu-p1-variadic.md` §3。
- **独立复核**：免费模型 `free-iceman` 在只读工作目录自写探针复核 P3 simplify
  规则（基线 27/27）：逆 Transpose 边界、Max/Min 幂等（f16/f32/f64/i32/u8，
  跳过 fp8/bool）、多输出 Abs 守卫不触发、三连转置语义保留均正常；发现既有边界
  「负轴 perm 未规范化且 verify_shapes 报 E_ATTR_VALUE」「bf16 实测未化简」，
  未发现新错改 bug。该复核由 lead 复跑关键项和主回归交叉验证。
- **限制**：未进行真机验证；非常量跨形广播仍受既有 lowering 限制；P3 不做
  n 元常量折叠；`Max/Min(x,x)` simplify 仍二元。无新 guard 规则/ELF/waiver。
  既有 AB2b/loop8/S1f/S1e 等冻结状态不变。
- **文档**：新增 `notes/xmnpu-p1-variadic.md`；`notes/xmnpu-v1-acceptance.md` 与
  `README.md` 加本轮主机状态；SDK 同步见后续同步记录。

## §83 P3 simplify 相邻 Transpose 任意置换复合（2026-12-25 01:43，Round 29；仅主机/离线）

- **范围**：仅修改 `tools/xmnpu_passes.py` 的 opt-in simplify pass 与
  `tools/test_xmnpu_passes.py`；**未触设备/ADB、无新 ELF/plan、无 guard/preflight
  规则或 waiver 变更、未做真机验证**。默认 `compile_model` 不启用 simplify，默认输出不变。
- **实现**：在 `_pass_simplify`（`tools/xmnpu_passes.py:1410`）Transpose 分支中，
  保留原有 `Transpose(p)∘Transpose(p⁻¹)` 对消（rule `transpose(transpose_inv(x))`），
  新增任意相邻 Transpose 复合（约 lines 1532–1589）：
  - 内层/外层均单输入、非自身且未在删除集合；
  - x/y/z dtype 相同、`y.shape=permute(x,p1)`、`z.shape=permute(y,p2)`；
  - 内层输出 y 不是图输出/图输入且无其它未删除节点消费；
  - 计算 `comp=[p1[p2[i]] for i in range(rank)]` 并校验 `z.shape=permute(x,comp)`；
  - 写 `outer.inputs[0]=x`、`outer.attrs["perm"]=[int(a) for a in comp]`，
    `drop(inner, "transpose(transpose_compose)")`；metadata/perm/shape 异常保守跳过。
- **测试**：`tools/test_xmnpu_passes.py` 的 `_eval_graph` 支持 Transpose；
  新增 `test_simplify_transpose_compose`（两连非逆、缺省 reverse perm、三连链、
  内层共享消费者负例、内层图输出负例；正例随机 f16 输入比较化简前后 bytes），
  移除旧的“非逆 perm 不化简”负例（现为合法复合路径）。测试数 28→**29**。
  `--only simplify -v` 5/5（0.01 s）；全量 29/29（25.05 s）。
- **回归（2026-12-25 01:40–01:43，全部 rc=0，纯主机/离线）**：
  IR **35/35**（5.99 s）、lowering **138/138**、passes **29/29**（25.05 s）、
  compile **30/30**、guard **209/209**（7.804 s）、preflight **65/65**（2.959 s）、
  robustness **40/40**（`--no-write`）、QA **26/26**（36.4 s）。
- **复核**：按用户 2026-12-25 指示 iceman 免费模型不稳定、尽量不使用，本轮未依赖
  该模型复核；由 lead 交叉验证：定向 simplify 5/5、全量 passes 29/29，以及 rank 3/4
  全置换对 612 组穷举（逆置换对消、非逆置换复合、输出 bytes 一致、`verify_shapes`/
  `graph.verify` 通过）；详见主笔记 §6。
- **限制**：仅主机图优化语义；负轴 perm 仍按 ONNX 规范非法并跳过；复合后的单
  Transpose 仍受后端 lowering 支持的 perm 限制；共享内层输出和图输出被保护；
  既有 AB2b、loop8/TMA 计数循环、S1f/S1e 与 Gate M2/M3 等冻结/未达状态不变。
- **文档**：新增 `notes/xmnpu-p3-simplify-compose.md`；`notes/xmnpu-v1-acceptance.md`
  与 `README.md` 记本轮主机状态；SDK 同步见后续同步记录。

## §84 P1 Transpose 通道轴保持的 rank-4 任意置换（2026-12-25 02:22，Round 30；仅主机/离线）

- **范围**：仅修改 `tools/xmnpu_lowering.py` 与 `tools/test_xmnpu_lowering.py`；
  **未触设备/ADB、无新 ELF/plan、无 guard/preflight 规则或 waiver 变更、未做真机验证**。
  不改默认 lower 支持矩阵以外已有路径：identity、`NHWC<->NCHW` 零拷贝视图、
  pixel-shuffle 与 rank-5 channel shuffle 行为不变。
- **实现**：`_lower_transpose`（`tools/xmnpu_lowering.py:1078` 起）在 NHWC 视图分支后、
  chain fallback 前，对非 NHWC 的 rank-4 NCHW ready 输入且 `perm[1]==1`
  （逻辑通道轴仍为原 C）的 6 个置换，复用 `xmnpu_layout_ops.transpose`：
  - 校验 `logical_shape==(N,C,H,W)`、`sorted(perm)==[0,1,2,3]`、
    `out_shape==permute(in_shape,perm)`；异常抛 `E_LOWERING`；
  - 物理布局为 NHWC(`Cp`)，`phys={0:0,1:3,2:1,3:2}`，
    `q=[phys[p[0]],phys[p[2]],phys[p[3]],3]`；
  - `xmnpu_layout_ops.transpose(self, r["buf"], ob, [N,H,W,Cp], q, dtype="f16")`，
    输出 buffer（`_out_buf`/`_scratch`），ready 更新 `N=in_shape[p[0]]`、
    `H=in_shape[p[2]]`、`W=in_shape[p[3]]`、`C`/`Cp` 保持，逻辑 shape 更新；
  - 调用前对单节点 dry-run `LO.expand_ir`，捕获 `SystemExit`（TMA stride/4096 节点
    上限等）并转 `E_LOWERING`，不再延迟到 compile_graph/interpret；
  - `stats["layout_ops"] += 1`；p[1]!=1 仍走原 chain fallback 并最终 `E_LOWERING`。
  - 支持映射（逻辑 p → 物理 q）：`[0,1,3,2]→[0,2,1,3]`、
    `[2,1,0,3]→[1,0,2,3]`、`[2,1,3,0]→[1,2,0,3]`、
    `[3,1,0,2]→[2,0,1,3]`、`[3,1,2,0]→[2,1,0,3]`（identity 走原路径）。
- **测试**：`tools/test_xmnpu_lowering.py` 新增 `transpose_r4_hw`
  （`[0,1,3,2]` 最终输出）与 `transpose_r4_cycle_relu`（`[2,1,3,0]` 内部消费+Relu）；
  原负例用的 `[0,1,3,2]` 改为仍不支持的 `[0,2,1,3]`，保留 bad_transpose 与
  softmax analyzer 的拒绝断言。另有 C=5 非 16 倍数正例 `transpose_r4_c5`、
  `LO=None` 与 4097×4097 展开上限两个负例；lowering 测试 138→**148/148**（0 failed）。
  附加 6 个 `p[1]==1` 置换全量自检 6/6（误差 0）。
- **回归（2026-12-25 02:20–02:22，全部 rc=0，纯主机/离线）**：
  IR **35/35**（5.88 s）、lowering **148/0**、passes **29/29**（24.01 s）、
  compile **30/30**、guard **209/209**（7.800 s）、preflight **65/65**（2.956 s）、
  robustness **40/40**（`--no-write`）、QA **26/26**（34.6 s）。
- **复核**：`free-beam` 只读复核（Timeline task `p1-transpose-review`）完成：
  144/144 时点通过，全部 6 个 `p[1]==1` 置换与 C=5 非 16 倍数正确（误差 0.000854），
  输出/内部消费/io_layout/拒绝路径/负例改动正确；2 个 Medium（`SystemExit` 未结构化、
  未预校验 TMA/节点上限）已由 dry-run 修复，补测后 148/148；Low f16 硬编码与更多
  consumer/NHWC 输入测试留作后续。按用户指示未使用 iceman。
- **限制**：仅 f16；仅 rank-4 非 NHWC、`perm[1]==1`；通用转置是物化 copy，
  非零拷贝视图；大张量触及 `xmnpu_layout_ops` 的 `MAX_DIM=65535` /
  `MAX_TRANSPOSE_NODES=4096` 时经 lowering dry-run 转 `E_LOWERING`（其他 layout op
  仍可能抛 `SystemExit`）；复制完整 Cp
  padding 通道，正确性依赖下游只读取逻辑 C 通道；p[1]!=1、NHWC 输入与其他 rank
  的任意置换仍未支持；既有 AB2b/loop8/TMA、S1f/S1e、Gate M2/M3 冻结/未达状态不变。
- **文档**：新增 `notes/xmnpu-p1-transpose-chfixed.md`；`notes/xmnpu-v1-acceptance.md`
  与 `README.md` 记本轮主机状态；SDK 同步见后续同步记录。

## §85 P4 CI passes 自包含子集接入 host-local（2026-12-25 02:45，Round 31；仅 CI/文档）

- **触发**：P4 `p4-ci` 自包含主机回归自 Round 26 为 9 项，遗漏 graph passes 纯图优化用例；
  分支改动均在测试/CI/文档，不改编译器、lowering、guard/preflight 规则或 waiver。
- **变更**：`tools/test_xmnpu_passes.py` 新增 `MODEL_DEPENDENT_TESTS`（6 个依赖
  `models/prepared`/`models/onnx`/artifacts 的用例）与 `--self-contained`；过滤在 `--list`
  和 `--only` 之前应用，默认全量行为不变（29 项）。工作流 self-contained 步骤在 IR 后加入
  `test_xmnpu_passes.py --self-contained`，步骤从 9→**10 项**；workflow 仅根仓库保留。
- **验证（纯主机/离线、未触设备/ADB）**：`--list` 29、`--list --self-contained` 23（排除
  `test_verify_shapes_prepared_models`、`test_conv_affine_densenet_local`、
  `test_optimize_pipeline_and_optin`、`test_compile_default_sha_and_optin`、
  `test_e2e_local_models_bitwise`、`test_cli_passes_json_and_errors`）；自包含 **23/23**
  （0.02 s）；全量 **29/29**（23.85 s）；PyYAML 通过。HEAD `69ccece` 干净归档 +
  覆盖两修改文件、无 `models/prepared` 与 `artifacts/mac-analysis`：10 项全 rc=0
  （robustness 40/40、conv_guard 11/11、e2e_registry 3/3、IR 35/35、passes 23/23、
  ONNX conv 9/9、gather 12/12、gather_k64 13/13+diagnostic、slice 8/8、groupconv 8/8）。
- **限制**：6 个模型/artifacts 相关用例仍不进入无资产 CI；远端 GitHub workflow 未触发；
  CI runner 的 `python` 环境未在本机实测；无新 ELF/plan，未改默认全量测试行为。
- **文档**：新增 `notes/xmnpu-p4-ci-passes-selfcontained.md` 与同步记录
  `notes/xmnpu-p4-sdk-sync-20261225-ci-passes.md`；README 记 9→10 项与 SDK 计数；
  acceptance 自包含项记 10 项；SDK 同步更新。

## §86 P1 Cast 浮点 f16↔f32 主机 lowering（2026-12-25 03:00，Round 32；仅主机/离线）

- **触发**：P1 lowering 的 `LOWERING_OPS` 已有 `Cast`，但 dispatch 无处理，任何残留
  `Cast`/`CastLike`（前端分解为 `Cast`）都会以不支持算子返回 `E_LOWERING`。P1 内部计算恒为
  f16，且 `io_layout` 的浮点主机↔plan 边界本来就输出/接收 f16 物理缓冲，因此 f16↔f32
  之间不存在实际精度转换；本轮只补这两类别名，不扩大其它类型覆盖（P1 量化/类型通用化的
  per-axis、i8/u8、fp8、f64 等仍留后续）。
- **语义/实现**：`tools/xmnpu_lowering.py` 导入 `canonical_dtype`；`LOWERING_OPS["Cast"]`
  标注 type/strategy；在 Identity/Dropout 别名分支后新增 Cast 分支：
  - 仅当源 dtype 与 `attrs["to"]` 都属于 `{f16, f32}`、无 `saturate`、输入输出 shape 相同
    且输出节点存在时接受；否则 `E_LOWERING`（`op=Cast`，给出 dtype/hint 或 saturate/shape 诊断）；
  - 非常量符号视图输入：复制 `views` 表项（保持 NHWC/reshape 等视图关系，不发节点）；
  - 就绪缓冲输入：复制 `ready` 字典并更新 `logical_shape`（**保留 `nhwc` 等字段**，不使用会
    丢失 NHWC 标记的 `_canon_ready`）；因此在 lowering 中 `Transpose NHWC → Cast → Transpose
    NCHW` 仍为 no-op 视图；
  - 模块 docstring、`LOWERING_OPS` 与不支持算子 hint 同步列出 Cast(f16↔f32)。
  - 未改 `passes.py`（`verify_shapes` 已校验 Cast 输入输出 shape/dtype，常量 Cast 由 importer
    折叠）、未改 guard/preflight 规则、无新 ELF/plan。
- **测试**：`tools/test_xmnpu_lowering.py` 148→**151/151**：`cast_f16_f32_alias_accuracy`
  （Cast f16→Mul(0.5)→Cast f32 得 f16 乘积）、`cast_nhwc_view_alias_accuracy`
  （Transpose→Cast→Transpose 保持 NHWC 视图）、`cast_f64_unsupported`（`E_LOWERING` 且
  `op=Cast`）；`tools/test_xmnpu_compile.py` 30→**32/32**（公开 `compile_model` 编译
  Cast→Relu→Cast 的 P1 图，status=ok + reference 输出）。首轮测试因漏导入
  `canonical_dtype` 报 `NameError`，已修复后 151/151；NHWC 测试输出声明为 f16 后通过。
- **回归（2026-12-25 03:07–03:09，`/tmp/round32_regress.log`，全部 rc=0，纯主机/离线）**：
  IR **35/35**（5.87 s）、lowering **151/0**、passes **29/29**（25.29 s）、
  compile **32/32**、guard **209/209**（7.863 s）、preflight **65/65**（3.142 s）、
  robustness **40/40**（`--no-write`）、QA **26/26**（36.2 s）。
  `models/reports/p4_robustness.json` 未写；未触设备/ADB、未新增 guard/preflight 规则或 waiver。
- **复核**：free-beam 只读复核（Timeline task `p1-cast-review`）完成：其独立运行 lowering
  **151/151**、compile **32/32**、全量 QA 26/26；确认 dtype/saturate/shape 拒绝与 view/ready
  两路 NHWC 保留、const 物化符合预期，**无阻断性 bug**。Low 级建议（ready 分支 nhwc 自动用例、
  非法 saturate/shape 的直接 IR 单测、f32/f16 const 用例、pixel_shuffle/chain/flatten view、
  Cast stats/notes）本轮未补，留作后续加固；按用户指示未使用 iceman。
- **限制**：只支持 f16↔f32；未支持 f64/bf16/float8/i8/u8/i32/i64/bool、`saturate`、
  shape 改变的非法 Cast；非常量视图经 `fold_constants=False` 的极端常量视图未专门补测；
  语义依赖 P1 内部恒 f16 与 float io 已输出 f16 的既有约定，未做真机验证。
- **文档**：新增 `notes/xmnpu-p1-cast-float.md`；本状态 §86、acceptance、README 与 SDK
  同步见后续提交。

## §87 P1 布局搬运全轴：Concat/Split 全轴 + Slice W 修复（2026-12-25 03:47，Round 33；仅主机/离线）

- **范围**：修改 `tools/xmnpu_lowering.py` 与 `tools/test_xmnpu_lowering.py`；
  **未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未新增依赖**；
  P2/P3 冻结与未达状态不变。
- **触发**：
  - `_lower_slice` 旧 axis=3（W）分支 `copy=length` 漏乘通道对齐宽度 `Cp`，对 C>1 或
    `Cp>1` 会只复制每行前 `length` 字节；同时未在进入 copy2d 前检查 W 行步长上限。
  - `_lower_concat` rank-4 只有 axis=1、rank-3 只有 axis=1/2；`_lower_split` rank-4 只有
    axis=1、rank-3 只有 axis=2、rank-2 没有 axis=0；其它轴在 P1 lowering 直接
    `E_LOWERING`。
- **实现**（`tools/xmnpu_lowering.py`，行号为本轮工作树大致位置）：
  - `_lower_split`（line ~2091）：增加 `axis` 越界 E_ATTR_VALUE；rank-4 新增
    axis=0（rows=part*H*W, copy=cp）、axis=2（每 n 行 part*W）、axis=3（每 n 行 H,
    copy=part*cp, src_row=W*cp, dst_row=part*cp，检查 `part*cp`/`W*cp`≤65535）；
    rank-3 新增 axis=0（rows=part*L）与 axis=1（每 n 行 part）；rank-2 新增 axis=0
    （rows=part, copy=cp）；新增 split 求和/shape/零尺寸分段诊断。
  - `_lower_slice`（line ~2296）：axis=3 改为 `copy=length*cp`，并在 copy 前检查
    `W*cp`/`length*cp`≤65535；N/H 分支公式不变；新增 axis 越界 E_ATTR_VALUE 与零尺寸拒绝。
  - `_lower_concat`（line ~2580）：rank-4 支持 axis 0/1/2/3（axis=1 保持旧通道拼接；
    axis=0 连续 N 块、axis=2 每 n 按 H 行、axis=3 每 n 按 H 行以 `wi*cp`→`W*cp` 行步长
    拼接，W 步长≤65535）；rank-3 统一处理 axis 0/1/2；新轴路径拒绝 NHWC 标记输入，
    新增输入 shape/channel 布局与输出维求和校验；新增 axis 越界 E_ATTR_VALUE 与零尺寸拒绝。
  - 复核加固：`_ensure_ready`/新增 `_materialize_const_ready`（约 lines 753–788）物化
    `const_alias` 常量视图（2D/3D/4D）并对 `alias` 明确报 E_LOWERING；`_finish`（约 line 4165）
    对所有 ready 值检查 `Cp <= XOPS.MAX_DIM(65535)`，超限 E_LOWERING fail-closed；
    Concat/Slice/Split 均拒绝零尺寸输入/输出。
  - `LOWERING_OPS` 的 Concat（两处）、Split、Slice 策略文本同步支持矩阵；未改 parser /
    importer / passes / guard / preflight / graph compiler / 内核 / runner。
- **测试**：`tools/test_xmnpu_lowering.py` 151→**172/172**（新增 19 个 check，约 lines
  1122–1216）：Slice N/H/W、Concat rank-4 N/H/W、Split rank-4 N/H/W（含非均匀
  `[1,3]`、`[2,4]`）、rank-3 `concat_r3_n`/`split_r3_n`/`split_r3_l`、rank-2
  `split_r2_n`；C=3 非 16 倍数，slice/split stats 断言。首轮 170 passed, 0 failed；
  复核后新增 2 个 check（约 lines 1534–1567：零尺寸 Concat 抛 E_SHAPE_INFER；
  `fold_constants=False` 的 Reshape 常量 const_alias + Slice 可 lower）后 **172/172**。
- **回归**（最终 `/tmp/round33_regress2.log`，2026-12-25 03:44–03:46，全部 rc=0）：
  IR **35/35**（5.87 s）、lowering **172/0**、passes **29/29**（24.85 s）、
  compile **32/32**、guard **209/209**（7.798 s）、preflight **65/65**（2.955 s）、
  robustness **40/40**（`--no-write`）、QA **26/26**（34.3 s）。
  `models/reports/p4_robustness.json` 未写；未触设备/ADB。
- **复核**：free-beam 只读复核完成（Timeline task `p1-layout-axes-review`，只写
  `/tmp/free_eval/beam_r33/`，报告 `review.md`；未改仓库）：复核时点 170/170；随机差分
  rank-4 60 + rank-3 40 + rank-2 30、0 失败；W*Cp 65535 接受/65536 拒绝、H slice 40000
  行通过/131070 行拒绝、split H 2×20000 行通过；公式审计未发现 q 映射/基础输出 bug。
  Medium #1 零尺寸 Concat 已改 E_SHAPE_INFER 并加回归 check；Medium #3 const_alias 已支持
  物化并加回归 check；Medium #2 NHWC fail-closed 保留为明确限制；Low 项已处理 alias 报错、
  Slice/Concat axis E_ATTR_VALUE、Cp>MAX_DIM fail-closed、Slice 行数限制表述澄清。
  未使用 iceman（按用户最新口径）。
- **限制**：仅主机/离线；新 Concat/Split 轴路径仅支持非 NHWC rank-4/3/2；
  Split 零尺寸分段仍拒绝；W 轴（axis=3）显式检查 65535 上限，N/H 轴仍依赖
  `xmnpu_ops._copy2d` 现有分带/限制，`Cp > 65535` 已全局 fail-closed；
  const_alias 仅物化 2D/3D/4D；未扩展 arbitrary Transpose/Cast/量化布局；
  复核残余：随机差分 probe 未纳入仓库测试。
- **文档**：新增 `notes/xmnpu-p1-layout-axes.md`；同步记录 `notes/xmnpu-p1-sdk-sync-20261225-layout-axes.md`；acceptance/README/SDK 已同步（247 tools / 268 notes.md、notes/ 271 文件、sdk/xmnpu 1,392 文件 / 296603181 B）。

## §88 P1 Reduce rank-3 NLC 轴 1 支持（2026-12-25 04:07，Round 34；仅主机/离线）

- **范围**：Round 34（lead 实现、free-beam 只读复核）在 `tools/xmnpu_lowering.py::_lower_reduce` 增加 rank-3 NLC（`(N,L,C)`）ReduceMean/Sum/Max/Min/Prod 的 axis 1（含 -2）支持，`keepdims=0/1`；复用现有 `xmnpu_ops.reduce`（`outer=N`、`D=L`、`inner=Cp`；`keepdims=1` ready `(N,1,C)` rank-3，`keepdims=0` ready `(N,C)` rank-2 NC）。修复空 axes 非 noop 的全轴集合为 `range(rank)`；rank-4 既有支持集合与行为不变；rank-3 其它 axes/全轴/rank-2/NHWC 仍拒绝。仅改 lowering、测试与文档；**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。
- **实现**：`_lower_reduce`（约 line 1873）rank 允许 3/4；axes 按 rank 归一化越界 `E_ATTR_VALUE`；rank-3 分支仅 `{1}`，输入 ready 校验 `rank==3` 与 `L/N/C/Cp`；输出 shape 校验 `(N,1,C)` / `(N,C)`；空 axes 非 noop 归约全轴；`LOWERING_OPS` 5 个 Reduce 策略文本、unsupported hint 与模块 docstring 同步。
- **测试**：`tools/test_xmnpu_lowering.py` 172→**179/179**（新增 7 check：rank-3 ReduceSum axes input keepdims=1、ReduceMean axes[-2] keepdims=0、空 axes noop identity、空 axes 非 noop 拒绝、axis0 拒绝；C=5、N=2）。lead 临时探针覆盖 Max/Min/Prod C=5 keepdims 0/1、Softmax(rank-3 axis=2)→ReduceSum(chain) keepdims 0/1，误差 4.1e-4–7.3e-3；未入库。
- **回归**（`/tmp/round34_regress.log`，2026-12-25 04:02–04:04，EXIT=0）：IR 35/35（5.88 s）、lowering **179/179**、passes 29/29（27.34 s）、compile 32/32、guard 209/209（7.787 s）、preflight 65/65（3.044 s）、robustness 40/40（`--no-write`）、QA 26/26（36.6 s）。
- **复核**：free-beam 只读复核完成（Timeline task `p1-reduce-nlc-review`；报告 `/tmp/free_eval/beam_r34/review.md`；未改仓库）：本轮 lowering 179/179（6.304 s）；独立探针 22/22（Max/Min/Prod、C=5、N=2、keepdims 0/1、Softmax→ReduceSum、诊断负例），PASS、无阻断 bug。残余风险：keepdims/noop/重复 axes 依赖 importer 校验、outer/D 上限依赖内核、rank-3 keepdims=0 输出 rank-2 NC、空 axes 非 noop fail-closed；未使用 iceman（按用户指示）。
- **限制**：仅 rank-3 NLC axis 1（-2）；rank-3 其它 axes、全轴、rank-4 batch/channel、rank-2、NHWC 逻辑视图、rank-4 单轴 keepdims=0 仍拒绝；输出 rank-3 NLC/rank-2 NC 物理 Cp 对齐；未真机；不改变 P2/P3 冻结项。
- **文档**：新增 `notes/xmnpu-p1-reduce-nlc.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-reduce-nlc.md`；工具/测试同步进 SDK；终版 247 tools / 270 notes.md（notes/ 273 文件）、sdk/xmnpu 1,394 文件 / 296627478 B。

## §89 P1 Reduce batch/rank-2 轴延伸（2026-12-25 04:31，Round 35；仅主机/离线）

- **范围**：Round 35（lead 实现、free-beam 只读复核）在 `tools/xmnpu_lowering.py::_lower_reduce` 增加 rank-4 NCHW batch 轴组合（`{0}`、`{0,2}`、`{0,2,3}`，均 keepdims=1）、rank-3 NLC 的 `{0}`（keepdims 0/1）与 `{0,1}`（keepdims=1）、rank-2 NC 输入 `{0}`（keepdims=1）的 ReduceMean/Sum/Max/Min/Prod；复用 `xmnpu_ops.reduce`（outer=1，D=N / N*H / N*H*W / N*L，inner=H*W*Cp / W*Cp / Cp / L*Cp / Cp）；既有 rank-4 空间轴、rank-3 轴 1、空 axes noop 语义保持。仅改 lowering、测试与文档；**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。
- **实现**：`_lower_reduce`（约 line 1874）允许 rank 2/3/4 并按输入秩解包 `N,C,H,W` / `N,L,C` / `N,C`；rank-4 不支持集合仍保留 `unsupported axes` 与 `keepdims=1` 文案，rank-3 保留 `unsupported rank-3 axes`，rank-2 用 `unsupported rank-2 ...`；rank-3 batch keepdims=0 输出 rank-2 NC `(L,C)`（ready N=L），rank-3 keepdims=1 输出 `(1,L,C)`；rank-2 仅接受 `{0}` keep=1，输入 ready 校验 `rank==2` 与 `(N,C,Cp)`；inner>MAX_DIM 仍 fail-closed。`LOWERING_OPS` 5 个 Reduce 策略文本与 unsupported hint 同步；无其它源码/内核改动。
- **测试**：`tools/test_xmnpu_lowering.py` 179→**196/196**（新增 17 个 check：rank-4 `{0}` Mean、`{0,2}` Sum opset13 axes input、`{0,2,3}` Prod；rank-3 `{0}` Max（全负输入）、`{0}` keepdims=0 Mean、`{0,1}` Sum；rank-2 `{0}` Mean；负例含 rank-3 `{0,2}`、rank-4 `{0}` keepdims=0、rank-2 channel 轴、rank-4 `{0}` 大空间尺寸 `MAX_DIM`；原 `reduce_nlc_axis0_diag` 改为 axis02 负例）。
- **回归**（`/tmp/round35_regress.log`，2026-12-25 04:20–04:23，EXIT=0）：IR 35/35（5.92 s）、lowering **196/196**、passes 29/29（25.72 s）、compile 32/32、guard 209/209（7.835 s）、preflight 65/65（2.934 s）、robustness 40/40（`--no-write`，24.632 s）、QA 26/26（34.9 s）。
- **复核**：free-beam 只读复核 PASS（Timeline task `p1-reduce-batch-review`；报告 `/tmp/free_eval/beam_r35/review.md`；探针 `/tmp/free_eval/beam_r35/probe.py`；未改仓库）：lead lowering 196/196（5.609 s）；独立探针 62/62（4 个 Reduce op、新增轴集合、负轴、节点 outer/D/inner 断言、不支持组合/越界/inner 超限）；确认 outer/D/inner 与 NCHW/NLC/NC 布局一致、输出 shape/ready 元数据一致、fail-closed 正确。残余风险（低）：仅 inner/Cp 显式由 MAX_DIM 限制，outer*D 依赖内核/解释器约束；keepdims/noop/重复 axes 依赖 importer 校验；rank-3 batch keepdims=0 输出 rank-2 NC 需消费方显式 reshape；`C=65535→Cp=65536` 仍会被 TMA stride 限制拒绝；建议以后在仓库测试中补节点级 outer/D/inner 与负轴断言（本轮独立探针已覆盖）。未使用 iceman（按用户指示）。
- **限制**：不支持 channel 轴/全轴归约/其它多轴组合、rank-4 batch keepdims=0、NHWC 逻辑视图、rank-2 channel 归约；仅主机/离线，未真机验证；不改变 P2/P3 冻结项。
- **文档**：新增 `notes/xmnpu-p1-reduce-batch.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-reduce-batch.md`；工具/测试与 4 篇 notes 同步进 SDK；终版 247 tools / 272 notes.md（notes/ 275 文件）、sdk/xmnpu 1,396 文件 / 296656648 B。

## §90 P1 Slice 非通道轴正步长（2026-12-25 04:56，Round 36；仅主机/离线）

- **范围**：Round 36（lead 实现、free-beam 只读复核）在 `tools/xmnpu_lowering.py::_lower_slice` 增加单轴正步长（`step>1`）Slice lowering：rank-4 NCHW 的 N/H/W、rank-3 NLC 的 N/L、rank-2 NC 的 N；通道轴 step 仍须为 1，负步长/多轴/NHWC/空结果/shape 不符仍拒绝；新增长度 `ceil((end-start)/step)` 与输出 shape 校验。仅改 lowering、测试与文档；**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。
- **实现**：`_lower_slice`（line 2383）正步长计长并校验 `out_shape[axis]`；rank-4 N/H/W、rank-3 N/L、rank-2 N 以逐输出行/列 copy2d 搬运；`step<1` 与通道轴 `step>1`、多轴/越界/NHWC 明确 `E_LOWERING`；W 轴保持 Round 33 的 `copy=length*Cp` 修复；节点/行步长限制沿用 65535，`W*Cp` 检查。复核后新增 `_MAX_STRIDED_SLICE_COPIES = 4096`（line 122）与六个 strided 分支的显式 copy2d 调用数上限（`length` / `N*length`），超限 `E_LOWERING` 带 `copy2d nodes`/`cap`；`LOWERING_OPS["Slice"]` 策略说明同步。
- **测试**：`tools/test_xmnpu_lowering.py` 196→**212/212**（7 个正步长正例 × 2 checks + 通道/负步长 2 checks）→复核后加 6 个调用上限拒绝用例 → **218/218**。验证覆盖 rank-4 `(3,3,5,6)` N/H/W step=2 与负 start `-4:-1:2`、rank-3 `(2,5,3)` N/L、rank-2 `(5,3)` N、C=17/non-square、exact f16、`slice_ops` 计数。随机 f16 舍入差分 32/32 逐位一致；`py_compile` 通过。
- **回归**（/tmp/round36_regress2.log，2026-12-25 04:49–04:52，EXIT=0，最终加 cap 版本）：IR 35/35（5.90 s）、lowering **218/218**、passes 29/29（26.25 s）、compile 32/32、guard 209/209（7.827 s）、preflight 65/65（2.913 s）、robustness 40/40、QA 26/26（34.3 s）；`models/reports/p4_robustness.json` 回归写脏后已恢复。首轮加 cap 前日志 /tmp/round36_regress.log（lowering 212，EXIT=0）仅作历史。
- **复核**：free-beam 只读复核 PASS（Timeline task `p1-slice-steps-review`；报告 `/tmp/free_eval/beam_r36/review.md`；探针 `/tmp/free_eval/beam_r36/probe.py`；未改仓库）：复核时点 lowering 212/212、独立探针 51/51；确认正步长 copy2d 几何/偏移/length 公式与通道 padding 正确；无阻断 bug。残余风险：strided H/W/L 每次选中索引一个 copy2d（复核后新增 4096 fail-closed 上限，未纳入复核时点，此后由本机 6 个负例与最终全量回归验证）；输出 shape 只显式校验被切轴；导入层空切片已拒绝、直接 IR 调用仍 lowering 拒绝；C 接近 65535 时 Cp 触发既有 TMA row-stride 限制。未使用 iceman（按用户指示）。
- **限制**：仅单轴正步长；不支持负步长、多轴组合、通道轴 step>1、任意 rank/NHWC 逻辑视图；未真机验证；无新内核；不改变 P2/P3 冻结项。
- **文档**：新增 `notes/xmnpu-p1-slice-steps.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-slice-steps.md`；工具/测试与 4 篇 notes 同步进 SDK；终版 247 tools / 274 notes.md（notes/ 277 文件）、sdk/xmnpu 1,398 文件 / 296689099 B。

## §91 P1 Transpose 通道轴保持布局扩展（2026-12-25 05:28，Round 37；仅主机/离线）

- **范围**：Round 37（lead 实现、free-beam 只读复核）在 `tools/xmnpu_lowering.py::_lower_transpose` 扩展 rank-4 NHWC 逻辑输入/输出与 rank-3 NLC 的通道轴保持布局族：NHWC 输入 `p[1]==3` → NCHW、NCHW 输入 `p[3]==1` → NHWC、NHWC 输入 `p[3]==3` → NHWC、rank-3 NLC `p[2]==2`；既有 rank-4 NCHW `p[1]==1` 分支统一走 helper；复用 `xmnpu_layout_ops.transpose`，dry-run `LO.expand_ir`，并把布局展开/材化的 `SystemExit` 转 `E_LOWERING`；修复 `unpack_output` 的 NHWC 4D 逻辑输出解包 bug。仅改 lowering、测试与文档；**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。
- **实现**：新增 `_transpose_via_layout`（line 1101，含 dry-run `LO.expand_ir`、材化 try/except SystemExit、ready 元数据与 rank-3 清理 H/W）；`_lower_transpose` line 1158 起新增 NHWC→NCHW、NCHW→NHWC、NHWC→NHWC 与 rank-3 NLC 分支（line 1249/1273/1295/1324 附近）；NCHW `p[1]==1` 复用 helper；`unpack_output`（line 4780）按 `logical_layout=="NHWC"` reshape 物理 `(N,H,W,Cp)` 后取 `[..., :C]`；模块 docstring/`LOWERING_OPS["Transpose"]` 策略同步。其它置换/通道轴被置换/非法 shape 仍拒绝（`[0,2,1,3]` 仍 E_LOWERING）。
- **测试**：`tools/test_xmnpu_lowering.py` 218→**231/231**（`unpack_nhwc_roundtrip` + NHWC/NCHW/NLC 正例 accuracy/stats/io + rank-3 通道非末轴拒绝）→复核后加模拟 `LO.transpose` SystemExit 用例 **232/232**。覆盖 C=5、N=2/3、NHWC 直接输出 io_layout、LO 缺失、4097×4097 expand_ir 上限和材化 SystemExit 结构化拒绝；`py_compile` 通过。
- **复核**：free-beam 只读复核 PASS（Timeline task `p1-transpose-channel-last-review`；报告 `/tmp/free_eval/beam_r37/review.md`、探针 `/tmp/free_eval/beam_r37/probe_transpose.py`；未改仓库）。复核时点 lowering 231/231；独立探针遍历 24 个 NCHW-family 置换，13 条支持路径 max abs ≤ 0.0008120536804199219，其余结构化 E_LOWERING；确认 q 映射/ready 元数据/Cp、NHWC unpack、失败路径无 SystemExit 泄漏。复核 Low/Medium 已修：NCHW `p[1]==1` 统一 helper、helper 捕获材化 SystemExit、rank-3 清理 H/W、unpack_output docstring；未使用 iceman（按用户口径）。
- **回归**（/tmp/round37_regress2.log，2026-12-25 05:23–05:25，EXIT=0，复核后最终版本）：IR 35/35（5.96 s）、lowering **232/232**、passes 29/29（23.86 s）、compile 32/32、guard 209/209（7.777 s）、preflight 65/65（2.980 s）、robustness 40/40（`--no-write`）、QA 26/26（34.3 s）；`models/reports/p4_robustness.json` 未写脏。首轮日志 `/tmp/round37_regress.log`（复核前 lowering 231）仅作历史。
- **限制**：仅支持通道轴保持族（rank-4 NCHW/NHWC 指定置换 + rank-3 NLC 末轴），不支持通道轴被置换的 rank-4（如 `[0,2,1,3]`）或 rank-3 非末轴；未新增真机验证；不改变 P2/P3 冻结项。
- **文档**：新增 `notes/xmnpu-p1-transpose-channel-last.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-transpose-channel-last.md`；工具/测试与 4 篇 notes 同步进 SDK；终版 247 tools / 276 notes.md（notes/ 279 文件）、sdk/xmnpu 1,400 文件 / 296724553 B。

## §92 P1 Pad 四维零填充扩展（2026-12-25 05:47，Round 38；仅主机/离线）

- **范围**：Round 38（lead 实现；free-beam 只读复核）在 `tools/xmnpu_lowering.py::_lower_pad` 扩展 rank-4 NCHW 的 `mode=constant, constant_value=0` 零填充，支持 8 值 pads 的 batch/channel/H/W 四维（`[pn0,pc0,pt,pl,pn1,pc1,pb,pr]`）；无 channel pad 保留 per-N spatial 快路径，有 channel pad 时按 `(n,h)` 发射 copy2d 搬像素内通道；空张量输入/输出以 `E_LOWERING` 明确拒绝；`reflect` 仍只支持 spatial H/W。仅改 lowering、测试与文档；**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。
- **实现**：`_lower_pad` line 2744 起；8 值 pads 解包与输出 shape 计算（line 2771 附近）；空张量守卫 line 2782；constant-0 无 channel pad 快路径 line 2819（per-N copy2d，batch 偏移 `n+pn0`，`dst_off=(((n+pn0)*OH+pt)*OW+pl)*Cp`）；channel-pad 路径 line 2826 起（copy2d `rows=W, copy=C, src_row=Cp, dst_row=Cp_out`，`src_off=(n*H+h)*W*Cp`，`dst_off=((((n+pn0)*OH+h+pt)*OW+pl)*Cp_out+pc0)`，`N*H<=4096` 容量上限）；ready 元数据更新 `ON/OC/OH/OW` 与 `Cp_out`；`LOWERING_OPS["Pad"]` 策略更新（line 163）、模块 docstring 同步。未改 importer/passes/guard/preflight/图编译器/内核/runner。
- **测试**：`tools/test_xmnpu_lowering.py` 232→**239/239**（+7 四维 Pad checks：all-dims、channel restride C=16→19/Cp 16→32、batch-only、reflect batch 诊断）→复核修复后 **243/243**（+4：空 H/空 N 诊断、channel-pad 节点数 4097 拒绝、4096 边界 lower）；含 `pad_empty_h`/`pad_empty_n`/`pad_channel_cap_over`/`pad_channel_cap_4096`。`py_compile` 通过；额外 36 组随机形状/pads 探针（临时 `/tmp`）与 `np.pad` 误差 ≤1e-3。
- **复核**：free-beam 只读复核 PASS（Timeline task `p1-pad-general-review`；报告 `/tmp/free_eval/beam_r38/review.md`，探针 `probe_pad.py`/`probe_fuzz.py`/`probe_empty.py`/`probe_reject.py`；未改仓库）。复核时点 lowering 239/239；独立探针 5 个代表 + 30 个随机形状/pads 全部通过，max abs err ≤ 0.00065135956；确认 GC `init="zero"`、channel pad 的 Cp 16→32、row stride/偏移几何、batch 偏移及拒绝路径正确。Medium 空维度崩溃 → 加 `E_LOWERING` 守卫与 2 checks；Medium 4096 上限边界未测 → 加 4097 拒绝 + 4096 lower 2 checks；Low 项（channel 分支 try 未触发、设备 zero-init、大 W 行拆分未独立验证）列入限制。未使用 iceman（按用户口径）。
- **回归**（`/tmp/round38_regress2.log`，2026-12-25 05:44–05:47，EXIT=0，复核修复后最终版本）：IR 35/35（6.10 s）、lowering **243/243**（6 s）、passes 29/29（26.22 s）、compile 32/32（6 s）、guard 209/209（8 s；`ran=209 failures=0 errors=0 skipped=0`）、preflight 65/65（3 s）、robustness 40/40（25 s，`--no-write`）、QA 26/26（34.8 s）；`models/reports/p4_robustness.json` 未写脏。首轮日志 `/tmp/round38_regress.log`（复核修复前 lowering 239/239）仅作历史。
- **限制**：仅主机/离线，未真机验证；只支持固定属性 pads 的 constant-0 与 spatial-only reflect；不支持 edge、非零 constant、负 pads、动态 tensor pads、reflect batch/channel、rank!=4；空张量（N/C/H/W 任一为 0）明确拒绝；`N*H>4096` 的 channel-pad 为容量策略拒绝；输出依赖 GC `init="zero"` 零初始化；大 W 行拆分/设备 zero-init 未独立验证。无新内核、无新 ELF/plan；不改变 P2/P3 冻结项。
- **文档**：新增 `notes/xmnpu-p1-pad-general.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-pad-general.md`；工具/测试与 4 篇 notes 同步进 SDK；终版 247 tools / 278 notes.md（notes/ 281 文件）、sdk/xmnpu 1,402 文件 / 296752556 B。

## §93 P1 Softmax rank-4 NHWC 最后一轴（2026-12-25 06:05，Round 39；仅主机/离线）

- **范围**：Round 39（lead 实现；free-beam 只读复核）为 rank-4 逻辑 NHWC（`[N,H,W,C]`，物理 `[N,H,W,Cp]`）输入增加 P1 Softmax 最后一轴（`axis=3` / `axis=-1`）支持；NCHW rank-4 `axis=1`、rank-2 `axis=1`、rank-3 NLC `axis=2` 路径保持不变；NHWC 非末轴继续结构化 `E_LOWERING`。仅改 lowering、测试与文档；**未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver、未真机**。
- **实现**：`_lower_softmax`（line 1910）在 rank-4 先 `_ensure_ready`；若 `ready["nhwc"]`，校验 `axis==3`（`-1` 归一）、输出逻辑 shape 等于输入、ready 的 `N/H/W/C/Cp` 与 CP=align16(C) 一致；用 `rows=N*H*W, cols=C, cp=Cp` 调既有 `xmnpu_ops.softmax_f16`，输出 ready 设 `nhwc=True`/N/H/W/C/Cp/logical_shape，由既有 `_io_entry`/`unpack_output` 按 NHWC 解包。空张量（rows<=0 或 cols<=0）以 `E_LOWERING` “empty tensor” 明确拒绝，`rows>60000` 原行上限保留。未改 `xmnpu_ops` 内核、图编译器、guard、preflight 或 runner；docstring 与 `LOWERING_OPS["Softmax"]` 策略同步。
- **测试**：`tools/test_xmnpu_lowering.py` 243→**248/248**（新增 `softmax_r4_nhwc_accuracy` C=5、`softmax_r4_nhwc_stats`、`softmax_r4_nhwc_negaxis_accuracy` C=13，以及 `softmax_zero_rows_rejected`/`softmax_zero_cols_rejected`）。`py_compile` 通过；额外 24 组随机 N/C/H/W（C∈{1,2,5,7,13,16,17,32}，axis=3/-1）NHWC 探针全部通过；旧 `softmax_r4_nhwc_flag_rejected`（NHWC 逻辑 axis=1）继续拒绝，NCHW/rank2/rank3 旧测试保留。
- **复核**：free-beam 只读复核 PASS（Timeline task `p1-softmax-nhwc-review`；报告 `/tmp/free_eval/beam_r39/review.md`、探针 `/tmp/free_eval/beam_r39/probe_softmax.py`；未改仓库）。复核时点 lowering **246/246**；独立探针 8 个 NHWC（C=1/2/5/7/13/16/17/32，axis=3/-1）+ 3 个 NCHW + rank2/rank3 全过，max abs err ≤0.00028800964；NHWC axis=1、NCHW axis=3/-1 均结构化 `E_LOWERING`；确认 ready 元数据/shape/Cp 校验、cp 打包/清零、输出与 `_io_entry`/`unpack_output` 一致，旧路径无回归。复核 Low 项“空/零尺寸未显式拒绝、rows=0 可能除零”已加 guard 与 2 checks 修复并重测；未使用 iceman（按用户口径）。
- **回归**（`/tmp/round39_regress2.log`，2026-12-25 06:01–06:04，EXIT=0，含空张量 guard 的最终版本）：IR 35/35（5.88 s）、lowering **248/248**、passes 29/29（25.74 s）、compile 32/32、guard 209/209（ran=209 failures=0 errors=0 skipped=0）、preflight 65/65、robustness 40/40（`--no-write`）、QA 26/26。首轮日志 `/tmp/round39_regress.log`（guard 前 246 项）仅作历史。
- **限制**：仅主机/离线，未真机验证；仅 rank-4 逻辑 NHWC 的 last-axis（axis=3/-1），不支持 NHWC 上 H/W 轴的 Softmax，也不支持 NCHW axis≠1；仅既有 f16/f32 约定与 f16 内部计算；空张量明确拒绝、rows>60000 仍限；设备端 zero-init/padding 打包假设未独立验证。无新内核、无新 ELF/plan；不改变 P2/P3 冻结项。
- **文档**：新增 `notes/xmnpu-p1-softmax-nhwc.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-softmax-nhwc.md`；工具/测试与 4 篇 notes 同步进 SDK；终版 247 tools / 280 notes.md（notes/ 283 文件）、sdk/xmnpu 1,404 文件 / 296777403 B。

## §94 P4 CI 自包含主机回归 10→17 项与 ops_kernels 陈旧用例修复（2026-12-25 06:25，Round 40；仅 CI/测试/文档）

- **范围**：Round 40（lead、free-beam 只读复核）将 `.github/workflows/xmnpu-local-ci.yml` 的 self-contained 主机回归步骤由 **10 项扩为 17 项**，新增 `test_xmnpu_layout_ops.py`（30/30）、`test_xmnpu_convtranspose.py`（22/0）、`test_xmnpu_pool.py`（13）、`test_xmnpu_bcast.py`（16）、`test_xmnpu_ops_kernels.py`（8/8、21 rejection cases）、`test_xmnpu_tileir_loop.py`（15/15）、`test_xmnpu_p2_tmaloop.py`（237 checks）；修复 `tools/test_xmnpu_ops_kernels.py` 的两处陈旧断言（docstring reduce mode 补 `prod`、删除 Round 34 已支持后不再拒绝的 `mode="prod"` 用例）。仅改 CI YAML、测试与文档；未改编译器/lowering/passes/内核/guard/preflight，未触设备/ADB、无新 ELF/plan。
- **干净归档**：用 `git archive HEAD`（2039c6f）建无 artifacts/prepared/golden 的干净目录 `/tmp/xmnpu_clean_ci_r40`，仅覆盖本轮两个工作树文件后逐条执行（含引号修复后的 passes 单跑）；**17/17 命令 rc=0**（日志 `/tmp/round40_clean_ci.log`）；PyYAML `YAML_OK jobs=host-local,device-smoke`。既有 `test_xmnpu_onnx_conv.py` 的预存 ADB FAIL 提示仍出现但 rc=0；排除的候选（`test_xmnpu_tileir.py`、`reduce_anyd.py`、`memplan.py`、`onnx_int8.py` 等）依赖 artifacts/模型或存在旧断言失败，未纳入。
- **本地回归**（`/tmp/round40_regress.log`，2026-12-25 06:25–06:26，EXIT=0）：IR 35/35（6.00 s）、lowering **248/248**、passes 29/29（25.51 s）、compile 32/32、guard 209/209（ran=209 failures=0 errors=0 skipped=0，7.995 s）、preflight 65/65（3.090 s）、robustness 40/40（`--no-write`）、QA 26/26（36.9 s）；`models/reports/p4_robustness.json` 未写脏。
- **复核**：free-beam 只读复核 **PASS**（Timeline `p4-ci-expand-review`；报告 `/tmp/free_eval/beam_r40/review.md`、日志 `/tmp/free_eval/beam_r40/logs/`；未改仓库）：独立用 `git archive HEAD` + 覆盖两处改动建立无 artifacts/仅 `.gitkeep` golden 的干净归档，PyYAML OK、self-contained 17 命令、**17/17 rc=0**；`test_xmnpu_ops_kernels` 8/8 PASS + 21 rejection diagnostics（prod 修复与 xmnpu_ops/GC 一致；低优先级：`test_reduce` 未直接覆盖 prod 数值）；`test_xmnpu_p2_tmaloop` passed=237 failed=0，guard subprocess 路径自包含；依赖审计确认 17 条均不依赖 g++/adb/device/NDK 或 gitignored assets。残余风险：后续模型库/e2e/QA 步骤仍依赖未入库资产；device smoke 未验证；clean run 使用仓库 venv 而非全新 Ubuntu Python。未使用 iceman（按用户口径）。
- **限制**：仅本地 CI/YAML 配置与主机测试；GitHub Actions 远端仍未触发（无网络/授权条件），device-smoke/NDK/adb 步骤未运行；自包含步骤范围 17 项，不等于全部 `tools/test_xmnpu_*.py`；未新增设备/内核验证。
- **文档**：新增 `notes/xmnpu-p4-ci-expand.md` 与同步记录 `notes/xmnpu-p4-sdk-sync-20261225-ci-expand.md`；更新 README（自包含步骤 17 项）、`notes/xmnpu-p4-ci-passes-selfcontained.md`、acceptance 与本状态；SDK 同步终版计数见同步记录。

## §95 P4 e2e 元数据快照校准：23 模型、22 device pass + 1 历史 local fail（2026-12-25 06:55，Round 41；仅元数据/测试/文档）

- **范围**：Round 41（lead；free-beam 只读复核 PASS）校准 `models/models.json` 顶层 `e2e_summary` 与逐模型 `e2e`，使 23 模型注册表与既有证据一致；**不改编译器/lowering/passes/guard/preflight/内核/runner，未触设备/ADB，未新跑模型、未修改任何证据文件**。旧 2026-12-22 的 18 模型快照原样保留到 `e2e_summary_history_20261222`；两 int8 模型旧 `e2e` 保留到各自 `e2e_history_20261222`；P0 模型库字段、`m1_gate`、`p4_device_queue`、`phase1_status` 等历史字段未改。
- **顶层 summary**：`model_count=23`、`updated_at=2026-12-25T06:47:57+08:00`、`authority=final E2E truth...`、`status_counts={device_pass:22, local_fail:1, blocked:0, pending:0}`、`device_pass_models` 为除 `tinyyolov3` 外 22 模型；`p1d_int8_whole_graph`（2/2 bitwise_exact）与 `p4_noncnn`（host 5/5、device 5/5、单独 gate、evidence/device_results 引用）补齐；`tinyyolov3` 仍 `mode=local/status=fail`（v1 非目标）。`next_gate` 明确“不声称 v1.0 gates 完成”，P1 strict ULP/通用覆盖、P2 TileIR/codegen/TMA loop、P3 runtime/memory/fusion/perf、P4 perf/strict correctness 仍单独跟踪。
- **int8 两模型**：e2e 改为 device/pass/exact，`device_compare_match=true`、diff=0、max_abs=0.0、fail_count=0、attempts=1、retry=false、guard waived 记录、`health_boot_id_unchanged=true`、plan sha/bytes 来自 `artifacts/xmnpu/int8_full/evidence_mobile_int8_20261223_222342/result.json`（113,337,583 B，plan sha `1c4e92dd…`）与 `evidence_shuffle_int8_20261223_222102/result.json`（47,400,113 B，plan sha `81787c59…`）；输出 sha 与 expected sha 相等的校验写入条目与测试。
- **5 个 P4 非 CNN**：`mlp_tabular/attn_pool/wide_deep_rec/seq_tagging_mlp/embedding_lookup` 填入 `mode=device/status=pass/ok=true`、`suite=extended`、`precision=f16`、`tolerance={atol:0.02, rtol:0.02, basis/gate:atol_rtol, declared:true, provisional:false, strict_ulp_required:false, quantized:false}`，plan sha/bytes/nodes、local/device max_abs 与 max_ulp、`report=models/reports/p4_noncnn_matrix.json`、`device_result`、`evidence` 均对应 `artifacts/xmnpu/p4_noncnn/summary.json` 与 device_result；明确为 separate device gate、非原 15/18 主矩阵成员，strict ≤2 ULP 不声称。
- **测试**：`tools/test_xmnpu_e2e_registry.py` 新增第 4 项 `test_e2e_summary_metadata_matches_registry`（快照/history、22/1 状态划分、tinyyolov3 fail、int8 exact/guard/health/sha/bytes、非 CNN tolerance/报告/引用、p4_noncnn 与 int8 summary 块、`next_gate` 谨慎措辞），**4/4 PASS**；`--list-models` 仍 23 条且顺序一致。主机全量回归（`/tmp/round41_regress.log`，06:51–06:53，EXIT=0）：IR 35/35（5.90 s）、lowering 248/248、passes 29/29（25.80 s）、compile 32/32、guard 209/209（7.803 s）、preflight 65/65（2.984 s）、robustness 40/40（`--no-write`）、QA 26/26（35.4 s）。
- **复核**：free-beam `p4-e2e-snapshot-review` PASS（报告 `/tmp/free_eval/beam_r41/review.md`，独立审计 `/tmp/free_eval/beam_r41/audit.py` 0 errors）：核对 15 f16 保持不变、2 int8 evidence plan sha/bytes 与 result 一致、5 非 CNN plan/节点/误差与 summary 一致、引用文件存在、23 条 list-models、history 保留；未改仓库。复核后仅补 `next_gate` 谨慎措辞与非 CNN tolerance 兼容字段（说明/元数据，不改变证据或状态），随后 registry 4/4。
- **限制/残余风险**：多数 int8 与 P4 非 CNN 证据文件未纳入 git（工作区 artifacts 路径引用；`models/reports/p4_noncnn_matrix.json` 已跟踪）；`device_result_*.json` 无 compare max_abs/fail_count 直接字段，须经 summary/设备日志间接确认；`device_pass=22` 混合了 15 f16 目标 + 2 int8 + 5 extended 非 CNN，**不是 v1.0 全部 gate 完成声明**；新测试只查元数据不变量与引用，不深查所有数值；本轮无新设备/模型验证。
- **专项文档**：`notes/xmnpu-p4-e2e-snapshot.md` 与同步记录 `notes/xmnpu-p4-sdk-sync-20261225-e2e-snapshot.md`；`notes/xmnpu-v1-acceptance.md` 更新 e2e/registry 口径；README 同步条计数；SDK 同步详见同步记录。

## §96 P4 e2e 证据 JSON 入库：13 个 tracked 副本与引用/哈希一致性（2026-12-25 07:05，Round 42；仅证据拷贝/元数据/测试/文档）

- **范围**：Round 42（lead；free-beam 只读复核 PASS）把 Round 41 快照引用的小型证据 JSON 纳入 git：新增 `models/reports/e2e_evidence_20261223/` 下 **13 个文件 / 258919 B**（int8 两模型 result、非 CNN summary、5 个 evidence、5 个 device_result 的逐字节副本；源仍在 `artifacts/xmnpu/int8_full/` 与 `artifacts/xmnpu/p4_noncnn/`）。`models/models.json` 把 `e2e.report`/`e2e.evidence`/`e2e.device_result` 与 int8/P4 summary 的 evidence 字段改为 tracked 路径，新增 `*_source`/`*_sha256` 和 `e2e_summary.evidence_tracking`，`updated_at`=`2026-12-25T07:04:59+08:00`；diff +77/-28，文件 313204 B。仅改元数据/证据副本/测试/文档；**未改编译器、lowering、passes、guard/preflight、kernel、runner；未触设备/ADB、未新跑模型、未生成 ELF/plan**。
- **证据内容（只读复制）**：int8 result 保留 `plan_sha`、`compare{match=true,max_abs=0,diff_count=0}`、`attempts=1`、`retry=false`、输出/expected/run sha 与 guard/health；非 CNN summary 保留 5 模型 `device_ready/formal_ok/local` 与 plan/elf/node 统计；device_result 保留 `ok`/`ran`/`model`/`plan_sha256`/`run.compare{pass,fail_count=0}`/health 等。`wide_deep_rec` 选 18:44:49 成功结果；历史失败/短结果未入库。
- **测试**：`tools/test_xmnpu_e2e_registry.py` 新增第 5 项 `test_e2e_evidence_files_are_tracked_and_consistent`（evidence_tracking.dir；int8 report 存在/hash/plan_sha/compare/attempts/source 与 summary 同路径；非 CNN summary/evidence/device_results 哈希、来源、`model.id`、plan sha 一致、device `ok`+`ran`+compare pass/fail_count=0；所有 e2e report/evidence/device_result 属于 `models/reports/` 且存在）；`--list-models` 仍 23 条。**5/5 PASS**。
- **回归**：主机全量回归 `/tmp/round42_regress.log`（07:06–07:08，EXIT=0）：IR 35/35（5.92 s）、lowering 248/248、passes 29/29（26.66 s）、compile 32/32、guard 209/209、preflight 65/65（2.968 s）、robustness 40/40（`--no-write`）、QA 26/26（35.0 s）、registry 5/5；未跑设备测试。
- **复核**：free-beam `p4-e2e-evidence-review` **PASS**（`/tmp/free_eval/beam_r42/review.md`）：13 副本与 sources SHA-256 一致、`git archive`+overlay 干净镜像 registry 5/5、models.json 审计 0 errors；复核时点未跟踪的 13 文件必须在本地提交时 `git add`（部署阻塞项），提交后复验见 `notes/xmnpu-p4-e2e-evidence.md` §5/§7 与 git log。大 plan.xkg/device logs/ELF 仍在 artifacts；第 5 项测试未保护 `evidence_plan`/`evidence_dir` 等大资产字段。
- **文档与 SDK**：新增 `notes/xmnpu-p4-e2e-evidence.md`；更新 e2e 元数据统计、验收口径与 README；SDK 同步 1 测试 + 4 篇 notes（含同步记录）；`models/` 不进入 SDK。

## §97 P1 HardSigmoid/HardSwish 主机 lowering（2026-12-25 07:34，Round 43；仅主机/离线）

- **范围**：Round 43（lead 实现；free-beam 只读复核 PASS）在 `tools/xmnpu_lowering.py` 新增 `HardSigmoid(x)=clip(alpha*x+beta,0,1)` 与 `HardSwish(x)=x*clip(x/6+0.5,0,1)` 的 P1 图 lowering、`LOWERING_OPS` 条目、dispatch 与不支持提示；`tools/test_xmnpu_lowering.py` 新增 5 个检查（248→**253**）。**仅主机/离线**：未触设备/ADB、无新 plan/ELF、未改 importer/IR/passes/`xmnpu_ops`/内核/guard/preflight 规则或 waiver；未真机验证。
- **实现**：`_f32_activation_layout`（line 1855）支持 rank-4 逻辑 NCHW 与逻辑 NHWC、rank-3 NLC、rank-2 NC，NHWC 分支校验 `N/H/W/C/Cp/logical_shape`，空张量（`n_el<=0`）与 rank-1/5 以 `E_LOWERING` 拒绝；`_ready_after_f32_activation`（line 1918）继承 NHWC 标记；`_full_f32`（line 1930）平铺通道向量/标量；`_lower_hardsigmoid`（line 1946）把 alpha/beta 掩码为 padded channels 0，f32 affine → 单次 `dense_f32_f16` → f16 夹 [0,1]；`_lower_hardswish`（line 1981）用 3 个全长 f32 常量 + zero 缓冲做 f32 `x*clip(x/6+0.5,0,1)` → 单次 f16 输出；dispatch 在 `LeakyRelu` 后（line 4660/4663）。不新增内核或 ELF。
- **测试/复核**：`tools/test_xmnpu_lowering.py` **253/253 PASS**（新增 `hard_activations_r4_accuracy`、`hard_activations_r4_stats`、`hard_activations_in_ops_table`、`hard_activations_r3_r2_accuracy`、`hard_activations_nhwc_chain_accuracy`；覆盖默认/自定义 alpha/beta、rank-4 NCHW/NHWC、rank-3 NLC、rank-2 NC、空/非法 rank 结构化拒绝由复核探针确认）。本机附加探针（不入库）确认 C=3/5/7/17 padded channels 全 0.0，`tile_backend="tileir"` 链路误差 0.0。free-beam 只读复核 **PASS**（`/tmp/free_eval/beam_r43/review.md`、`probe_hard.py`；未使用 iceman）：253/253；24 个 rank-4 + 大用例、rank-3/rank-2、NHWC 链误差均 0.0；NHWC 链 13 节点、0 copy2d/transpose；空张量/rank-1 被拒绝、C=5 padded channels 全 0。复核的非阻断建议（NCHW 分支显式拒绝 `nhwc=True`）经核对为不可达：rank-4 已在 line 1869–1887 按 `r0.get("nhwc")` 分流，未加死分支。
- **回归**：`/tmp/round42_act_regress.log`（`OVERALL_RC=0`）：IR 35/35、lowering **253/253**、passes 29/29、compile 32/32、guard 209/209（8.281 s）、preflight 65/65（2.934 s）、robustness 40/40（`--no-write`）、QA 26/26（37.4 s）；`models/reports/p4_robustness.json` 未写脏。
- **限制**：仅主机/离线，不支持 rank-1/rank-5、tensor-form alpha/beta；HardSigmoid/HardSwish 用全长 f32 常量向量实现 f32 语义，大特征图会增大 plan 常量与内存，本轮不做 TileIR 标量广播优化或真机验证。
- **文档与 SDK**：新增 `notes/xmnpu-p1-act-ext.md`；更新 acceptance 与 README；同步 2 工具 + 4 篇 notes（含同步记录 `notes/xmnpu-p1-sdk-sync-20261225-act-ext.md`）；root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 288 notes.md**（notes/ 291 文件）、sdk/xmnpu **1,412 文件 / 296870552 B**。

## §98 P1 Pad rank-3 / rank-2 零填充 lowering（2026-12-25 07:56，Round 44；仅主机/离线；free-beam 实现 + 独立复核）

- **范围与来源**：Round 44；用户要求继续使用子代理（m22644）；free-beam 在隔离 worktree `/tmp/free_eval/beam_pad_rank`（分支 `free-beam/pad-rank`，基于 `129014d`）实现，提交 `57fd174` 仅改 `tools/xmnpu_lowering.py`（+273/−78）与 `tools/test_xmnpu_lowering.py`（+103）；lead 复核后 `git merge --ff-only`，main `129014d`→`57fd174`。**仅主机/离线**：未触设备/ADB、无新 ELF/plan、未改 importer/IR/passes/`xmnpu_ops`/内核/guard/preflight 规则或 waiver、未真机；未使用 iceman。
- **实现**：`_lower_pad`（`tools/xmnpu_lowering.py:2944`）保留 rank-4 行为；新增 rank-3 `[N,L,C]` pads 长度 6（N/L/C 起止）与 rank-2 `[N,C]` pads 长度 4（N/C 起止）的 constant zero Pad lowering；channel pad 用 copy2d（rank3 以 `Cp_out=_align(C_out)` 为行步长、`pc0` 偏移；rank2 以 `Cp/Cp_out` 为行步长）；输出 ready 元数据与 `io_layout.channel_pad` 正确；拒绝负 pad、空维、pads 形状/长度不匹配、reflect/edge、非零 constant、rank-1/5、布局不支持（结构化 E_LOWERING/诊断）。rank-3 channel pad 沿用 N≤4096 copy2d 节点上限（超限拒绝）；rank-2 或无 channel pad 无同类固定上限。`LOWERING_OPS["Pad"]` 策略字符串同步。
- **测试**：`tools/test_xmnpu_lowering.py` 253→**267**（新增 14 个检查）：rank3 N/L（[2,3,4]→[4,7,4]）、rank3 channel（[2,3,4]→[2,3,7]、Cp 元数据）、rank2 N/C（[3,4]→[5,7]）精度/形状；rank3/2 reflect（含零 pad）、负 pad、shape 不匹配、空维、N=4096 上限可展开与 N=4097 拒绝诊断；rank4 回归保持。`tools/test_xmnpu_lowering.py` → **267 passed, 0 failed**。
- **全量主机回归**：日志 `/tmp/round44_regress.log`，`OVERALL_RC=0`（07:50–07:52）：IR 35/35（6.02 s）、lowering 267/267、passes 29/29（25.13 s）、compile 32/32、guard 209/209（ran=209 failures=0 errors=0 skipped=0，8 s）、preflight 65/65（2.956 s OK）、robustness 40/40（`--no-write`）、QA 26/26（34.6 s）。
- **复核**：free-beam 自测 267/267；独立只读子代理 **beam-pad-review**（provider `dsh-opencode-go` / model `beam-contributor`，只写 `/tmp/free_eval/beam_pad_review/`）**PASS**：官方 lowering 267/267、独立探针 **39/39 PASS**（rank3 N/L、rank3 channel+N/L、rank2 无/有 channel pad、Cp 对齐过渡、N=4096 上限、错误路径、NumPy `np.pad` 对照、ready/io_layout 元数据）；报告 `/tmp/free_eval/beam_pad_review/review.md`、探针 `probe_pad.py`；未发现阻断性 correctness 问题；残余风险：reflect/edge/非零 constant 仍按 P1 口径不支持、多算子链与大 L 未专项压测。
- **限制**：仅主机/离线、未真机、无性能数据；rank-1/5、NHWC 布局、reflect/edge、非零 constant、负 pad 不支持；rank3/2 的 reflect 即使零 pad 也拒绝（rank4 零 pad reflect 走复制，语义不一致但未改 rank4）；rank3 channel pad N≤4096 上限；无 channel pad 分支未设 N 节点上限（与既有 rank4 同类）。
- **文档与 SDK**：新增 `notes/xmnpu-p1-pad-rank.md` 与同步记录 `notes/xmnpu-p1-sdk-sync-20261225-pad-rank.md`；更新本文件与 acceptance、README；同步 2 工具 + 4 篇 notes（新增 2 篇 notes）；root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 290 notes.md**（notes/ 293 文件）、sdk/xmnpu **1,414 文件 / 296903093 B**。详见 `notes/xmnpu-p1-pad-rank.md` 与同步记录。提交见 Git 历史。

## §99 Round 45（P2 TileBackend HardSwish / LeakyRelu 生成 hook，仅主机）

> 日期：2026-12-25 08:24（Asia/Shanghai）· 实现：lead · 复核：free-beam（只读，进行中）

- **目标**：P2 生成式内核后端增加 HardSwish/LeakyRelu 点式激活的可生成节点；仅当显式
  `tile_backend="tileir"`/`"auto"` 时生效，默认 legacy 路径不变。
- **实现**：`tools/xmnpu_tilegen.py` 新增 `TileBackend.lower_hardswish`（line 813）与
  `lower_leakyrelu`（line 830）：单 `tile_pointwise` 节点、HardSwish f32 compute
  `x*clip(x/6+0.5,0,1)`，LeakyRelu `max(x,0)+min(x,0)*alpha`；`tools/xmnpu_lowering.py`
  的 `_lower_hardswish`（line 1991）/`_lower_leakyrelu`（line 1830）在构造 legacy 常量/节点前
  优先调用 `self._tile_nodes(...)`，成功即 `_emit_tile_nodes` 并维护 ready/统计后返回，
  否则保持原 legacy 路径；HardSwish 复用 `_ready_after_f32_activation`（保留 NHWC/NLC/NC 元数据）。
- **语义差异**：HardSwish 与 legacy f32 链位级一致；LeakyRelu 数值相等，但 legacy 对负零输出
  `-0.0`（0x8000），TileIR max/min 得 `+0.0`（0x0000），测试只允许该零符号差异（其余位型必须相同）。
- **测试**：`tools/test_xmnpu_lowering.py` 267→**269/269**（新增 `hard_activations_tileir_parity`、
  `hard_activations_tileir_stats`；C=5 padding、±0/±6/随机值，HardSwish 位级、LeakyRelu 数值+零符号）；
  `tools/test_xmnpu_tilegen.py` 190 checks PASS；py_compile 通过。
- **全量主机回归**：`/tmp/round43_regress.log`，`OVERALL_RC=0`；IR 35/35、lowering 269/269、
  passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40（--no-write）、
  QA 26/26。
- **复核**：free-beam 只读复核 **PASS（无阻断 bug）**（报告 `/tmp/free_eval/beam_r43/review.md`，106 行）：HardSwish 65536/65536 f16 位型一致、lowering `hw_mismatch=0`；LeakyRelu 除 `+0.0` 输入的 `±0` 符号差异外位型一致；C=5→Cp=16 padded 路径通过；默认 legacy 不变（`tile_backend=None` 时 `tileir_ops=0`）；复核时点 lowering 269/269、tilegen 190/190。非阻断发现：LeakyRelu 仍只支持 rank-4 NCHW（未继承 HardSwish 的 NHWC/rank-3/rank-2 布局）、f32 dtype 未接入 lowering、stats 依赖单节点、alpha 按 f16 舍入；测试注释已按复核建议修正。
- **限制**：仅主机/离线、未真机、无新 ELF/plan、未触设备/ADB；HardSwish/LeakyRelu 生成节点
  只接入 P1 lowering 的 f16 logical 路径；HardSigmoid 未接入（padding channel 掩码语义）；
  LeakyRelu 负零差异未规避、仍仅 rank-4 NCHW（未支持 NHWC/rank-3/rank-2）；alpha 按 f16 舍入；
  未改 guard/preflight/waiver/内核字典。
- **文档与 SDK**：主笔记 `notes/xmnpu-p2-act-tileir.md`；同步记录 `notes/xmnpu-p2-sdk-sync-20261225-act-tileir.md`；更新本文件与 acceptance、README；免费模型未使用 iceman。终版 **247 tools / 292 notes.md**（notes/ 295 文件）、sdk/xmnpu **1,416 文件 / 296931399 B**。

## §100 Round 46（P2 TileBackend HardSigmoid 生成 hook，仅主机）

> 日期：2026-12-25 08:55（Asia/Shanghai）· 实现：lead · 复核：free-beam（只读，PASS）

- **目标**：为 TileBackend 增加 HardSigmoid 单节点生成 hook（f32 affine→clamp、padding channel 用 f16 0/1 mask），仅在显式 `tile_backend="tileir"`/`"auto"` 时生效，默认 legacy 路径不变。
- **实现**：`tools/xmnpu_tilegen.py` 新增 `TileBackend.lower_hardsigmoid(x, out, n, alpha=0.2, beta=0.5, mask=None, dtype="f16", compute=None)`：表达式 `min(max((alpha*x + beta) * mask_or_1, 0), 1)`，C==Cp 为单输入，C<Cp 时 mask 为前 C=1、padding=0 的 f16 向量；`tools/xmnpu_lowering.py::_lower_hardsigmoid` 在 `tile_backend` 为真时先 `_tile_nodes`，成功则 `_emit_tile_nodes` + `_ready_after_f32_activation` 并返回，否则完整回退 legacy；默认 `tile_backend=None` 时 `tileir_ops=0`，行为与 Round 43 完全一致。
- **语义边界**：f32 affine→clamp→f16 单次输出；有限值与 ±Inf 与 legacy 位级一致，NaN 仅数值等价（`equal_nan=True`），payload 位型不保证一致（lowering 全 65536 f16 位型穷举中 2044 个 NaN 输入位型不同，direct generated 位级一致）；`alpha`/`beta` 非有限时 hook 常量检查抛 `TileIRError` 并回退 legacy；mask 乘法位于 affine 之后、clamp 之前，padding channel 得 0；仅 f16 逻辑/输出路径。
- **测试**：`tools/test_xmnpu_lowering.py` 269→**273/273**（+4 checks：C=5→Cp=16 双层 HardSigmoid 位级 parity、C=5 stats、C=16 单输入 parity/stats、NHWC+rank3+rank2 parity/stats）；`tools/test_xmnpu_tilegen.py` **190/190 checks PASS**；`py_compile` 通过。
- **全量主机回归** `/tmp/round46_regress.log`（`OVERALL_RC=0`）：IR 35/35（5.92s）、lowering 273/273（5s）、passes 29/29（25.36s）、compile 32/32（6s）、guard 209/209（7.974s）、preflight 65/65（2.959s）、robustness 40/40（`--no-write`，25s）、QA 26/26（36.9s）。
- **复核**：free-beam 只读复核 **PASS（无阻断 bug）**，报告 `/tmp/free_eval/beam_r46/review.md`（未修改仓库、未触设备/ADB/NPU、未使用 iceman）：lowering 273/273、tilegen 190/190；direct generated 4/4 全 65536 f16 位型 bitwise equal；alpha/beta 非默认与 `mask=None` bitwise equal；lowering parity C=5/C=16/NHWC/rank-3/rank-2 mismatch=0；padded channel（含 NaN，`equal_nan=True`）数值一致；回退探针 backend 缺失/返回 None/抛异常时 `tileir_fallback=1`、legacy `tile_ops=4`；复核确认 mask 位置、padded 零不变量与 ready 元数据。非阻断项：stats 按 backend 调用次数计数（未来多节点需重定义）、非有限 alpha/beta 回退 legacy、mask 为 f16 0/1、空张量在布局校验处 E_LOWERING；均入主笔记。
- **限制**：仅主机/离线、未触设备/ADB、无新 ELF/plan、未真机；仅 P1 lowering f16 逻辑路径；NaN payload 位型不保证；`_materialize_vector_repeat` 预建 mask 在意外回退时会成为未用常量；未改 guard/preflight/waiver/内核字典。
- **文档与 SDK**：主笔记 `notes/xmnpu-p2-hardsigmoid-tileir.md`；同步记录 `notes/xmnpu-p2-sdk-sync-20261225-hardsigmoid.md`；更新本文件、acceptance、README；同步 3 个工具与 4 篇 notes；终版 **247 tools / 294 notes.md**（notes/ 297 文件）、sdk/xmnpu **1,418 文件 / 296961864 B**。

## §101 Round 47（P2 LeakyRelu 布局通用化，仅主机）

- **目标**：把 LeakyRelu 的布局解析从仅 rank-4 NCHW 扩到 rank-4 NHWC / rank-3 NLC / rank-2 NC，复用
  Round 45/46 已建立的 `_f32_activation_layout` 与 `_ready_after_f32_activation`；TileBackend
  `lower_leakyrelu` hook（Round 45）与 legacy 四算子路径均支持；默认 `tile_backend=None` 行为不变。
- **实现**：`tools/xmnpu_lowering.py::_lower_leakyrelu` 改用
  `_f32_activation_layout(node, "LeakyRelu")`，成功分支统一调用
  `_ready_after_f32_activation(out, out_shape, N, H, W, C, Cp, rank, L, nhwc, out_buf)`；TileBackend
  调用与 legacy 四算子（`tile_max/min/mul/add_f16`）逻辑不变；`LOWERING_OPS["LeakyRelu"]` strategy
  文案更新。未改 `tools/xmnpu_tilegen.py`、importer、guard/preflight/内核表。
- **语义边界**：alpha 按 f16 舍入；legacy 与 TileIR 数值一致，唯一允许差异为输入 `+0.0` 时
  legacy `-0.0` 与 TileIR `+0.0` 的零符号（min/max 对零的符号语义）；NaN/±Inf 传播一致；alpha 非有限
  在 importer 阶段 `E_ATTR_VALUE` 拒绝；空张量由布局 helper 结构化拒绝（`E_LOWERING`）；f32 输出未接入。
- **测试**：`tools/test_xmnpu_lowering.py` 273→**275/275 PASS**（+2 checks：NHWC 链/rank-3/rank-2 的
  legacy-tileir parity 与 NumPy accuracy；仅允许 ±0 符号差异）；`tools/test_xmnpu_tilegen.py`
  **190 checks PASS**；`py_compile` 通过。
- **全量主机回归** `/tmp/round47_regress.log`（job `bash-a2535654898e4e8f`，`OVERALL_RC=0`）：
  IR 35/35（5.86s）、lowering 275/275（5s）、passes 29/29（24.85s）、compile 32/32（6s）、
  guard 209/209（7.954s）、preflight 65/65（3.041s）、robustness 40/40（`--no-write`，26s）、
  QA 26/26（37.8s）。
- **复核**：free-beam 只读复核 **PASS（无阻断 bug）**，报告 `/tmp/free_eval/beam_r47/review.md`
  （未改仓库、未触设备/ADB/NPU、未使用 iceman）：lowering 275/275、tilegen 190/190；
  direct generated 全 65536 f16 位型 bitwise equal（alpha=0.2/0.0/-0.3/1000.0）；NCHW/NHWC/rank3/rank2
  parity 通过；fallback（None/返回 None/抛异常）legacy 完整且 `legacy_tile_ops=4`；空张量 6 种空 shape
  均 `E_LOWERING`；alpha=inf 在 importer 阶段 `E_ATTR_VALUE`。非阻断：±0 符号差异、alpha 按 f16 舍入、
  f32 输出未接入、stats 按 backend 调用计数、仅主机离线。
- **限制**：仅主机/离线、未触设备/ADB、无新 ELF/plan、未真机；仅 P1 lowering f16 逻辑路径；
  legacy/TileIR 对 `+0.0` 输入的零符号可能不同，不能声称全位型逐位一致；未做全部 shape/alpha 穷举；
  未改 guard/preflight/waiver/内核字典。
- **文档与 SDK**：主笔记 `notes/xmnpu-p2-leakyrelu-layouts.md`；同步记录
  `notes/xmnpu-p2-sdk-sync-20261225-leakyrelu-layouts.md`；更新本文件、acceptance、README；同步
  2 个工具与 4 篇 notes；终版 **247 tools / 296 notes.md**（notes/ 299 文件）、sdk/xmnpu
  **1,420 文件 / 296985710 B**。

## §102 Round 48（P4 CI 自包含主机回归 17→21 项，仅 CI/文档）

- **范围**：Round 48（lead，free-beam 只读复核 **PASS**）在 `.github/workflows/xmnpu-local-ci.yml` 的
  self-contained 步骤追加 4 个纯主机测试：`test_xmnpu_phase.py`、`test_xmnpu_kgraph_runner_cli.py`、
  `test_xmnpu_p3_queue.py`、`test_xmnpu_p4_queue.py`；自包含主机回归 **17→21 项**。仅改 CI YAML 与文档，
  未改编译器/lowering/passes/内核/guard/preflight、未触设备/ADB/NPU、无新 ELF/plan。工作流仅根仓库维护，不入 SDK。
- **选择依据**：在 `git archive HEAD`（da5cea2）+ 覆盖 workflow 的无资产/prepared/golden 干净归档中预探测，
  这 4 个测试通过；排除 `model_lib`、`fp8_decode`、`int8_qdq`、guard v5 registry 等依赖 models/golden 或 artifacts 的候选。
- **新增测试结果**：phase `RESULT 37/37`；kgraph_runner_cli `19/19 PASS`；p3_queue `OK`（19 tests）；p4_queue `OK`（13 tests）。
- **干净归档**（`/tmp/round46_clean_ci.log`，job `bash-5602ffcf4b344c8c`）：21/21 命令 `rc=0`、`OVERALL_RC=0`；
  PyYAML 解析 OK（jobs=host-local,device-smoke、self_contained_commands=21）。
- **主仓全量主机回归**（`/tmp/round46_regress.log`，job `bash-1665d58a13db4b0a`，`OVERALL_RC=0`）：
  IR 35/35（5.93s）、lowering 275/275、passes 29/29（23.96s）、compile 32/32、guard 209/209（7.770s）、
  preflight 65/65（2.963s）、robustness 40/40（`--no-write`）、QA 26/26（34.5s）。
- **复核**：free-beam 只读复核 **PASS**（Timeline `p4-ci-more-review`，报告 `/tmp/free_eval/beam_r46/review.md`；
  未修改仓库、未触设备/ADB/NPU）：HEAD `da5cea2bc7241ee0a25d116c2d498de39e282c03` + 覆盖 workflow 干净归档，
  PyYAML OK（jobs=host-local,device-smoke、self_contained_commands=21），21/21 命令 `rc=0`；
  phase 37/37、kgraph_runner_cli 19/19、p3_queue 19 tests OK、p4_queue 13 tests OK；依赖审计确认无 NDK/设备
  默认依赖（kgraph_runner_cli 为宿主 C++ CLI 测试，需要 `g++`，GitHub Ubuntu runner 自带且本地环境也有；
  phase 默认 local 不启用 `--verify`）；
  workflow/笔记/toolchain/README 文档一致。残余风险：未触发远端 GitHub Actions、21 项仍非全部测试、
  clean run 使用仓库 venv 而非全新 Ubuntu runner、无新编译器/内核/ELF/真机证据。
- **限制**：仅本地 CI/文档，不触发 GitHub Actions 远端；21 项仍非全部测试（完整 e2e/device-smoke 依赖
  artifacts/设备/NDK）；干净归档使用仓库 venv Python，而非全新 Ubuntu runner；无新增真机/内核证据。
- **文档**：新增 `notes/xmnpu-p4-ci-more.md`；更新本文件、`notes/xmnpu-v1-acceptance.md`、`README.md` 与 SDK。

## §103 Round 49（P1 Neg/Abs 布局扩展集成、仅主机/文档/SDK）

- **范围**：集成 `free-beam/negabs-layout`（tip `025b9e2`，含 `4d2abe8` + 小修）到 `free-beam/integrate-negabs`
  （基线 `900f102`），fast-forward 合并；仅改动 3 个功能文件：`tools/xmnpu_lowering.py`、
  `tools/test_xmnpu_lowering.py`、`notes/xmnpu-p1-negabs-layouts.md`。主仓 HEAD 核对 `900f102`、clean，
  合并后主仓未被改动；worktree 本地状态（`models/golden/.gitkeep`、regress.log）未带入提交。
- **实现**：`tools/xmnpu_lowering.py::_lower_neg_abs` 改用 `_f32_activation_layout` /
  `_ready_after_f32_activation` 做布局解析与 ready 元数据，支持 rank-4 NHWC（ready.nhwc=True）并正确
  传播 nhwc、N/H/W/C/Cp；rank-4 NCHW、rank-3 NLC、rank-2 NC 行为保持；空张量（n_el<=0）结构化拒绝
  （E_LOWERING）；f16 语义 Neg=x*-1、Abs=max(x,-x)+0（canonical +0）；binary TileBackend hook / legacy
  回退保持；`LOWERING_OPS` 中 Neg/Abs strategy 文案补充布局与 hook 信息。
- **测试**：`tools/test_xmnpu_lowering.py` 275→**280/280 PASS**（新增 negabs_tileir_layouts_parity/accuracy、
  nan/zero、empty rejection、NCHW 回归）；`tools/test_xmnpu_tilegen.py` **190/190 PASS**；py_compile 通过。
- **全量主机回归** `/tmp/free_eval/lead_integrate_negabs/`（`OVERALL_RC=0`）：IR 35/35（7.52s）、
  lowering 280/280（~10s）、passes 29/29（28.02s）、compile 32/32（~15s）、guard 209/209（8.182s）、
  preflight 65/65（3.303s）、robustness 40/40（~31s）、QA 26/26（44.7s）。
- **lead 核对**：功能已独立核对（lowering 280/0、tilegen 190 PASS）；本集成 worktree 仅主机离线验证，
  未触设备/ADB/NPU，无新 ELF/plan，未改 guard/preflight 规则或 waiver。
- **限制**：仅主机/离线；NHWC 路径依赖上游 Transpose/ready 元数据正确；未扩展新算子或渲染逻辑；
  f16 位级一致（Neg/Abs 无零符号差异）；未真机；未改 guard/preflight/waiver/内核字典。
- **文档与 SDK**：主笔记 `notes/xmnpu-p1-negabs-layouts.md`（补 lead 核对/集成/全回归/限制/分支来源）；
  同步记录 `notes/xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`；更新本文件 §103、acceptance、README；
  同步 2 个工具与 4 篇 notes；终版 **247 tools / 300 notes.md**（notes/ 303 文件）、sdk/xmnpu
  **1,424 文件**（字节以最终求和为准）。

## §104 Round 50（P1 Relu/Clip 布局扩展集成、仅主机/文档/SDK）

- **范围**：集成 `free-beam/reluclip-layout`（tip `6c6dd21`，含 `d3616c2` + 清理）到 `free-beam/integrate-reluclip`
  （基线主仓 HEAD `6188178`，含 Round 49 Neg/Abs）；合并时 `tools/xmnpu_lowering.py` 自动合并，
  `tools/test_xmnpu_lowering.py` 冲突最小 hunk 解决，同时保留 Neg/Abs 与 Relu/Clip 能力/测试。
  仅改动功能文件 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`、`notes/xmnpu-p1-reluclip-layouts.md`
  （分支）+ 本轮文档/SDK 同步。
- **实现**：`tools/xmnpu_lowering.py::_lower_relu` / `_lower_clip` 复用 `_f32_activation_layout` /
  `_ready_after_f32_activation`，扩展 rank-4 NHWC、rank-3 NLC、rank-2 NC；Clip 零拷贝（both bounds None），
  输入式界限 (`has_min`/`has_max`) 与移位 max-only 输入；空张量结构化 `E_LOWERING`；f16 计算链与
  TileBackend `relu`/`clip` hook 保持；`LOWERING_OPS` 文案更新。
- **测试**：`tools/test_xmnpu_lowering.py` 286→**291/291 PASS**（Neg/Abs 5 + Relu/Clip 11，无漏/重）；
  `tools/test_xmnpu_tilegen.py` **190/190 PASS**；py_compile 通过。
- **全量主机回归** `/tmp/free_eval/lead_integrate_reluclip/regress.log`（`OVERALL_RC=0`）：IR 35/35（8.49s）、
  lowering 291/291、passes 29/29（31.78s）、compile 32/32、guard 209/209、preflight 65/65（3.114s）、
  robustness 40/40、QA 26/26（37.8s）、tilegen 190/190。
- **lead 核对**：branch lowering 286/0、tilegen 190；集成后 lowering 291/0；free-beam 只读复核
  **PASS（无阻断 bug）**，未修改仓库、未触设备/ADB/NPU、未使用 iceman。
- **限制**：仅主机/离线；Relu/Clip 仍为 f16 计算链，无 f32 激活转换；TileIR hook 依赖 stock ELF 资产；
  未真机；未改 guard/preflight 规则或 waiver；未触设备/ADB/NPU。
- **文档与 SDK**：主笔记 `notes/xmnpu-p1-reluclip-layouts.md`（补 lead 核对/集成/全回归/限制/分支来源）；
  同步记录 `notes/xmnpu-p1-sdk-sync-20261225-reluclip-layouts.md`；更新本文件 §104、acceptance、README；
  同步受影响文件到 `sdk/xmnpu`；root/SDK 共享文件 SHA-256 一致；终版 **247 tools / 302 notes.md**
  （notes/ 305 文件）、sdk/xmnpu **1,426 文件**（字节以最终求和为准）。

### §104 Erratum（2026-12-25，QA 证据更正与 harness 退出码）

- Round 50 集成报告引用 `/tmp/free_eval/lead_integrate_reluclip/regress.log` 的 QA 段原记 26/26；
  实际该日志 QA 为 17/26（worktree 未链接未跟踪资产，9 项因缺资产失败），
  且 `artifacts/xmnpu/qa/run_local_tests.py` 在 FAILS 非空时仍退出 0，导致误判。
- lead 在主仓 HEAD `175af9c`（资产齐备）独立复跑得到 **26/26**
  （日志 `/tmp/free_eval/lead_qa_main_175af9c.log`）。
- 修复 `artifacts/xmnpu/qa/run_local_tests.py`：FAILS 非空或 0 个测试时非零退出（最小 hunk）；
  CI 已有 `set -e` 语义，无需额外改动。
- 不篡改旧 regress.log；仅修正文档/证据口径。主机/离线，未触设备/ADB/NPU。

## §105 Round 52（P2 静态 N 行 TMA 离线生成器集成，仅主机/离线/文档/SDK）

- **范围**：集成 `free-beam/loop8-staticn`（commits `dd93fdf` + `bf27354`）到 `free-beam/integrate-staticn`
  （基线主仓 HEAD `64b5d5e`）；cherry-pick 原样带入，无内容改动。新增 3 文件：
  `tools/xmnpu_p2_staticn_variants.py`、`tools/test_xmnpu_p2_staticn_variants.py`、
  `notes/xmnpu-p2-staticn-variants.md`。不改 guard/生产内核/运行时。
- **实现**：`build_staticn_words(n)` 为 N=1..8 生成无运行时计数、无回边、无 d44 改动、无 B box8/AB2b、
  无新描述符 ABI 的静态 N 行 TMA kernel；N=8 直接复用 V5 static8 产物（ELF/plan/words 字节一致，
  SHA `61bfad37…`）；N<8 保留 static8 前 N 个 a00/a20 行组，裁剪 rows N..7，尾部 padding 到 16 词；
  `build_staticn_elf`/`gen_plan` 生成 kernel/module 名含 N 的 ELF/plan；CPU 参考 `x+1.0f` 仅比较 N 行。
- **测试**：`tools/test_xmnpu_p2_staticn_variants.py` **105/0**（py_compile 通过；含 N=8 与 static8 字节一致、
  每 N SHA/词数/缓冲区、负例、生产 guard strict 对 N=8 PASS）。
- **全量主机回归** `/tmp/free_eval/lead_integrate_staticn/regress.log`（`OVERALL_RC=0`）：IR 35/35（6.43s）、
  lowering 291/291、passes 29/29（27.10s）、compile 32/32、guard 209/209、preflight 65/65（3.121s）、
  robustness 40/40、convtranspose 22/0、staticn 105/0、tilegen 190/0、QA 26/26（38.0s，exit 0）。
- **lead 核对**：free-beam 只读复核 PASS（未使用 iceman）；未修改仓库、未触设备/ADB/NPU。
- **限制**：N<8 变体仅离线/实验：`offline_only=true`、`device_allowed=false`、不注册 guard、不上机；
  生产 guard strict 对 N=1 实测 FAIL 11 errors（2×`ISA_CTRL_UNVERIFIED`、9×`ISA_SYNC_UNVERIFIED`）；
  N=8 与 static8 字节一致，guard strict PASS 但依赖 SHA waiver（waived=18；`--no-waiver` FAIL 18）；
  N<8 保留 static8 的 `f00=0x1700c`/`f10=0x100c`，TMA box 行数与 plan 几何 N 的语义未证，可能仍按 8 行访问；
  不得注册/上机。未触设备/ADB/NPU/系统分区；无新 ELF/plan 入库；未改 guard/preflight 规则或 waiver；
  未提交临时产物/大二进制。
- **文档与 SDK**：更新主笔记 `notes/xmnpu-p2-staticn-variants.md`（测试计数 105、Round 52 集成）；
  新增同步记录 `notes/xmnpu-p2-sdk-sync-20261225-staticn.md`；更新本文件 §105、acceptance、README；
  同步 3 文件到 `sdk/xmnpu`；root/SDK 共享文件 SHA-256 一致；终版 249 tools / 304 notes.md
  （notes/ 307 文件）、sdk/xmnpu 1,431 文件（字节以最终求和为准）。

## §106 Round 53（P1 int8 per-tensor QDQ 严格 DD 生产切换，主机/离线/文档/SDK）

- **范围**：集成 `free-beam/int8-quantdd-prod`（commits `e8bad25` + `aa8bebb`）到 `free-beam/integrate-int8`
  （基线主仓 HEAD `1ce40c8`）；cherry-pick 原样带入，无内容改动。新增/更新 9 个文件：
  `tools/xmnpu_onnx_int8.py`、`tools/xmnpu_graph_compiler.py`、`tools/xmnpu_int8_quant_dd.py`、
  `tools/xmnpu_guard.py`、`tools/xmnpu_kgraph_bundle.py`、`tools/xmnpu_e2e_model.py`、
  `tools/test_xmnpu_int8_quant_dd.py`、`tools/test_xmnpu_int8_graph_compile.py`、
  `notes/xmnpu-p1-int8-quantdd-prod.md`。不新增 ELF，不修改现有内核字节，仅注册已有
  `int8_quant_dd.elf` alias 与 SHA `35ad9ba5…`。
- **实现**：`lower_native_qdq` quant 分支默认切换为严格 DD 内核 `int8_quant_dd.elf`（u8）：
  新增 `quant_dd_u8` 原生节点 + 复制 zp 行缓冲 + 密集→紧凑 `copy2d` 裁剪；dequant 保持原语义。
  保留近似路径，可通过 `use_dd=False` / `approx=True` / `strict_dd=False` /
  `quant_mode="approx"` 显式开启（A/B）。图编译器新增 `quant_dd_u8` 主机编译分支
  （x/zp/y TMA、`n_blocks` dispatch、`ih/il` 内联、`traversal=0`、`shared=0x20000`）与解释器分支
  （调用 `xmnpu_int8_quant_dd.simulate_quant`，严格 DD）；`make_gc_node` 修正半提供逻辑；
  `inv2` 对 `scale=0/inf/nan` 做 IEEE 边界处理不抛异常。
- **测试**：`tools/test_xmnpu_int8_quant_dd.py` PASS（ELF SHA、recipe/sim/gold 逐位、19 个真实节点
  1,120,576 元素 0 mismatch、反例、压力测试、`make_gc_node` half-provided）；
  `tools/test_xmnpu_int8_qdq.py` 6/6；`tools/test_xmnpu_int8_graph_compile.py` 14/14；
  guard 209/209；preflight 65/65。
- **全量主机回归** `/tmp/free_eval/integration_int8/regress.log`（`OVERALL_RC=0`）：IR 35/35（5.94s）、
  lowering 291/291、passes 29/29（24.79s）、compile 32/32、guard 209/209、preflight 65/65（3.177s）、
  robustness 40/40、staticn 105/0、QA 26/26（38.0s，exit 0）；int8_quant_dd / int8_qdq / int8_graph_compile 全绿。
- **lead 核对**：free-beam 只读复核 PASS（未使用 iceman）；未修改仓库、未触设备/ADB/NPU。
- **限制**：仅主机侧离线验证，未触设备/ADB/NPU；真机验收仍待后续，不得声称 device proven。
  `build_slice`（`tools/xmnpu_int8_qdq.py`）仍走近似 `quant.elf` 路径，未切换严格 DD；
  i8/f16 仍走原路径；`scale=0/-0` 等退化输入按 IEEE/内核 clamp 路径给出确定结果，不保证与
  `gold_quant` 数学语义一致（scale=0 本即非法）；未新增 ELF，未修改现有内核字节。
- **文档与 SDK**：更新主笔记 `notes/xmnpu-p1-int8-quantdd-prod.md`（测试计数 13→14）；
  新增同步记录 `notes/xmnpu-p1-sdk-sync-20261225-int8-quantdd.md`；更新本文件 §106、acceptance、README；
  同步 9 文件到 `sdk/xmnpu`；root/SDK 共享文件 SHA-256 一致；终版计数见同步记录。

## §107 Round 54（P3 memplan slack-read opt-in，主机/离线/文档/SDK）

- **范围**：集成 `free-beam/mem-slack`（commits `3b6e286` + `0983187`）到 `free-beam/integrate-mem`
  （基线主仓 HEAD `9be1d8c`）；cherry-pick 原样带入，无内容改动。更新 4 个文件：
  `tools/xmnpu_memplan.py`、`tools/xmnpu_compile.py`、`tools/test_xmnpu_memplan.py`、
  `notes/xmnpu-p3-memplan-slack-reads.md`。不新增 ELF/内核字节；不改默认 memplan 行为。
- **实现**：P3 `--memplan/--memplan-regions` 写覆盖证明默认 fail-closed。新增 **opt-in** slack-read 证明：
  仅对满足严格前提的 gather 输出缓冲（kind eligible、单 writer `[0,W)`、writer nid == producer nid、
  producer kernel `gather*...TmaSt`、`size-W == 4096`、所有 reader geometry known、read 裁剪到 `[0,W)`），
  把尾部读取视为非语义 slack，允许进入 arena 复用。M1 修复 unknown/full-view reader 不再误判；M2 移除
  overlap/gap 掩盖；M3 暴露 `plan_memory(..., slack_reads=False)`、`compile_model(..., memplan_slack_reads=False)`、
  CLI `--memplan-slack-reads`（隐含 memplan）及 `xmnpu_memplan.py --memplan-slack-reads`，stats 暴露。
  默认值保持 False，输出与现有 memplan 完全一致。
- **证据（本地 E2E，仅主机）**：
  - mnist：unproven 20 → 7（+13 gather 缓冲），E2E `status=pass`，`max_abs=0.005829215049743652`，
    `max_ulp=10`，`fail_count=0`，与 base/regions 的误差一致。
  - mobilenetv2：unproven 144 → 95（`no_writer` 13 不变，`region_uncovered` 131 → 82）；
    proven 2176 → 2225；E2E `status=pass`，`max_abs=0.04232311248779297`，`max_ulp=14718.0`，
    `fail_count=0`，与 regions baseline 一致。
- **测试**：`tools/test_xmnpu_memplan.py` **40/40**；新增 gather 默认 unproven/opt-in proven、尾部不足、
  非 gather、多 writer、unknown/full-view reader、self read-write、默认 vs opt-in、compile/CLI 开关与 stats 暴露。
- **全量主机回归** `/tmp/free_eval/lead_integrate_mem/regress.log`（`OVERALL_RC=0`）：memplan 40/40、
  compile 32/32、IR 35/35（5.99s）、lowering 291/291、passes 29/29（25.76s）、guard 209/209（7.901s）、
  preflight 65/65（3.028s）、robustness 40/40、int8_quant_dd PASS、int8_qdq 6/6、
  int8_graph_compile 14/14、QA 26/26（35.6s）。
- **lead 核对**：free-beam 只读复核 PASS（未使用 iceman）；未修改仓库、未触设备/ADB/NPU。
- **限制**：仅主机/离线；设备 md5/性能未验证，不得声称 device proven。GC 的 +4096 假设若改动，equality 条件必须同步收紧；
  gather 输出尾部未来若被解释为语义数据，放行会破坏正确性，因此仅 gather 输出、单 writer 放行。
  其他模型收益尚未系统量化；不新增 ELF/plan 入库、不改 guard/preflight 规则或 waiver。
- **文档与 SDK**：更新主笔记 `notes/xmnpu-p3-memplan-slack-reads.md`；新增同步记录
  `notes/xmnpu-p3-sdk-sync-20261225-memplan-slack.md`；更新本文件 §107、acceptance、README；
  同步 4 文件到 `sdk/xmnpu`；root/SDK 共享文件 SHA-256 一致；终版计数见同步记录。

## §108 Round 55（P1 ConvTranspose 一般 stride / output_padding 主机 lowering，主机/离线/文档/SDK）

- **范围**：集成 `free-beam/ct-stride`（commits `519fcbe` + `3335f95`）到 `free-beam/integrate-ct`
  （基线主仓 HEAD `7196270`）；cherry-pick 两提交，解冲突并保留 Round 53/54 的 int8/memplan 改动；
  无 merge commit 分叉。更新 3 个文件：`tools/xmnpu_lowering.py`、`tools/test_xmnpu_convtranspose.py`、
  `notes/xmnpu-p1-convtranspose-stride.md`。不新增 ELF/plan，不修改 guard/preflight 规则或 waiver。
- **实现**：ConvTranspose 不再只接受 `stride=(1,1)`、`output_padding=(0,0)`：
  校验 stride 为两个 >=1 整数；校验 `0 <= output_padding[i] < max(stride,dilation)`；
  等效 Conv padding 计算加入 output_padding；strided transpose 通过在输入行列间插入 `stride-1` 个零
  （先垂直、再水平）生成上采样输入，再按 stride=1 等效 Conv 执行；权重翻转/分组映射不变；
  `LOWERING_OPS` 与 hint 文案更新为 general stride/output_padding。
- **ONNX spec vs ORT 1.32**：保持 ONNX 上界 `0 <= output_padding[i] < max(stride,dilation)`；
  ORT 1.32 在 `output_padding >= stride` 且 `dilation > stride` 时可能额外拒绝（Col2Im 一致性），
  本仓库用例 `ct_outpad_dil_stride1` 故意覆盖该差异并使用 NumPy 参考。
- **测试**：`tools/test_xmnpu_convtranspose.py` 32/32；`tools/test_xmnpu_lowering.py` 291/291；
  IR 35/35；passes 29/29；compile 32/32；guard 209/209；preflight 65/65；robustness 40/40；
  memplan 40/40；int8_quant_dd PASS、int8_qdq 6/6、int8_graph_compile 14/14；tilegen 190/0；QA 26/26。
- **lead 核对**：free-beam 只读复核待/已按 Round 55 任务执行；未使用 iceman；未触设备/ADB/NPU。
- **限制**：仅主机/离线，未真机验证；仍仅 rank-4 NCHW、N=1、常量权重/偏置；rank-3/5、N>1、
  动态权重继续拒绝；strided transpose 物化上采样激活，当前无内存上限，大 stride/大特征图可能耗尽内存/TMA；
  ONNX auto_pad 仍由 importer 解析，直接 IR 要求 auto_pad=NOTSET；等效 Conv pads 任一侧 <0 仍拒绝；
  主机 f16 对照容差沿用 2e-2；不得声称 device proven。未新增 ELF/plan，未改 guard/preflight 规则或 waiver。
- **文档与 SDK**：更新主笔记 `notes/xmnpu-p1-convtranspose-stride.md`（计数/限制校准）；
  新增同步记录 `notes/xmnpu-p1-sdk-sync-20261225-convtranspose-stride.md`；更新本文件 §108、acceptance、README；
  同步 3 个文件到 `sdk/xmnpu`；root/SDK 共享文件 SHA-256 一致；终版计数见同步记录。

## §109 Round 56（P3 async Phase A.1–A.4 host-only 增量，主机/离线/文档/SDK）

- **范围**：集成 `free-beam/async-survey`（commits `51ebdbd`、`d5ad192`、`c9636a9`、`984d1e5`）到
  `free-beam/integrate-async`（基线主仓 HEAD `fba53e2`）；按序 cherry-pick 四提交，保留 Round 53–55
  改动；无 merge 分叉。新增 8 个文件：`tools/xmnpu_runner_preflight.py`、`tools/test_xmnpu_runner_preflight.py`、
  `tools/xmnpu_frame_manifest.py`、`tools/test_xmnpu_frame_manifest.py`、`tools/xmnpu_io_cache_plan.py`、
  `tools/test_xmnpu_io_cache_plan.py`、`tools/test_xmnpu_kgraph_runner_lifecycle.py`、
  `notes/xmnpu-p3-async-survey.md`。不修改 runner guard/默认行为/设备路径/ELF/plan。
- **内容**：Phase A.1 runner preflight（host-only，预算/句柄/复用模式检查）；
  Phase A.2 帧 manifest + seeded 输入校验；Phase A.3 IO cache plan + 安全 tar 提取；
  Phase A.4 runner 生命周期 host mock 测试（4 项）。这些是主机侧工具/测试增量，
  **不代表已实现常驻 runner、权重常驻、双缓冲或零拷贝，也不代表设备性能**。
- **测试**：runner_preflight 14 PASS、frame_manifest 13 PASS、io_cache_plan 17 PASS、
  kgraph_runner_lifecycle 4/4、kgraph_runner_cli 19/19；
  IR 35/35、lowering 291/291、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、
  robustness 40/40、memplan 40/40、int8_quant_dd PASS、int8_qdq 6/6、int8_graph_compile 14/14、
  tilegen 190/0、QA 26/26。
- **lead 核对**：free-beam 只读复核待/已按 Round 56 任务执行；未使用 iceman；未触设备/ADB/NPU。
- **限制**：仅主机/离线；未触设备/ADB/NPU；不得写 device proven。未实现常驻 runner/权重常驻/双缓冲/零拷贝；
  未新增 ELF/plan；未改 guard/preflight 规则或 waiver；未改默认 memplan/runner 行为。
- **文档与 SDK**：更新主笔记 `notes/xmnpu-p3-async-survey.md`；新增同步记录
  `notes/xmnpu-p3-sdk-sync-20261225-async-survey.md`；更新本文件 §109、acceptance、README；
  同步 8 个文件到 `sdk/xmnpu`；root/SDK 共享文件 SHA-256 一致；终版计数见同步记录。

## §110 Round 57（P1 ONNX 前端 v2：LayerNormalization importer 分解，主机/离线/文档/SDK）

- 范围（`ice/integrate-frontend`，基线 `6778e1b`）：按序 cherry-pick `free-beam/frontend-v2 @ e7dff22`
  的 4 个提交 `d5c028c`（差距调查）、`b924ae8`（LayerNorm 分解）、`a0ad874`（stash_type=1/stage1 f32/cast-back 修正）、
  `e7dff22`（测试 + f16/f32 dtype 收紧 + 笔记）；无冲突、无 merge 分叉。
- 代码：`tools/xmnpu_onnx_importer.py` 新增 `LayerNormalization` importer 分解（axis/epsilon/stash_type 校验，
  仅单输出 Y；Scale 必填、Bias 可选；分解为 ReduceMean/Sub/Mul/Add/Sqrt/Div + 可选 Mul/Add；常量 eps/one 注入；
  常量 fold 路径按 numpy 参考）。`tools/test_xmnpu_ir.py` 新增 LayerNorm 语义/诊断/边界测试（36/36）。
- 事实口径（必须如实）：LayerNormalization 仅 importer 分解与常量折叠（f16/f32；stash_type 默认/仅 1；
  Scale 必填；f64 拒绝）。标准 LayerNorm 在 P1 lowering 仍**不可**端到端 interpret：
  ReduceMean 通道轴、elementwise 非恒定广播、Cast f32 alias 均会在 lowering 返回 `E_LOWERING`（测试已覆盖）。
- 证据（主机，`/tmp/free_eval/lead_integrate_frontend/regress.log`）：IR 36/36、lowering 291/291、passes 29/29、
  compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、memplan 40/40、int8_quant_dd PASS、
  int8_qdq 6/6、int8_graph_compile 14/14、runner_preflight 14、frame_manifest 13、io_cache_plan 17、
  kgraph_runner_lifecycle 4/4、kgraph_runner_cli 19/19、tilegen 190/0、QA 26/26。
- 限制：仅主机/离线；未触设备/ADB/NPU；不得写 device proven。未新增 ELF/plan；未改 lowering/guard 阈值/
  默认行为/设备路径；未改默认 memplan/runner 行为。Mean/InvStdDev 多输出、stash_type!=1、f64、动态 shape 仍拒绝。

## §111 Round 58（P3 QDQ/Conv 保守融合原型，主机/离线/文档/SDK）

- 范围（`ice/integrate-fusion`，基线 `ab7000b`）：按序 cherry-pick `free-beam/fusion-impl`
  的 4 个提交 `6e0b614`（融合/布局差距调查）、`9cb5917`（P0 QDQ/Conv 设计记录）、`ae315f6`（qdq_conv 原型）、
  `ebcba0e`（保守门控/边界检查/测试/笔记修正）；无 merge 分叉。
- 代码：`tools/xmnpu_passes.py` 新增 opt-in `qdq_conv` pass（不在 `DEFAULT_PASSES`）；仅匹配
  `QuantizeLinear(x)->DequantizeLinear(x)->Conv(f32)->QuantizeLinear(y)->DequantizeLinear(y)` 且满足保守门控
  （对称 zp=0、标量正有限 f32 x/y scale、x 类型 i8/u8、f32 NCHW N==1、const f16/f32 权重、group=1、
  stride/dilation=1、对称 pad、有限 bias、单消费者/无别名/非图输入输出中间值等）后改写为
  `QuantizeLinear(x)->QLinearConv->DequantizeLinear(y)`。per-channel 对称 int8 权重量化为**近似**（非逐位）；
  仅当最坏误差界 `max(bound) <= 0.5*ys` 时应用。`tools/test_xmnpu_passes.py` 新增 6 个用例（35/35）。
- 证据（主机，`TMPDIR=/vol1/1000/DeepSeek 工作区/小米Pad项目/.tmp_r58_ice`）：passes 35/35、IR 36/36、
  lowering 291/291、compile 32/32、guard 209/209、preflight 65/65、runner_preflight 14 PASS、QA 26/26；
  int8 防回归：qdq 6/6、qadd 6/6、qgap 5/5、qmm 5/5、graph_compile 14/14、quant_dd PASS。
- 限制：**默认关闭**（opt-in）；仅特定图模式；近似/非逐位；**未触设备/ADB/NPU，不得写 device proven**。
  未新增 ELF/plan；未改 guard/preflight/quantization policy；未改默认 pipeline；失败/不匹配时 skip 不改图。

## §112 Round 59（2026-12-25）：ULP Phase 1 主机仿真 + Conv 支持矩阵/诊断 + Scatter 调研集成（仅主机/离线）

- **集成范围（6 个源提交无冲突 cherry-pick；未改生产 lowering/默认行为/guard/阈值）**：
  - `free-beam/ulp-fix`：`666dfd5`（ULP 累加器模型）、`692fec3`（设计笔记）、`68507bc`（MobileNet-like block 仿真）；
    新增 `tools/xmnpu_ulp_accum_sim.py`、`tools/xmnpu_ulp_phase1_mobilenet.py`、两测试、`notes/xmnpu-p4-ulp-fix.md`。
  - `free-beam/conv-general`：`90ab4e8`（conv 通用支持矩阵）、`c996181`（诊断测试）；仅 notes+tests，无生产代码。
  - `ice/p1-scatter-survey`：`db682d6`（`notes/xmnpu-p1-scatter-survey.md`，调研笔记，无生产代码）。
  - **未集成**：ULP Phase 2 报告、ULP 审计笔记、LN lowering、int8 keepdims。
- **口径（严格）**：
  - ULP Phase 1 仅 host 仿真/设计与可行性，**不是设备验证**；严格 ULP 口径决策（Path A/C）**仍待用户确认、未定**，
    不得写成已定。
  - Conv/Scatter 仅主机/离线：Conv 支持矩阵为文档与主机诊断测试；**Scatter 未实现、未设备验证**。
  - 未触设备/adb/su/NPU，未 push；不得写 device proven。
- **当前主机指针（实测）**：tools 顶层 262 个 `.py`（+6）、notes 322 篇 `.md` / 325 文件、sdk/xmnpu 730 文件 / `18,999,807` B；
  主机回归 IR 36/36、lowering 291/291、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、
  frame_manifest 13/13、tilegen 190/190、conv_ops `--check-tpl` 17/17、QA 26/26。
- **Round 59 证据**（主机/离线，TMPDIR=`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r59`）：
  - ULP host 仿真（默认 5 seeds）：`tools/xmnpu_ulp_accum_sim.py --json`：aggregate `max_current_vs_ref=94`、
    `max_fused_vs_ref=1`、`max_bias_effect=95`；逐 seed `max_ulp_current_vs_ref` = 15/94/13/4/1，
    `max_ulp_fused_vs_ref` = 0/1/0/0/0。`tools/xmnpu_ulp_phase1_mobilenet.py --json`：aggregate `current_max=1024`、
    `fused_max=0`；逐 seed current 64/16/16/64/1024，fused 全 0。两测试脚本均 PASS（RC=0）。
  - Conv 诊断：`test_xmnpu_p1_conv_diagnostics.py` **6/6 PASS**（rank3/rank5/N=2 → `E_LOWERING`；f32/f64 → `E_DTYPE`；
    direct f64 → `E_LOWERING`）；`test_xmnpu_convgen_phase2_combos.py` **1/1 PASS**
    （`group_nonsquare_asym_dilation`，max_ulp=0）；`test_xmnpu_convgen.py` **43/43 PASS**。
  - 全量主机回归与基线一致：IR 36/36、lowering 291/291、passes 35/35、guard 209/209、preflight 65/65、
    runner_preflight 14/14、frame_manifest 13/13、tilegen 190/190、`--check-tpl` 17/17、QA 26/26，全部 RC=0；
    日志 `.tmp_r59/regress_r59.log` 与 `.tmp_r59/logs/`。
  - QA 首跑 25/26，仅 `fsr402_p0` 因 worktree 缺 gitignored 构建产物 `tools/npu/out/xmnpu_kgraph_run` 失败（非回归）；
    只在 worktree 建 ignored 的 `tools/npu/out/` 并只读软链主仓 `xmnpu_kgraph_run`/`xmnpu_elf_run`/`xmnpu_kgraph_run_tma`
    后重跑 **26/26 PASS**（未提交任何二进制）。
- **文档/SDK 同步**：README 状态/计数、`notes/xmnpu-v1-acceptance.md`、本文、3 篇新笔记及新增同步记录
  `notes/xmnpu-p3-sdk-sync-20261225-r59.md`；`sdk/xmnpu` 同步 6 个新工具 + 4 篇新笔记（3 篇专题 + 同步记录）+
  更新后的 toolchain/acceptance 镜像；文件字节 SHA 见同步记录。主仓磁盘口径与文件字节和均为实测值（见同步记录 §2）。
- **限制与未完成项**：ULP 严格口径 Path A/C 待用户确认；ULP Phase 2 报告/审计笔记、LN lowering、int8 keepdims 未集成；
  Scatter 未实现；本轮仅主机/离线，未做任何真机验证；未 push。

## §113 Round 60（2026-12-25）：P1 LayerNorm host lowering 集成（仅主机/离线）

- **集成范围（2 个源提交 cherry-pick；无冲突）**：
  - `ice/ln-lowering`：`cf6a611`（`xmnpu: P1 LayerNorm host lowering (channel-axis ReduceMean + broadcast)`）、
    `e45c0d3`（`xmnpu: harden LN lowering fail-closed + real LN e2e tests`）；基于 `b955a43`。
  - 变更文件：`tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`、`notes/xmnpu-p1-layernorm-lowering.md`。
  - **未集成**：int8 keepdims、ULP Phase2 报告、ULP 审计笔记或其他待排队分支。
- **语义/限制（保持源码结论，不放宽）**：
  - 仅 host lowering/interpret 路径；未新增 ELF/plan/guard/preflight 规则/waiver；未改默认行为。
  - 支持：LayerNormalization（importer 已分解）在 lowering 侧的通道轴 ReduceMean、rank2/3/4 已声明广播、
    f16/f32、stash_type=1、Scale 必填、Bias 可选、axis 含最后维且连续。
  - fail-closed：Div 非常量分母、Sqrt 输入（非常量/非正）返回 `E_LOWERING`；不支持的广播/keepdims/shape 组合保持拒绝。
  - 真实 ONNX LayerNormalization e2e（f16 lowering）max_abs 0.00094–0.00244。
  - 非阻塞小遗留（记录，不改行为）：Abs 正性保守；rank3 scalar docstring。
- **Round59 文档时间修正**：`notes/xmnpu-v1-acceptance.md` 与 `sdk/xmnpu/README.md` 中 Round59 误写
  `2026-12-25 15:45` 已更正为 `2026-12-25 15:33`（`b4d5ab5` 实际提交时间 +0800）；历史 `notes/xmnpu-sr-fault-diag.md` 等旧时间未改。
- **证据（主机/离线，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r60`）**：
  py_compile 通过；IR 36/36、lowering 311/311、passes 35/35、guard 209/209、preflight 65/65、
  runner_preflight 14/14、frame_manifest 13/13、convgen 43/43、ULP 2 PASS、Conv 诊断 6/6、
  convgen 组合 1/1、io_cache_plan 17 PASS、tilegen 190/190、`--check-tpl` 17/17、QA 26/26；全部 RC=0。
  日志：`.tmp_r60/logs/`（batch1b/batch2/batch2b/batch3/batch3c/batch3d/r60_counts_scripts）。
- **限制**：仅主机/离线；未触设备/adb/su/NPU；未 push；不得写 device proven。



## §114 Round 61（2026-12-25）：int8 `reduce_mean_f32` keepdims=1 host lowering 集成（仅主机/离线）

- 分支：`ice/integrate-keepdims`（基线 `a660c63`）cherry-pick `ice/int8-reduce-keepdims@015fe7a`（base 6778e1b，单提交 `d3d2f0e` in worktree）。无冲突。
- 变更：`tools/xmnpu_int8_ops.py`、`tools/test_xmnpu_int8_graph_compile.py`、`notes/xmnpu-int8-lowering.md`（§21）。无新增 ELF/plan/guard/preflight/waiver/默认行为改动。
- 语义（保持已验证范围）：`reduce_mean_f32` native lowering 支持 `keepdims=1`，仅 `f32/NHWC/rank4/N=1/axes=[2,3]`；keepdims=1 输出逻辑 `[1,C,1,1]`、layout `NHWC`（物理 `[1,1,1,C]`，与 keepdims=0 同一 flat C 元素缓冲）；keepdims=0 契约不变（`[1,C]/NC|logical`）。计算链路不变：49 逻辑面 copy2d + 48 tile_add sequential sum + 14 tile exact `/N`（simple2/DD）+ `_flat_copy_nodes`。不支持的 keepdims/shape/layout/axes/N/dtype 仍 `E_INT8_OP_UNSUPPORTED`。
- 证据（host-only，TMPDIR=.tmp_r61）：py_compile PASS；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen 组合 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26；全部 RC=0（日志 `.tmp_r61/logs/`）。
- 限制：仅主机/离线；未触设备/adb/su/NPU；未真机；不得写 device proven。keepdims=1 仅指定域；未扩展其它 axes/rank/N>1/非 f32；未声明真实模型端到端覆盖。
- Round60 文档校准：主仓磁盘口径推算值（1,463/297,478,852 B）更正为 Round60 合入后实测（find 1,464 文件 / 297,493,454 B，`du -sb .`=297,553,576 B）。

## §117 Round 64（2026-12-25）：P1 GatherElements + GatherND 常量索引 host MVP 集成（仅主机/离线）

- 分支/基线：`ice/integrate-r64`（base `85a6222`，main clean）；按 hunk 解冲突 cherry-pick `ice/gatherelements-mvp@9c0e05c`+`4fc9a80`（`3e04515`/`7485dfd`）与 `ice/gathernd-mvp@9a17e28`+`a658580`（`e5a5404`/`932acfa`）；回归修复提交 `901b583`（GatherElements interpret 误落 GatherND 分支补 `continue`）。主机/离线，未触设备/adb/su/NPU，未 push。
- 变更：
  - `tools/xmnpu_onnx_importer.py`：`_op_GatherElements` / `_op_GatherND`（常量 indices initializer/int64、静态 shape；GatherElements：axis 归一化（含负 axis）/负索引归一化/OOB `E_INDEX_OOB`/shape-rank-axis 约束 fail-closed；GatherND：`batch_dims=0`（MVP）/负索引归一化/OOB `E_INDEX_OOB`/index_depth-rank-shape 约束 fail-closed）。
  - `tools/xmnpu_ir.py`：`GatherElements`/`GatherND` 注册（EXTRA_OPS/OP_CATEGORY=index）+ `Graph.interpret` 最小 host 执行（结构化 XmnpuError；非原生 IndexError）；GatherElements 分支补 `continue`（901b583）。
  - `tools/xmnpu_lowering.py`：`GatherElements`/`GatherND` 显式 fail-closed `E_LOWERING`（host importer/interpret MVP only, no device/runtime lowering）。无 plan lowering/设备/新 ELF/runtime/kernel。
  - `tools/test_xmnpu_onnx_gather_elements.py`：15/15（含 OOB/负索引/axis/shape 负例 + lowering fail-closed）；`tools/test_xmnpu_onnx_gather_nd.py`：15/15（含 OOB/batch_dims/index_depth/shape 负例 + lowering fail-closed）。ReferenceEvaluator 对拍仅 `ImportError` 跳过，断言失败不吞（4fc9a80/a658580）。
  - `tools/test_xmnpu_ir.py`：注册表计数 78→80（含 GatherElements/GatherND）；ScatterElements/ScatterND 断言保留。
  - `notes/xmnpu-p1-gatherelements-mvp.md`、`notes/xmnpu-p1-gathernd-mvp.md`。
- 语义/限制：GatherElements/GatherND 仅 host importer + IR interpret MVP；**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；lowering 对两者显式 `E_LOWERING`。ScatterND lowering 仍暂停（本轮未改）；未触 e35488f。
- 回归（`.tmp_r64/logs/r64_regress.log`，TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r64，全部 RC=0）：py_compile PASS；gather_elements 15/15；gather_nd 15/15；scatter_elements 16/16；scatter 12/12；gather 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum PASS + ULP phase1 PASS；Conv diag (`test_xmnpu_p1_conv_diagnostics.py`) 6/6；convgen combo (`test_xmnpu_convgen_phase2_combos.py`) 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；`xmnpu_conv_ops.py --check-tpl` 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（35.3s）。QA 首次因 worktree 缺少 `tools/fsr4/tests/fsr4_ref_64x40_seed0.npz`/`fsr4_ref_320x240_seed7.npz` 失败（环境缺口）；只读 symlink 主仓夹具后复跑 26/26 PASS，随后移除临时 symlink。
- 计数（实测，Round64 worktree，文档同步后）：tools 顶层 267 py；notes 333 md / 336 文件；sdk/xmnpu/tools 267 py；sdk/xmnpu/notes 333 md / 336 文件；sdk/xmnpu find 746 文件 / 19,248,377 B；`git ls-files sdk/xmnpu` tracked 746 / 19,248,377 B；`du -sb sdk/xmnpu`=19,284,185 B。**Round64 计数校正（Round65，lead 合入后主仓实测 2026-12-25）**：主仓 root tools 267 py、notes 333 md/336 files、sdk/xmnpu tracked 746 files / 19,254,807 B、find 1,478 files / 297,668,170 B、`du -sb` 297,729,100 B（R64 sync note 曾写 749/19,248,377 B，属 worktree/tracked 口径混用；以主仓实测为准）；base(85a6222) tracked 741 / 19,193,101 B（R63 sync note 19,191,658 B 差 +1,443 B）历史校正保留。
- Round63 口径校正：base(main 85a6222) tracked 实测 741/19,193,101 B（R63 sync note 写 19,191,658 B，差 +1,443 B；R63 acceptance “tracked 740/19,163,149 B”为预提交口径）。
- 限制：仅主机/离线；未触设备/adb/su/NPU；未真机；不得写 device proven。

## 115. Round 62（2026-12-25）：ScatterND 常量索引 host MVP + ULP 审计 probe 集成（仅主机/离线）

- 分支/基线：`ice/integrate-scatternd-ulp`（base `06359ba`，main clean）；cherry-pick `26f60cb`（ice/scatternd-const-mvp，base a660c63）+ `c0ea128`（free-beam/ulp-audit，base 1ce40c8）；主机/离线，未触设备/adb/su/NPU，未 push。
- 变更：
  - `tools/xmnpu_onnx_importer.py`：`_op_ScatterND`（常量 indices/int64/reduction=none/静态/K==rank/负索引归一化/OOB/重复索引检查）。
  - `tools/xmnpu_ir.py`：ScatterND 注册 + `Graph.interpret` 最小 helper。
  - `tools/xmnpu_lowering.py`：ScatterND 显式 fail-closed `E_LOWERING`（"ScatterND is not yet supported by xmnpu lowering; host importer/interpret MVP only, no device/runtime lowering"）。
  - `tools/test_xmnpu_onnx_scatter.py`：12/12（含 OOB/重复/动态 indices/reduction!=none/K!=rank 等 fail-closed）。
  - `tools/test_xmnpu_ir.py`：配套 interpret 回归保持绿。
  - `tools/xmnpu_ulp_probe.py` + `notes/xmnpu-p4-ulp-audit.md`：ULP 诊断 probe/审计笔记（不改阈值/门禁/验收口径）。
  - `notes/xmnpu-p1-scatternd-mvp.md`、`notes/xmnpu-p3-sdk-sync-20261225-r62.md`。
- 语义/限制：
  - ScatterND 仅 host importer + IR interpret MVP；支持 reduction=none、indices 常量 int64 initializer、全静态 shape、K==rank(data)、负索引归一化；越界 `E_INDEX_OOB`、重复索引 `E_SCATTER_DUPLICATE_INDEX`。
  - 不支持（fail-closed）：动态 indices/非 int64 indices、reduction!=none（add/mul/max/min）、K!=rank(data)、非静态 shape、indices rank<2 等。
  - **无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/默认行为改动**；lowering 对 ScatterND 明确 `E_LOWERING`。
  - ULP 审计：probe(seed=1/2/42,loop,relu6+hswish,N=4096) max_abs=2.441e-04/7.629e-06/1.192e-07, max_ulp_all=1；strict max_ulp Fail（mobilenetv2_100/deeplabv3_mobilenetv2_100 nonzero_ulp=1，阶段 max_ulp 0.05~0.6），atol+rtol Pass；`atol=2e-2` 仍为特例；Path A/C 未决，验收口径未改。
- 回归（`.tmp_r62/logs/regressions.log`，全部 RC=0）：py_compile PASS；scatter 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum PASS + ULP phase1 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；`xmnpu_conv_ops.py --check-tpl` 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（34.9s）；spot gather 12/12、slice 8/8。
- Round61 计数更正（lead 实测）：main `sdk/xmnpu` find-type-f = 1,465 文件 / 297,516,681 B，`du -sb sdk/xmnpu` = 297,576,869 B（find/du 口径；替换 Round61 文档中的“合入后预期 1,465 / 297,516,681 B”）。

## §120 Round 67（2026-12-25）：P1 Erf host MVP 集成 + Round66 计数口径更正（仅主机/离线）

- 分支/基线：`ice/integrate-r67`（base `1f068da` = Round66 后 main）。cherry-pick `ice/erf-gelu-mvp@640cf21`（无冲突）+ 小修 `2fb62da`（Erf 测试/笔记/docstring）；主机/离线，未触设备/adb/su/NPU，未 push。
- 变更：
  - `tools/xmnpu_ir.py`：`Erf` 注册 `EXTRA_OPS`/`OP_CATEGORY=elementwise`（IR_OPS 84，非 lowerable）；`Graph.interpret` 增加 Erf（1in/1out，float dtype，`math.erf` 以 float64 计算后 cast 回输入 dtype）；修正 `interpret` 陈旧 docstring（反映当前 host-interpretable 子集）。
  - `tools/xmnpu_onnx_importer.py`：`_op_Erf` + `_UNARY_MATH['Erf']=('float', math.erf)`（静态 shape/type、const fold）；从 `_UNSUPPORTED_HINTS` 移除 Erf（Gelu/Swish 提示保留）。
  - `tools/xmnpu_lowering.py`：Erf 显式 fail-closed `E_LOWERING`（host IR/importer MVP，无 device/kernel/runtime/ELF/plan）。
  - `tools/test_xmnpu_onnx_erf.py`：12/12（f32 rank2/3/4、f16 rank2/4、f64 rank2、NaN/+inf/-inf 边界、const fold、i32 dtype E_DTYPE、动态 shape 拒绝、lowering E_LOWERING fail-closed、非法输入数结构化 E_GRAPH）；ReferenceEvaluator 仅 `ImportError` 跳过。
  - `tools/test_xmnpu_ir.py`：registry 83->84 + Erf 已注册/非 lowerable/IMPLEMENTED 断言。
  - `notes/xmnpu-p1-erf-mvp.md`、`notes/xmnpu-p3-sdk-sync-20261225-r67.md`。
- 语义/限制：Erf 仅 host importer + IR interpret MVP；**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；`Gelu/Swish` 未实现；ScatterND lowering 仍暂停；未触 e35488f。
- 回归（`.tmp_r67/`，全部 RC=0，fixture 缺口只读 symlink 主仓后复跑并移除）：py_compile PASS；erf 12/12；IR 36/36（registry 84）；lowering 311/311；passes 35/35；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP 2 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32；QA 26/26（post-fix）。
- Round66 计数口径更正：R66 文档曾把主仓 R66 后实测写成“未合入主仓/R65 基线旧值”。main 已 ff 到 R66（`1f068da`）后主仓 sdk/xmnpu 实测（含未入库 artifacts，本轮未改其 artifacts）：find 1,485/297,771,572 B，`du -sb` 297,832,872 B，tracked 753/19,358,209 B；R65 erratum 后基线仍为 tracked 749/19,293,319 B、find 1,481/297,706,682 B、du-sb 297,767,784 B。已替换 README/toolchain/acceptance/R66 sync/sdk 镜像对应表述。
- 计数（本轮实测，提交前口径；最终提交/ff main 后需复核并校准）：root tools 270 py；notes 340 md / 343 files；sdk/xmnpu tools 270 py / notes 340 md / 343 files；sdk/xmnpu find 757/19,383,410 B；tracked `git ls-files sdk/xmnpu` 755/19,370,127 B；`du -sb sdk/xmnpu`=19,420,070 B（du 含本地未跟踪目录元数据）。

## §124 Round 71（2026-12-26）：ConvTranspose batch N>1 主机 lowering + 陈旧测试断言校准（仅主机/离线）

- 基线/分支：`0f8923d` / `ice/integrate-r71`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r71`）。
- 集成（Qwen 子代理，lead 复核）：`qwen/convtranspose-batch@27c78a6` -> rank-4 ConvTranspose f16 `N>1` 主机逐 batch lowering（每个 batch 复用现有单图 ConvTranspose 路径；stride 零插入/上采样按 batch offset 写入；单次 bias；`N==1` 路径逐字节不变）。rank-3 ConvTranspose1d `N>1` 仍显式 `E_LOWERING` fail-closed；下游 batch-aware 未验证；逐 batch 上采样缓冲随 `N` 线性增长；无设备/新 ELF/runtime/plan/kernel ABI 变更。
- 陈旧测试断言校准（非 lowering 修复）：main `0f8923d` 上 `test_xmnpu_convtranspose.py` 原 31/32（`diag_weight_rank3` 期待旧 `E_LOWERING`，实际正确行为为 `E_SHAPE_INFER`）；分支校准为 `E_SHAPE_INFER` 并将旧 batch2 负例更新为正向数值用例（`ct_batch2_shape`/`ct_batch2_accuracy`，max_abs=0.000421405），现 33/33。lowering 行为正确。
- 回归（`.tmp_r71/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0）：py_compile PASS；convtranspose 33/33；convtranspose_batch 24/24；conv1d_batch 19/19；conv1d 13/13；conv_batch 15/15；onnx_conv --local-only 9/9；convgen 43/43；convgen phase2_combos 1/1；conv diag 6/6；IR 36/36（registry 84）；lowering 311/311；passes 35/35；erf 12/12；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32；gather_k64 13/13 + diagnostic OK；int8_qadd 6/6；fsr402_scale PASS（本地 full-chain）；QA 26/26（34.2s）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r71.md`。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。ConvTranspose1d N>1 仍 fail-closed；ScatterND lowering 仍暂停。**不得写 device proven**。

## §126 Round 73（2026-12-26）：MatMul rank-2 M>1 host lowering 集成（仅主机/离线）

- 基线/分支：`6adb5a9` / `ice/integrate-r73`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r73`）。
- 集成：`qwen/matmul-rank2-m@c2adf39`（仅该提交，不重复已在 main 的 645e458/4cc50fd）-> `3fbb7ba`：MatMul rank-2 materialized A `[M,K]`（`M>1`）× const B `[K,N]` → `[M,N]` 主机 lowering；复用单图 1x1 conv GEMM（`conv_H=M`，f16/NLC，`_ensure_ready` 产出 `[1,M,Cp]` padding/flat/mask；`copy2d`/`desc_word4`/`frame_out_bytes` 全量 `M*Cp*2`）；`M==1` 原单行路径字节不变。Gemm rank-2 `M>1` 仍 fail-closed；`_NeedConvGen` 且 `M>1` 显式 `E_LOWERING`（`xmnpu_convgen rank-2 M>1 GEMM is not wired`）。`test_xmnpu_onnx_matmul_batch.py` 第13项由 fail-closed 改为正向数值；新增 `test_xmnpu_onnx_matmul_rank2_m.py` 24 tests；`notes/xmnpu-p1-matmul-batch.md` 扩展节。
- 限制（如实）：仅 host lowering/MatMul；B 必须常量 rank-2；rank-2 扩展现仅 MatMul（Gemm rank-2 M>1 仍 fail-closed）；convgen M>1 未接；rank-3 batched `[B,M,K]` 为 Round72 能力；A rank>3/rank-2 M==1 原路径/既有限制不变；无新 ELF/plan ABI/guard/preflight/阈值/默认行为。**未触设备/adb/su/NPU，不得写 device proven。**
- R72 计数校准：R72 sync note 字节曾误记为 tracked 19,572,250 B / find 297,985,613 B / du 298,047,913 B；lead 在 `6adb5a9` 实测应为 **19,572,470 B / 297,985,833 B / 298,048,133 B**（差 220 B），已在 R72 sync note/镜像与 acceptance R72 条目校准并注明。
- 回归（`.tmp_r73/`，fixtures 临时只读 symlink 后删除；全部 RC=0）：py_compile PASS；matmul_rank2_m 24/24；matmul_batch 19/19；lowering 311/311；IR 36/36；model_lib 8/8；convtranspose 33/33；ct_batch 24/24；conv1d_batch 19/19；conv_batch 15/15；conv1d 13/13；conv_diag 6/6；convgen 43/43；combo 1/1；passes 35/35；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；erf 12/12；gather_k64 13/13；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain）；QA 26/26（34.3s）。
- 计数（最终 main ff 后实测校准，见 `notes/xmnpu-p3-sdk-sync-20261226-r73.md`）。

## §125 Round 72（2026-12-26）：batched MatMul host lowering 集成（仅主机/离线）

- 基线/分支：`e9b0ab9` / `ice/integrate-r72`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r72`）。
- 集成：`qwen/matmul-batch@645e458`（无冲突，`4cc50fd`）-> batched MatMul 主机 lowering（A rank-3 `[B,M,K]` × B 常量 rank-2 `[K,N]` → `[B,M,N]`，逐 batch 分解：`copy2d` 抽取 A[b] → 单图 1x1 conv GEMM（H=M,W=1）→ `copy2d` 拼装；复用现有 stock conv/f16 NLC 布局；无新 plan ABI/ELF/内核/guard/preflight）。rank-2 MatMul/Gemm 行为不变。
- 语义/限制（如实）：支持 MatMul（A rank-3 `[B,M,K]`，B 常量 rank-2 `[K,N]`，f16 静态，B>=1）→ `[B,M,N]`；数值对拍独立 numpy fp64 参考（max 误差 0.0064 << atol/rtol 2e-2）。fail-closed：B 非常量 `E_LOWERING`；B rank-3/broadcast `E_SHAPE_INFER`（need rank-2 `[K,N]`，**不支持 B rank-3 broadcast**）；**batched Gemm 不支持**（importer `E_SHAPE_INFER`）；A rank>3 `E_LOWERING`；A rank-2 `M>1` 仍 `E_LOWERING`（原行为）；非 NLC/物化 rank-3 A `E_LOWERING`；A/B shape 不兼容 `E_SHAPE_INFER`；单 batch GEMM 超 stock conv smem -> `E_LOWERING`（`xmnpu_convgen batched GEMM is not wired`）。**convgen batched GEMM 未接入**。
- 回归（`.tmp_r72/logs/r72_regress.log`，fixtures 临时只读 symlink 后删除；全部 RC=0）：py_compile PASS；matmul_batch 19/19；lowering 311/311；IR 36/36；model_lib 8/8；convtranspose 33/33；convtranspose_batch 24/24；conv1d_batch 19/19；conv_batch 15/15；conv1d 13/13；conv_diag 6/6；convgen 43/43；combo 1/1；passes 35/35；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；erf 12/12；gather_k64 13/13；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain）；QA 26/26（34.2s）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r72.md`（final main ff 后实测校准；R71 基线 tools 274/notes 347md350/tracked 767/19,518,936B/find 1,499/297,932,299B/du 297,994,423B 未误写）。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/其他 worktree。ScatterND lowering 仍暂停。**不得写 device proven**。

## §123 Round 70（2026-12-25）：Conv1d Stage C batch N>1 主机 lowering（仅主机/离线）

- 基线/分支：`3e28509` / `ice/integrate-r70`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r70`）。
- 集成（Qwen 子代理，lead 复核）：`qwen/conv1d-batch@d8729e6` -> Conv1d rank-3 NCL f16 `N>1` Stage C 主机逐 batch lowering（`extract(copy2d) -> 单 batch Conv1d（复用现有单图路径） -> assemble(copy2d)`；单次 bias；`N==1` 路径不变）。Conv2D rank-4 / Conv1d rank-3 `N>1` 走逐 batch 分解；ConvTranspose `N>1` 仍显式 `E_LOWERING` fail-closed；图 IO 已是 N-aware。下游消费者需 batch-aware；`pack_input/unpack_output` rank-3 NLC/NCL staging 为既有/后续限制；无设备/新 ELF/runtime/plan/kernel ABI 变更。
- 回归（`.tmp_r70/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0）：py_compile PASS；conv1d_batch 19/19；conv1d 13/13；conv_batch 15/15；onnx_conv --local-only 9/9；convgen 43/43；convgen phase2_combos 1/1；conv diag 6/6；IR 36/36（registry 84）；lowering 311/311；passes 35/35；erf 12/12；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32；gather_k64 13/13 + diagnostic OK；int8_qadd 6/6；fsr402_scale PASS（本地 full-chain）；QA 26/26（34.4s）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261225-r70.md`。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。ConvTranspose N>1 仍 fail-closed；ScatterND lowering 仍暂停。**不得写 device proven**。

## §146 Round 92（2026-12-26）：证据/验收计数口径收尾（仅主机/离线；不改设备证据）

## §147 Round 93（2026-12-26）：P1 rank-3 NCL `[N,C,L]` f16 Concat 主机 lowering 集成（仅主机/离线）

- 基线/分支：`1dbf705`（Round92 校准提交）/ `flash/integrate-r93`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r93`；TMPDIR `.tmp_flash_r93`）；**仅 cherry-pick `qwen/concat1d@fdf545e` 单提交**（父 `67acc35`，3 files +894/-1：`tools/xmnpu_lowering.py` +129/-1、`tools/test_xmnpu_onnx_concat1d.py` 32 项新建、`notes/xmnpu-p1-concat1d.md` 138 行新建）；**未 pick 基线 `67acc35`**（= Round90，已在 main）；自动合并 `_finish` hunk：上游 `nb *= shape[0] * shape[2] * r["Cp"]` 与 R91 Pad1d 已有 `nb *= N*W*Cp` **语义等价**，提交 `8d68359`，diff vs `1dbf705` 为 **3 files +889/-0**（lowering +124、test 627、note 138；上游 -1 hunk 已被 R91 等价实现吸收）；**仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不写 device proven。
- 保留：R91 Pad1d（`_finish` rank-3 NCL sizing、NCL pads 顺序、reflect 仅 L 轴）、R92 证据/验收计数口径（真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标）、R89/R90 ncl1d 链（激活/Add-Sub-Mul、通道偏置、`_ncl1d_const_bias_buf`、`_f32_activation_layout` 14 元组、`_init_state` ncl_lift 消费者七者），IR registry **87 不变**、`LOWERING_OPS` **49 不变**；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。
- 语义：ONNX **rank-3 NCL `[N,C,L]` f16 `Concat` 主机 lowering**：全输入 ncl1d 时进入 `_lower_concat_ncl1d`（axis 0=N / 1=C / 2=L；负 axis -1/-2/-3），axis-wise copy2d（axis0 按 N 段、axis1 按 C 段且仅拷贝逻辑 C 通道、输出 `Cp_out=align16(Co)` 重对齐、axis2 按 L 段）；输出保持 ncl1d lifted-ready 元数据，供下游 Conv1d/Pool1d/BN1d/Activation 与 Stage C pack/unpack；**全 NLC 输入保持既有 Concat 路径字节不变**；**NCL/NLC 混用 fail-closed `E_LOWERING`**（不静默重解释）；`_finish` rank-3 NCL 输出 buffer 定尺修复为 `N*L*Cp`（修复 C 轴非对齐时的欠定尺，如 C=10+10=20、12+12=24、L=200）；纯 Concat bit-exact（max error **0**，ATOL_EXACT=1e-6），链式最大误差 **0.00096488**（ATOL_CHAIN=2e-2）；rank-5 `E_LOWERING`、axis 越界 `E_ATTR_VALUE`、维度不匹配 `E_SHAPE_INFER`、零尺寸拒绝。
- fail-closed 限制：仅主机 / `interpret` 对拍，**未真机验证**；不支持混用 NCL/NLC、动态 shape、f64/f32 直接进 Concat（图输入 f32 经 Stage C pack_input 转 f16）、rank-5；无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/阈值/默认行为/融合框架/QA。
- 测试：新增 `tools/test_xmnpu_onnx_concat1d.py` **32/32 PASS**（自包含 numpy fp32 参考 + `GC.interpret`；纯 Concat 最大误差 0；链式 0.00096488；axis 0/1/2、负 axis、N=1/2、C 对齐/非对齐/跨 16、L 奇偶、2/3 输入、不同 C_i、单输入拷贝、大 L 非对齐 C；链式 conv→cat→conv/relu/maxpool、bn→cat→bn、pool→cat(axis2)→avgpool、gap→cat(axis1)、relu→cat→relu；fail-closed 异常码断言；rank-3 NLC 回归）。
- 主机回归：`.tmp_flash_r93/`（fixtures 仅临时只读 symlink，跑后删除；全部 RC=0）：**42 条目 + QA 26/26 全绿**（concat1d 32、lowering 311、IR 36、ncl1d_bcast 38、ncl1d_act 23、bn1d 41、io_ncl1d 52、gmp1d 76、globalmaxpool 86、pool1d 144、gap1d 111、conv1d 13、conv1d_batch 19、convtranspose1d 30、ct1d_batch 35、conv_batch 15、conv_diag 6、pad1d 65、e2e_registry 5、e2e_model 29、passes 35、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、ULP 2 PASS、io_cache 17、memplan 40、tilegen 190、convgen 43、combo 1、model_lib 8、onnx_int8 3、int8_graph_compile 16、int8_quant_dd PASS、int8_qdq 6、int8_qadd 6、compile 32、onnx_conv --local-only 9、gather_k64 13、fsr402_scale PASS、QA 26/26（45.3s））；py_compile 通过。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r93.md`。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。Concat1d 为 P1 主机支持，无新 ELF/kernel/runtime/plan ABI。

## §163 Round 109（2026-12-28）：Q16/Q17 NCL1d maxmin+softmax(axis=2) + P2 codegen/row_fallback/TMA evidence + P3 runner audit 批次集成与 SDK/文档同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`ice/batch-r109`（worktree `/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ice_batch_r109`；TMPDIR `/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/_tmp`），基线 main `243a8f7`（AGENTS：子代理优先 ice/beam、尽量不用 ds；补充 Qwen 200K 输出上限；工作区干净；保留 Round80–R108 全部内容）。按指令顺序 cherry-pick 7 个提交，**无冲突、无内容取舍冲突**（保留 main 既有全部内容与新增内容）。cherry-pick 链（新→旧，均在 `ice/batch-r109`）：`25a3872` P3 runner 常驻/异步流水离线审计（源 `86d3f3f`，ice/p3-runner-audit）← `1913df8` P2 TMA AINR 样本审计仍不可审计（源 `6d1d8e6`，ice/p2-tma-fields）← `3b5965b` P2 TMA 字段证据审计 B box8 仍阻塞（源 `f77b802`）← `7243d2a` P2 row_fallback GC 离线闭环证据与一致性检查（源 `bb0a55b`，父 9e941e4，ice/p2-rowfallback）← `da680a5` P2 代码生成能力审计（源 `9e941e4`，ice/p2-codegen-audit）← `748711b` Q17 rank-3 NCL Softmax axis=2（长度轴 L）主机 lowering（源 `4ca4125`，qwen/softmax-ncl-axis2）← `a0135b8` Q16 rank-3 NCL 逐点 Max/Min 覆盖验证（源 `9b79ceb`，qwen/maxmin-ncl1d；**无 lowering 代码改动**）。代码/测试/笔记 diff vs `243a8f7`：**12 files +2289/-26**（`tools/xmnpu_lowering.py` +118/-26、`tools/test_xmnpu_onnx_ncl1d_maxmin.py` 633 行新建、`tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py` 464 行新建、`tools/test_xmnpu_onnx_ncl1d_softmax.py` +35/-0、`tools/check_xmnpu_p2_tma_field_evidence.py` 132 行新建、`tools/test_xmnpu_p2_rowfallback_gc_evidence.py` 210 行新建、6 篇 notes 新建）；无 ELF/内核库/plan ABI/guard/preflight/阈值/默认行为/模型注册表结论改动；`LOWERING_OPS`/IR registry 未变。
- Q16（`a0135b8`）：rank-3 NCL `[N,C,L]` f16 逐点 Max/Min 已由既有通用 `_lower_elementwise` 路径完整覆盖，**本提交无 lowering 代码改动**（`ELEMENTWISE` 已含 Max/Min；arity/ncl1d_ctx/Stage B/C 常量广播/动态 operand 校验/左折叠二元 tile 发射与 op 无关）。新增 `tools/test_xmnpu_onnx_ncl1d_maxmin.py` **80/80 PASS**（全用例最大误差 numpy=0.010704 / onnx=0.010702，ATOL=2e-2）：同 shape 动态 NCL operand、标量常量、`[C,1]`/`[1,C,1]`/`[C,L]`/`[1,C,L]`/`[1,1,L]`/`[N,C,1]`（N>1）常量广播、variadic 3 输入、Conv1d→Max/Min→Relu/Add/BN1d 链、非对齐 C padding 零填充（`pad_absmax=0.0`）、负例 fail-closed（rank-4 NCHW Max、dtype、动态 shape、形状不兼容等）与 rank-4/rank-3 NLC/rank-2 回归。笔记 `notes/xmnpu-p1-ncl1d-maxmin.md`。**限制：仅主机/离线 Stage A interpret 对拍，未真机验证，不得写 device proven。**
- Q17（`748711b`）：`Softmax` rank-3 NCL `[N,C,L]`（物理 `NHWC [N,1,L,Cp]`）支持 `axis=2`（长度轴 L，负轴 `-1` 等价）：三步物化-归约-写回（per-(n,c) `copy2d` 跨步收集到连续 scratch `[N*C, cpL]` → `softmax_f16(rows=N*C, cols=L, cp=cpL)` 数值稳定 max-shift+exp clamp → per-(n,c) `copy2d` 跨步写回 physical `[N,1,L,Cp]`，`out_bytes=N*L*Cp*2` 保证完整输出缓冲）；新增 `_lower_softmax_ncl_axis2`；NCL 分支 `axis==2` 分派，`axis==1`（C）既有路径不变；`_copy2d` 新增可选 `out_bytes`（既有 plan 属性，零初始化输出），**未新增 kernel/ELF/plan ABI**。fail-closed：`axis=0`（N）跨 batch 无 strided-batch 原语 → `E_LOWERING`；越界 axis → `E_ATTR_VALUE`/`E_LOWERING`；超限 `rows=N*C>60000`/`cols=L>65535`/`Cp>65535`/`rows>32768`（防节点爆炸）→ `E_LOWERING`；NLC rank-3 `axis=2`（末轴 C）语义不变；rank-2/4/5 路径不变。测试：新增 `tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py` **32/32 PASS**（max err 0.001510，ATOL=2e-2；对齐/非对齐 C、L 奇偶、N=1/2、axis=-1、极端值、Conv1d→Softmax axis=2、负例）；`tools/test_xmnpu_onnx_ncl1d_softmax.py` 更新 **25/25 PASS**（含 axis=2 正例与原 axis=1 回归）。笔记 `notes/xmnpu-p1-ncl1d-softmax-axis2.md`。**限制：仅主机/离线，未真机验证，不得写 device proven。**
- P2 离线证据/审计（无代码/行为变更）：`da680a5` 新增 `notes/xmnpu-p2-codegen-audit.md`（TileIR/row_fallback/TileGen/alu_loop_v1/tma_loop_v1(冻结)/convgen/reduce_anyd_v1/guard 准入能力矩阵与 Gate M2 差距、离线下一步）；`7243d2a` 新增 `tools/test_xmnpu_p2_rowfallback_gc_evidence.py`（**PASS 3 cases, 0 failures**：离线复算 row_fallback GC wrapper row subbuf offset/size/serial dep 结构，与 `notes/xmnpu-guard.md`/`tools/xmnpu_guard.py` 精确 SHA 登记一致；不生成 ELF、不触设备）与 `notes/xmnpu-p2-rowfallback-closure.md`（GC wrapper 本体 device NOT RUN/证据映射 only）；`3b5965b`/`1913df8` 新增 `tools/check_xmnpu_p2_tma_field_evidence.py`（离线检查器，`ok=true, required_sources=16, ab2a_elf_sha256=7cca64e1..., ab2a_plan_sha256=ac50c5c5..., runner_has_tma_desc_builder_only=true, f00_f10_semantics_decoded=false, b_box8_derivable_from_repo_evidence=false, ab2b_blocked=true`）与 `notes/xmnpu-p2-tma-field-evidence.md`（TMA 字段证据审计：B box8 无 3-descriptor 样本证据、f00/f10 未解码、runner 仅 builder 形状；AINR 样本审计仍不可审计；ab2b_blocked=true）。
- P3 离线审计（无代码/行为变更）：`25a3872` 新增 `notes/xmnpu-p3-runner-audit.md`（runner R2/R1/R1c/cache-flush 能力与缺口、SIGSEGV/异常/性能根因证据链（已证/推测分离）、最小离线改进入口与单窗设备验证前置条件；设备结果为既有笔记复述，**不代表本轮真机复测**）。
- 主机回归（`TMPDIR=/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/_tmp`，模型/产物夹具通过**只读临时 symlink** 指向主仓 `models/prepared`/`models/golden`、`artifacts/*`、`tools/fsr4/tests`、`tools/npu/out/xmnpu_kgraph_run`，跑后清理 symlink/恢复 `models/golden/.gitkeep`，未改仓库夹具/大文件）：`test_xmnpu_onnx_ncl1d_maxmin.py` **80/80**；`test_xmnpu_onnx_ncl1d_softmax_axis2.py` **32/32**（max err 0.001510）；`test_xmnpu_onnx_ncl1d_softmax.py` **25/25**；`test_xmnpu_lowering.py` **311/311**；`test_xmnpu_ir.py` **36/36**（2.18s）；`test_xmnpu_p2_rowfallback_gc_evidence.py` **PASS 3 cases, 0 failures**；`check_xmnpu_p2_tma_field_evidence.py` **ok=true**（ab2b_blocked=true）；`test_xmnpu_onnx_conv1d.py` 13/0；`test_xmnpu_onnx_conv1d_batch.py` 19/0；`test_xmnpu_onnx_ncl1d_act.py` 23/0；`test_xmnpu_onnx_transpose_ncl1d.py` 78/0（MAX_ERR=0.017662）；`artifacts/xmnpu/qa/run_local_tests.py`（临时只读 symlink `run_local_tests.py`/`run_device_smoke.sh` + 夹具；跑后清理）**26/26 PASS, total 36.5s, FAILS: []**（首次因 worktree 缺 fsr4/quantraw/conv_raw/runner 夹具为 13/26，补只读 symlink 后失败子集 4/4 PASS，最终全量 26/26）。
- 计数（`tools/xmnpu_doc_counts.py --json`，worktree）：根 `tools/*.py` **319**（基线 315 + 4：maxmin/softmax_axis2/p2_rowfallback_gc_evidence/check_p2_tma_field_evidence）；根 `notes/*.md` **417** / `notes/` 顶层 **420** 文件（基线 410/413 + 7：6 P1/P2/P3 笔记 + 本同步记录）；`git ls-files sdk/xmnpu` **870** files（代码/笔记同步后 +10 新镜像文件 = 880，见同步记录 §6）。字节见 `notes/xmnpu-p3-sdk-sync-20261228-r109.md` §6。
- 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r109.md`、`notes/xmnpu-toolchain-status.md` §163、`notes/xmnpu-v1-acceptance.md` 顶部 Round109 注、根 `README.md` Round109 节、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像新增 `tools/test_xmnpu_onnx_ncl1d_maxmin.py`、`tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py`、`tools/check_xmnpu_p2_tma_field_evidence.py`、`tools/test_xmnpu_p2_rowfallback_gc_evidence.py`、6 篇 P1/P2/P3 notes、同步记录，并更新 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_softmax.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-doc-count-tool.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`（`cmp` 字节一致）。
- 限制：**仅主机/离线**；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。Q16 为既有 Max/Min NCL 路径覆盖验证（无代码改动）；Q17 仅 rank-3 NCL、仅 axis=2/(-1)、仅 f16 静态；axis=0(N) fail-closed；无新 kernel/ELF/runtime/plan ABI。P2/P3 结论保持既有：TMA f00/f10 未解码、B box8 无 3-descriptor 证据（ab2b_blocked=true）；row_fallback GC wrapper 本体仍 device NOT RUN（仅离线结构一致性检查）；runner 审计为既有证据复述，非本轮真机复测。验收口径不变：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标。主仓存在与本任务无关的预存脏改/未跟踪项（`M tools/xmnpu_compile.py`、`M tools/xmnpu_lowering.py`、`?? .review_wt/ .tmp_qwen_ln/ .worktrees/`），本轮未触碰；ff-only 合并受阻则停在分支并报告。

## §162 Round 108（2026-12-28）：Q15 P1 rank-3 Transpose NCL `[N,C,L]` ↔ NLC `[N,L,C]`（`perm=[0,2,1]`）零拷贝逻辑重标注集成 + 文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`flash/integrate-r108`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r108`；TMPDIR `.tmp_flash_r108`），基线 main `0ffa1d7`（Round 107 同步提交；保留 Round80–R107 全部内容，含 R107 Q14 rank-4 NCHW Pad edge/nonzero、R106 Q13 rank-3 NCL Pad edge/nonzero、R105 Q12 ReduceProd、R104 Q11 Reduce、R103 Q10 InstanceNormalization、R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 修复）；源分支 `qwen/transpose-ncl1d` 提交 `414f3f7`（基线 `e2df43f` = Round 106 同步提交，未含 R107 同步；1 commit，4 files +616/-3），**仅 cherry-pick `414f3f7`** → worktree 提交 `840a0fb`，与 R107 无冲突，**未带源分支基线历史**；随后 Round108 测试适配提交 `480ae98`（`tools/test_xmnpu_onnx_gmp1d.py` +33/-14：旧负例 `neg rank3 swap view` 随 Q15 失效，改为同位置正例数值校验，76/76）；集成后**代码/测试** diff vs `0ffa1d7` 恰 **5 files +649/-17**（`tools/xmnpu_lowering.py` +77、`tools/test_xmnpu_lowering.py` +6/-3（Q15 已将 `transpose_nlc_nonlast_rejected` 改为 `perm=[2,1,0]`）、新建 `tools/test_xmnpu_onnx_transpose_ncl1d.py` 420 行（78 项）、`tools/test_xmnpu_onnx_gmp1d.py` +33/-14、新建 `notes/xmnpu-p1-ncl1d-transpose.md` 113 行）；`xmnpu_ir.py`/importer/registry/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论未改；`LOWERING_OPS` 49、IR registry 87 不变。
- 语义：ONNX `Transpose`（opset 13–17 推理）rank-3 **NCL ↔ NLC** `perm=[0,2,1]`、f16、静态 shape（Stage A 主机 lowering）：**零拷贝逻辑重标注**；核心不变量 NCL 物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`）与 NLC 物理 `[N,L,Cp]` 逐字节相同（`N*1*L*Cp == N*L*Cp`），不生成 copy2d/gather 节点、不加新内核；新增助手 `_transpose_ncl_to_nlc(inp, out_name, r, out_shape, node_label)`（NLC 输入 → NCL 输出，ready 注册 `rank=3, N, C, L, Cp, logical_shape=(N,C,L), logical_layout="NCL", physical_shape=(N,1,L,Cp), physical_layout="NHWC", ncl1d=True, ncl_logical_shape=(N,C,L)`、`_logical_override=(N,C,L,1)` 等）与 `_transpose_nlc_to_ncl(inp, out_name, r, out_shape, node_label)`（ncl1d 输入 → NLC 输出，逻辑 `(N,L,C)`、物理 `(N,L,Cp)`、linear/linear）；`_lower_transpose` 增加三处早退接线（perm 规范化、方向分发、既有 rank-2/rank-4 路径保留）；`stats["transpose_ncl_nlc"]` 计数；IO：NCL 输出 logical_layout=NCL/NHWC `[N,1,L,Cp]`，NLC 输出 linear/linear `[N,L,Cp]`，图输入 NCL→NCL/NHWC，图输入 NLC→linear/NLC；NCL↔NLC 可接下游 Softmax/Conv1d/Relu/Add 链；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**；rank-4 NCHW/NHWC/NLC、rank-2 Transpose 逐字节不变。
- fail-closed：NLC 输入仅接受 `perm=[0,2,1]`（`[2,1,0]`/`[1,2,0]` 等 → `E_LOWERING`）；NLC 非 f16 → `E_LOWERING`/`E_DTYPE`；动态 shape → `E_DYNAMIC_SHAPE`；rank-4 NHWC 配 rank-3 perm、其他 rank/perm/布局 → `E_LOWERING`；不静默降级/错算。
- 测试：`tools/test_xmnpu_onnx_transpose_ncl1d.py` **78/78 PASS**（独立 numpy 参考 + `GC.interpret` 对拍；纯 Transpose 数值 0，全用例最大误差 **0.017662**（NCL→NLC 方向 f16 舍入）；覆盖双向、C 对齐/非对齐 Cp=16/32、L 奇偶、N=1/2、roundtrip、下游 Softmax/Conv1d/Relu/Add 链、IO 契约、负例全 fail-closed）；`tools/test_xmnpu_lowering.py` **311/311**（`transpose_nlc_nonlast_rejected` 改为 `perm=[2,1,0]`）；`tools/test_xmnpu_ir.py` **36/36**；`tools/test_xmnpu_onnx_gmp1d.py` **76/76**（R108 适配正例）；主机回归 **38 测试脚本 + `py_compile` + QA 26/26 全 RC=0**（TMPDIR `.tmp_flash_r108`，日志 `.tmp_flash_r108/logs`；fixtures 仅临时只读 symlink、跑后删除；`models/reports/p4_robustness.json` 未变）：transpose_ncl1d 78、pad_rank4_modes 49、pad1d_modes 120、pad1d 65、lowering 311、ir 36、conv1d 13、conv1d_batch 19、conv_batch 15、in1d 45、bn1d 41、softmax 25、resize 36、slice1d 38、split1d 33、bcast 35、bcast_pos 40、concat1d 32、pool1d 148、pool1d_ext 139、gap1d 111、globalmaxpool 86、gmp1d 76、io_ncl1d 52、reduce_ncl1d 460、prod1d 171、gemm_transa_dynamic 23、gemm_transa 63、doc_counts 15/15、ulp_report 23/23（worktree 条件 SKIP；main ff 后真实 npz 23/23）、e2e_registry 5、e2e_model 29、p4_evidence 8、guard 209、preflight 65、conv `--local-only` 9、p1_lowering_extra 65、QA 26/26（38.1s）。
- 计数（最终 main 实测）：根 `tools/*.py` **315**（基线 314 + 1 新测试）、根 `notes/*.md` **410** / `notes/` 顶层 **413** 文件（基线 408/411 + 2：p1 笔记 + 同步记录）、`git ls-files sdk/xmnpu` **870** files（基线 867 + 3 新文件）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r108.md` §6。
- 文档/SDK：`notes/xmnpu-p3-sdk-sync-20261228-r108.md`、`notes/xmnpu-p1-ncl1d-transpose.md`（R108 集成记录）、`README.md` Round 108 节、`notes/xmnpu-v1-acceptance.md` 顶部 Round108 注（口径不变）、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像新增 `tools/test_xmnpu_onnx_transpose_ncl1d.py`、`notes/xmnpu-p1-ncl1d-transpose.md`、`notes/xmnpu-p3-sdk-sync-20261228-r108.md`，更新 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`、`tools/test_xmnpu_onnx_gmp1d.py`、状态/验收/计数笔记与 SDK README/CHANGELOG（`cmp` 字节一致）。
- 限制：仅 rank-3、仅 `perm=[0,2,1]`、仅 f16 静态；零拷贝依赖 NCL/NLC 物理布局不变量（若未来改物理布局须同步更新）；仅 Stage A 主机 lowering（`interpret` 对拍），**未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出；**仅主机/离线，未触设备/adb/su/NPU/重启，不 push**；验收口径不变：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL，Gate M1 PASS、Gate M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。

## §161 Round 107（2026-12-28）：Q14 P1 rank-4 NCHW `[N,C,H,W]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅空间 H/W）集成 + 文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`flash/integrate-r107`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r107`；TMPDIR `.tmp_flash_r107`），基线 main `e2df43f`（Round 106 同步提交；保留 Round80–R106 全部内容，含 R106 Q13 rank-3 NCL Pad edge/nonzero、R105 Q12 ReduceProd、R104 Q11 Reduce、R103 Q10 InstanceNormalization、R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 修复）；源分支 `qwen/pad-rank4` 提交 `5cf5bbb`（基于 `74ab676` = Round 105 校准提交，未含 R106 同步；1 commit，5 files +606/-12），**仅 cherry-pick `5cf5bbb`** → worktree 提交 `0574cfc`，与 R106 无冲突，**未带源分支基线历史**；随后 Round107 测试适配提交 `216e5f3`（`tools/test_xmnpu_onnx_pad1d_modes.py` +14/-11：旧 rank-4 edge/nonzero 整体拒绝负例改为 rank-4 N pad（edge，`[1,0,0,0,1,0,1,0]`，输出 `[3,3,5,4]`）与 C pad（nonzero，`[0,1,1,0,1,0,1,0]`，输出 `[2,4,6,4]`）两类 fail-closed `E_LOWERING` 负例并修正输出 shape）；集成后**代码/测试** diff vs `e2df43f` 恰 **6 files +620/-23**（`tools/xmnpu_lowering.py` +51/-5、`tools/xmnpu_ops.py` +84、`tools/test_xmnpu_lowering.py` +8/-7、新建 `tools/test_xmnpu_onnx_pad_rank4_modes.py` 378 行（49 项）、新建 `notes/xmnpu-p1-pad4d-modes.md` 85 行、`tools/test_xmnpu_onnx_pad1d_modes.py` +14/-11）；`xmnpu_ir.py`/importer/registry/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论未改；`LOWERING_OPS` 49、IR registry 87 不变。
- 语义：ONNX `Pad`（opset 13–17 推理）rank-4 **NCHW** `[N,C,H,W]` f16、静态 shape、`pads` 长度 8（NCHW 顺序 `[n0,c0,h0,w0,n1,c1,h1,w1]`），**仅空间 H/W 正 pad、N/C pad 必须 0**（Stage A 主机 lowering）：①`mode="edge"`：`tools/xmnpu_lowering.py:4629` 分支，N/C pad≠0 → `E_LOWERING`；调用新增主机 interpret 原语 `xmnpu_ops.pad_edge(self, buf, out_buf, N, H, W, Cp, pt=..., pl=..., pb=..., pr=..., dtype="f16")`；`tools/xmnpu_ops.py` 新增 `pad_edge_f16`（`OPS` 注册/`expand_ir` 分发/`pad_edge` helper/`_edge_map(nd,out_len,dim,left)=clamp(o-left,0,dim-1)`/`_expand_pad_edge` 复用既有 gather 列块 K≤32 + copy2d），要求 C%8==0（row 16B 对齐），主机 interpret 原语不入设备 ELF；②`mode="constant"` 且 `constant_value!=0`：`tools/xmnpu_lowering.py:4648` 分支，N/C pad≠0 → `E_LOWERING`，非有限 cv → `E_LOWERING`；cv 来源 input2（scalar 常量张量，dtype 匹配）或 legacy `value` 属性，`cvf=float(np.float16(cv))` 归一 f16；输出先以 `_materialize_scalar(cvf, OH*OW*Cp)` 填 cv，逐 N 用 copy2d 填上/下/左/右四个空间条带，内部有效区由下方既有 copy2d 拷贝，通道 padding `[C,Cp)` 零初始化保持 0。
- 既有路径不变：`constant_value==0` 原 copy2d 路径、`reflect`、rank-4 ready/输出元数据逐字节不变；rank-3 NCL 分支（R106 edge/nonzero）未触碰；`constant_value==0`/`reflect` 及 rank-3/rank-2 Pad 行为不变；改动的诊断文案仅 "constant/reflect/edge only"。
- fail-closed：edge/cval 带 N/C pad、cv 非有限 → `E_LOWERING`；负 pads → importer `E_ATTR_VALUE`；mode=linear/其他、reflect 带 N/C pad、rank-5、非 f16、动态 shape → 结构化拒绝（`E_LOWERING`/`E_ATTR_VALUE`/`E_SHAPE_INFER`/`E_DTYPE`）。
- **重要前端限制**：ONNX opset 13–17 不接受 `constant_value` 属性（onnx 1.24.0 checker 与 importer `check_attrs(("mode","pads","value"))` 均拒绝）；非零常量须用 **cv 输入（input 2）或 legacy `value` 属性**且跳过 checker（`use_checker=False`）。`constant_value` 属性的模型会被 importer 拒绝（既有行为，未改）。
- 测试：新增 `tools/test_xmnpu_onnx_pad_rank4_modes.py` **49/49 PASS**（378 行，独立 numpy f16 参考、无 ReferenceEvaluator 依赖；全用例最大误差 **0.000976562**（链式 Conv2D f16 舍入；纯 pad 0），TOL_PAD=1e-6/TOL_CHAIN=1e-2；edge 对称/非对称/单侧/C=16,17/N=2；constant_value 1.5/-2.5/0.5/65504/-65504/0.1/value 属性 2.5/-3.25；constant0 含 N/C pad 与 reflect 回归；Conv2D→Pad→Relu、Conv2D→Pad(cval2.5)→Add；负例 N/C pad、负 pad、linear、reflect N pad、rank5、动态 shape）；`tools/test_xmnpu_lowering.py` 更新（`pad_edge_diag`/`pad_cval_diag` 改断言 N/C pad≠0 拒绝）后 **311/311 PASS**；`tools/test_xmnpu_onnx_pad1d_modes.py` 测试适配后 **120/120 PASS**（最大误差 0.009470）；`tools/test_xmnpu_onnx_pad1d.py` 65/65。
- 主机回归：`.tmp_flash_r107`（TMPDIR `.tmp_flash_r107`；fixtures `models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 仅临时只读 symlink、跑后删除；`models/reports/p4_robustness.json` 未变；全部 RC=0）：**36 测试脚本 + py_compile + QA 26/26 全绿**（39.7s，FAILS []）：pad_rank4_modes 49/49（0.000976562）、pad1d_modes 120/120（0.009470）、pad1d 65/65、lowering 311/311、IR 36/36、conv --local-only 9/9、p1_lowering_extra 65/65、conv_batch 15、conv1d 13、conv1d_batch 19、in1d 45、bn1d 41、reduce_ncl1d 460、prod1d 171、pool1d 148、pool1d_ext 139、gap1d 111（max_abs 0.000464）、gmp1d 76、globalmaxpool 86、io_ncl1d 52、softmax 25、resize 36、bcast 35（0.013078）、bcast_pos 40（0.011019）、slice1d 38、split1d 33、concat1d 32（纯 0，链式 0.00096488）、gemm_transa_dynamic 23/23（worst 0.006886）、gemm_transa 63、doc_counts 15/15、ulp_report 23/23（worktree 条件 SKIP；main ff 后真实 npz 23/23）、e2e_registry 5/5、e2e_model 29/29、p4_evidence 8/8、guard 209/209（failures=0 errors=0）、preflight 65/65；`py_compile` 0 err。
- 计数（最终 main 实测，`tools/xmnpu_doc_counts.py --json`）：根 `tools/*.py` **314**（基线 313 + 1 新测试）；根 `notes/*.md` **408** / `notes/` 顶层 **411** 文件（基线 406/409 + 2）；`git ls-files sdk/xmnpu` **867** files（基线 864 + 3）；字节见 `notes/xmnpu-p3-sdk-sync-20261228-r107.md` §6。
- 文档/SDK：新增 `notes/xmnpu-p3-sdk-sync-20261228-r107.md`、`notes/xmnpu-p1-pad4d-modes.md`（含 §5 R107 集成记录）；更新根 `README.md`、本文件 §161、`notes/xmnpu-v1-acceptance.md` 顶部 Round 107 注（口径不变）、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像新增 `tools/test_xmnpu_onnx_pad_rank4_modes.py`、`notes/xmnpu-p1-pad4d-modes.md`、`notes/xmnpu-p3-sdk-sync-20261228-r107.md`，更新 `tools/xmnpu_lowering.py`、`tools/xmnpu_ops.py`、`tools/test_xmnpu_lowering.py`、`tools/test_xmnpu_onnx_pad1d_modes.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-doc-count-tool.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`（`cmp` 字节一致）。
- 限制：仅 rank-4 NCHW、仅空间 H/W 轴（N/C pad 必须 0）、正 pad、静态 shape、f16；ONNX opset 13–17 不接受 `constant_value` 属性（用 cv 输入或 legacy `value`，需 `use_checker=False`）；**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为；验收口径/结论不变（Path C；验收 2 PASS、3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标）。

## §160 Round 106（2026-12-28）：Q13 P1 rank-3 NCL `[N,C,L]` Pad 主机 lowering 扩展 `mode=edge` 与 `constant_value!=0`（仅 L 轴）集成 + 文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`flash/integrate-r106`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r106`；TMPDIR `.tmp_flash_r106`），基线 main `74ab676`（Round 105 校准提交；含 R105 Q12 rank-3 NCL 长度轴 ReduceProd、R104 Q11 ReduceMean/Sum/Max/Min、R103 Q10 InstanceNormalization、R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 修复）；源分支 `qwen/pad-edge-const @ 80785a3`（父 `93e4195` = Round 104 校准提交，已在 main；1 commit，4 files +666/-29；源分支未含 R105 同步），**仅 cherry-pick `80785a3`**，无冲突自动合并 → worktree 提交 `09f192f`，**未带源分支基线历史**；diff vs `74ab676` 恰 **4 files +666/-29**（`tools/xmnpu_lowering.py` +90/-18、`tools/test_xmnpu_onnx_pad1d.py` +9/-7、新建 `tools/test_xmnpu_onnx_pad1d_modes.py` 492 行（120 项）、`notes/xmnpu-p1-pad1d.md` +75/-4）；保留 R104/R105 全部内容与既有 rank-4/NLC/rank-2 Pad 行为；IR registry 87、`LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论未改。
- 语义：ONNX `Pad`（opset 13–17）rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）**仅 L 轴、N/C pad=0** 扩展（Stage A 主机 lowering）：①`mode="edge"`：`edge_idx=[0]*pl0+arange(L)+[L-1]*pl1`，按 `_EDGE_K_MAX=32` 分 band（`bands=(OL+31)//32`）复用既有 `gather` 内核（`outer=N, D=L, inner=Cp, K=cnt`, `stats["gather_nodes"]+=1`）生成 `tmp`，再逐 batch `copy2d(tmp,out_buf, rows=cnt, copy=Cp, src_row=Cp, dst_row=Cp_out, src_off=n*cnt*Cp, dst_off=(n*OL+oy0)*Cp_out)`；上限 `N>60000 or bands*(N+1)>4096 → E_LOWERING`；②`mode="constant"` 且 `constant_value!=0`：有效区逐 batch copy2d，pad 区 `_materialize_scalar(cvf, max(pl0,pl1)*C)` 常量缓冲逐 batch `copy2d(scalar,out_buf, rows=pl0/pl1, copy=C, src_row=C, dst_row=Cp_out, ...)` 仅写有效通道 `C`，通道 padding `[C,Cp)` 保持 0；上限 `N>4096 or pl0+pl1>65535 → E_LOWERING`；`constant_value==0`/`reflect` 原路径与 rank-4/NLC/rank-2 Pad 逐字节不变；输出保持 ncl1d lifted-ready 元数据。
- fail-closed：edge/nonzero 带 N/C pad → `E_LOWERING`；rank-4 NCHW edge/nonzero、rank-3 NLC edge/nonzero、rank-2 edge/nonzero、rank-5、f64、动态 shape、负 pads、`constant_value` 多元素/f64 均结构化拒绝（`E_LOWERING`/`E_ATTR_VALUE`/`E_SHAPE_INFER`/`E_DTYPE`），不静默降级/错算；旧 `test_xmnpu_onnx_pad1d.py` 负例改为 pads 含 N/C pad 仍拒绝。
- 测试：`tools/test_xmnpu_onnx_pad1d_modes.py` **120/120 PASS**（独立 numpy fp32 参考 + ONNX ReferenceEvaluator 交叉验证 + `GC.interpret` 对拍、pad 区逐位；覆盖 C=5/8/16/17、L=1/3/7、N=2、非对称/单侧 pad、Conv1d→Pad→Relu/Add/BN1d 链、16 项 fail-closed 负例；全用例最大误差 **0.009470**，ATOL=2e-2）；`tools/test_xmnpu_onnx_pad1d.py` **65/65 PASS**；`py_compile` 通过。
- 主机回归（`.tmp_flash_r106/logs`，TMPDIR `.tmp_flash_r106`，全部 RC=0）：**30 测试脚本 + py_compile + QA 26/26 全绿**：pad1d_modes 120、pad1d 65、lowering 311、IR 36、conv1d 13、bn1d 41、p1_lowering_extra 65、reduce_ncl1d 460、prod1d 171、in1d 45、gap1d 111、gmp1d 76、conv_batch 15、conv1d_batch 19、pool1d 148、pool1d_ext 139、softmax 25、resize 36、globalmaxpool 86、io_ncl1d 52、gemm_transa_dynamic 23、gemm_transa 63、doc_counts 15/15、ulp_report 23/23、e2e_registry 5、e2e_model 29、p4_evidence 8、guard 209、preflight 65、QA 26/26；fixtures 仅临时只读 symlink、跑后删除；`models/reports/p4_robustness.json` 已还原。
- 计数（最终 main 实测）：根 `tools/*.py` **313**（基线 312 + 1 新测试）、根 `notes/*.md` **406** / `notes/` 顶层 **409** 文件、`git ls-files sdk/xmnpu` **864** files（基线 862 + 2 新文件：新测试 + 同步记录）；字节与主仓 disk/du 见 `notes/xmnpu-p3-sdk-sync-20261228-r106.md` §6。
- 同步：`notes/xmnpu-p3-sdk-sync-20261228-r106.md`（Round 106 同步记录；含复审要点/回归/计数/提交链）、根 `README.md` Round 106 节、`notes/xmnpu-v1-acceptance.md` 顶部 Round106 注、`notes/xmnpu-p1-pad1d.md` 集成记录、`notes/xmnpu-p4-doc-count-tool.md` 快照、`sdk/xmnpu/` 镜像（lowering、pad1d 测试、pad1d_modes 新测试、p1 笔记、同步记录、状态/验收/计数笔记、SDK README/CHANGELOG）。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。Pad edge/nonzero 为 P1 主机支持（仅 rank-3 NCL L 轴），未真机验证；验收口径不变（Path C）。

## §159 Round 105（2026-12-28）：Q12 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceProd 主机 lowering 集成 + 文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`flash/integrate-r105`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r105`；TMPDIR `.tmp_flash_r105`），基线 main `93e4195`（Round 104 校准提交；含 R104 Q11 rank-3 NCL 长度轴 ReduceMean/Sum/Max/Min、R103 Q10 InstanceNormalization rank-3 NCL 1-D、R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 修复等全部内容）；源分支 `qwen/reduceprod-ncl1d @ f0c6223`（父 `8a6af50` = Q11 源提交，基线 `6e0a8f5` = Round 102 同步提交，已在 main；源分支未含 R104 集成同步），**仅 cherry-pick `f0c6223`**；与 R104 后文件有 **2 处内容冲突**：`tools/xmnpu_lowering.py` 的 `LOWERING_OPS["ReduceProd"]` 行（取 Q12 版并保留 R103/R104 `InstanceNormalization` 行）与 `notes/xmnpu-p1-ncl1d-reduce.md` 末尾 R104 记录区（保留 Q12 内容/footer + R104 集成记录），解决后 → 提交 `c82736e`；**未带源分支基线历史**；diff vs `93e4195` 恰 **4 files +760/-42**（`tools/xmnpu_lowering.py` +8/-9、`tools/test_xmnpu_onnx_reduce_ncl1d.py` +12/-3、新建 `tools/test_xmnpu_onnx_reduceprod_ncl1d.py` 679 行/171 项、`notes/xmnpu-p1-ncl1d-reduce.md` +61/-30）；`LOWERING_OPS` 49、IR registry 87 不变；`xmnpu_ir.py`/importer/registry/reduce 原语 `xmnpu_ops.reduce`/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论未改；R104/R103/R102 全部内容保留（reduce_ncl1d 460/460、in1d 45/45、gemm_transa 63/63、gemm_transa_dynamic 23/23 worst `max_err=0.006886`）。
- 语义：ONNX `ReduceProd`（opset 13–17）rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）**长度轴** `axes=[2]`/`[-1]`、`keepdims=0/1` **Stage A 主机 lowering**：f16 输出、f32 累乘、静态、N≥1、C≥1、L≥1；复用 Q11 既有 `ncl1d` 分支与 `xmnpu_ops.reduce(..., "prod", outer=N, D=L, inner=Cp, dtype="f16")` 调用，与 Mean/Sum/Max/Min 及 rank-3 NCL GlobalMaxPool 同一原语；`keepdims=1` → 逻辑 `[N,C,1]`（ncl1d，物理 `[N,1,1,Cp]`，`ncl_logical_shape=(N,C,1)`，ready `_logical_override=(N,C,1,1)`）；`keepdims=0` → 逻辑 `[N,C]` rank-2 NC（物理 `[N,Cp]`，IO 只读 `:C`，padding 通道不泄入）；**padding 安全性关键**：`reduce_f16` 的 `_reduce_rows_inner`（`tools/xmnpu_ops.py:490`）按列独立归约，padding 列 `C..Cp-1` 零输入只产生不暴露的 padding 输出列（乘积 0），有效通道 `:C` 只读有效输入列、不被 padding 污染；通道轴 prod（归约 C，padding 零会乘入，要求 `C%16==0`）既有行为不变；Q11 的 `mode == "prod"` fail-closed 分支移除，`na != {2}` 诊断文案改 `for mean/sum/max/min/prod`，docstring NCL 条目补 prod 按列独立说明；`LOWERING_OPS["ReduceProd"]` strategy 文案追加 `rank-3 NCL length axis {2} (keepdims 0/1)`；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**。
- fail-closed：空 axes/全轴（omitted）ncl1d rank-3、`na != {2}`（C 轴 `{1}`、N 轴 `{0}`、多轴）→ `E_LOWERING`；lifted buffer layout/rank/H/W/C/Cp 不符 → `E_LOWERING`；`inner > MAX_DIM` → 既有 TMA row-stride 守卫 `E_LOWERING`；非 f16 `E_LOWERING`/`E_DTYPE`、动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`、越界 axes `E_ATTR_VALUE`/`E_SHAPE_INFER`；rank-3 NLC 走既有路径不改；不静默降级/错算。**限制**：仅长度轴 `{2}`/`{-1}`、仅 f16 静态、ReduceProd f32 累乘+f16 输出（IEEE 溢出→inf、下溢→0）、NCL 输入须来自 1-D 生产者（Conv1d/BN1d lift 的 ncl1d rank-4 buffer）；`keepdims=0` 输出 rank-2 NC；**仅主机 `interpret` 对拍，未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出；无新 ELF/kernel/ABI。
- 测试：`tools/test_xmnpu_onnx_reduceprod_ncl1d.py` **171/171 PASS**（独立显式 per-(n,c) 循环 numpy fp64 乘积参考，不依赖 ONNX Runtime；opset 13；覆盖 N=1/2、C=5/8/16/17、L=1/3/7/33、keepdims 0/1、`axes=[-1]` 等价、全零/负值/大值（f16 溢出 inf）/下溢 0、BN1d(identity/随机仿射)→ReduceProd、Conv1d(k=1/一般)→ReduceProd→Relu/Add rank-2 常量、BN1d→ReduceProd→Relu、IO 契约/channel_pad、padding 非污染断言、负例 9 项）；全用例最大误差 **0.0256348**（`bn_rand_prod_n2_c5_l33_kd1`，f16 舍入，非 bug；conv_add 0.000291377、conv_relu_prod 0.000357896、large_val 0、zero_prod 0.000469565）；旧测试 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 更新（+12/-3：`neg ReduceProd` 改断言 C 轴 `{1}` 仍拒绝）后仍 **460/460 PASS**；`py_compile` 通过。**主机回归 52 条目（51 测试脚本 + py_compile）+ QA 26/26 全 RC=0**（TMPDIR `.tmp_flash_r105`，日志 `.tmp_flash_r105/logs`；fixtures `models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 仅临时只读 symlink、跑后删除；`models/reports/p4_robustness.json` 已还原）：prod1d 171、reduce_ncl1d 460、in1d 45、bn1d 41、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d 148、pool1d_ext 139、gap1d 111、gmp1d 76、globalmaxpool 86、io_ncl1d 52、softmax 25、resize 36、slice 8、slice1d 38、split1d 33、bcast 35、bcast_pos 40、bcast_old 16、pad1d 65、concat1d 32、gemm_transa 63、gemm_transa_dynamic 23、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、ir 36、lowering 311、passes 35、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、doc_counts 15/15、e2e_registry 5、e2e_model 29、p4_evidence 8、compile 32、robustness 40、ops_kernels 8、ulp_report 23/23、ulp_accum PASS、ulp_phase1 PASS、layout_ops 30、ncl1d_act 23、checker 15/15、py_compile、QA 26/26。
- 计数（最终 main 实测）：根 `tools/*.py` **312**、根 `notes/*.md` **405** / `notes/` 顶层 **408** 文件、`git ls-files sdk/xmnpu` **862** files（基线 860 + 2 新文件）；字节与主仓 disk/du 见 `notes/xmnpu-p3-sdk-sync-20261228-r105.md` §6。
- 同步：`notes/xmnpu-p3-sdk-sync-20261228-r105.md`（Round 105 同步记录；含复审要点/回归/计数/提交链）、根 `README.md` Round 105 节、`notes/xmnpu-v1-acceptance.md` 顶部 Round105 注、`notes/xmnpu-p1-ncl1d-reduce.md` 集成记录、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像 `sdk/xmnpu/` 同步新增 lowering 新版本、新测试、旧测试更新、p1 笔记、同步记录与 README/CHANGELOG/状态/验收/计数笔记。**仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；验收口径不变（验收 2 PASS Path C、3/4 PARTIAL，Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL，真实模型真机 17 = 15 f16 + 2 int8，5 合成非 CNN 单列，tinyyolov3 非目标）。

## §158 Round 104（2026-12-28）：Q11 P1 rank-3 NCL `[N,C,L]` 长度轴 ReduceMean/Sum/Max/Min 主机 lowering 集成 + 文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`flash/integrate-r104`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r104`；TMPDIR `.tmp_flash_r104`），基线 main `1bd8b47`（Round 103 校准提交；含 R103 Q10 InstanceNormalization rank-3 NCL 1-D、R102 动态 Gemm `transA=1`、R101 Q8 计数工具与 ULP smoke 修复等全部内容）；源分支 `qwen/reduce-ncl1d-l@8a6af50`（基线 `6e0a8f5` = Round 102 同步提交，已在 main；源分支未含 R103），**仅 cherry-pick `8a6af50`** → 提交 `2fff43a`，自动合并无冲突；**未带源分支基线历史**；diff vs `1bd8b47` 恰 **3 files +822/-5**（`tools/xmnpu_lowering.py` +65/-5、新建 `tools/test_xmnpu_onnx_reduce_ncl1d.py` 641 行/460 项、新建 `notes/xmnpu-p1-ncl1d-reduce.md` 121 行）；`LOWERING_OPS` 49、IR registry 87 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论未改；R103/R102 全部内容保留（in1d 45/45、gemm_transa 63/63、gemm_transa_dynamic 23/23 worst `max_err=0.006886`）。
- 语义：ONNX `ReduceMean/ReduceSum/ReduceMax/ReduceMin`（opset 13–17）rank-3 **NCL** `[N,C,L]`（ncl1d lifted，物理 `NHWC [N,1,L,Cp]`，`Cp=align16(C)`）**长度轴** `axes=[2]`/`[-1]`、`keepdims=0/1` **Stage A 主机 lowering**：f16、静态、N≥1、C≥1、L≥1；复用既有 `xmnpu_ops.reduce`（`outer=N,D=L,inner=Cp`），与 rank-3 NCL GlobalMaxPool 同一原语；`keepdims=1` → 逻辑 `[N,C,1]`（ncl1d，物理 `[N,1,1,Cp]`，`ncl_logical_shape=(N,C,1)`，ready `_logical_override=(N,C,1,1)`）；`keepdims=0` → 逻辑 `[N,C]` rank-2 NC（物理 `[N,Cp]`，IO 只读 `:C`，padding 通道不泄入）；**Mean/Sum/Max/Min 四算子全部完成**；`_lower_reduce` 新增 `elif rank == 3 and r.get("ncl1d")` 分支，入口 rank-3 解包按 `ncl1d` 区分 NCL/NLC；`LOWERING_OPS` 四条 reduce strategy 文案追加 "rank-3 NCL length axis {2} (keepdims 0/1)"；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**。
- fail-closed：空 axes/全轴（omitted）ncl1d rank-3 → `E_LOWERING`；`na != {2}`（C 轴 `{1}`、N 轴 `{0}`、多轴）→ `E_LOWERING`；ReduceProd ncl1d → `E_LOWERING`（padding 零污染乘积）；lifted buffer layout/rank/H/W/C/Cp 不符 → `E_LOWERING`；`inner > MAX_DIM` → 既有 TMA row-stride 守卫 `E_LOWERING`；非 f16 `E_LOWERING`/`E_DTYPE`、动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`、越界 axes `E_ATTR_VALUE`/`E_SHAPE_INFER`；rank-3 NLC 走既有路径不改；不静默降级/错算。**限制**：仅长度轴 `{2}`/`{-1}`、仅 f16 静态、NCL 输入须来自 1-D 生产者（Conv1d/BN1d lift 的 ncl1d rank-4 buffer）；`keepdims=0` 输出 rank-2 NC；**仅主机 `interpret` 对拍，未真机验证，不得写 device proven**；未做训练/反向/动态 shape/多输出；无新 ELF/kernel/ABI。
- 测试：`tools/test_xmnpu_onnx_reduce_ncl1d.py` **460/460 PASS**（独立显式 per-(n,c) 循环 numpy fp32 参考，mean/sum float64 累加、max/min NaN 传播，不依赖 ONNX Runtime；opset 13；覆盖 N=1/2、C=5/8/16/17、L=1/3/7/33、keepdims 0/1、四算子、BN1d(identity/随机仿射)→Reduce、Conv1d(k=1/一般)→Reduce→Relu/Add rank-2 常量、`axes=[-1]` 等价、NaN 传播、IO 契约/channel_pad、padding 非污染断言、负例 9 项）；全用例最大误差 **0.00446606**（`conv_add`，Conv1d f16 舍入 + Reduce f32 累加）；分项 max：bn_id_mean 0.000488、bn_id_sum 0.00238、bn_id_max/min 0、bn_rand_mean 0.000513、bn_rand_sum 0.00162、bn_rand_max 0.000932、bn_rand_min 0.000629、conv_relu_mean 0.000528、conv_relu_sum 0.000316、bn_relu 0.000374、axes_-1 8.26e-05；负例全 fail-closed。**主机回归**（TMPDIR `.tmp_flash_r104`；fixtures `models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 仅临时只读 symlink、跑后删除；`models/reports/p4_robustness.json` 已 `git checkout --` 还原；全部 RC=0）：**52 条目（51 测试脚本 + py_compile）+ QA 26/26** = reduce_ncl1d 460、in1d 45、bn1d 41、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d 148、pool1d_ext 139、gap1d 111、gmp1d 76、globalmaxpool 86、io_ncl1d 52、softmax 25、resize 36、slice 8、slice1d 38、split1d 33、bcast 35、bcast_pos 40、bcast_old 16、pad1d 65、concat1d 32、gemm_transa 63、gemm_transa_dynamic 23、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、ir 36、lowering 311、passes 35、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、doc_counts 15/15、e2e_registry 5、e2e_model 29、p4_evidence 8、compile 32、robustness 40、ops_kernels 8、ulp_report 23/23、ulp_accum PASS、ulp_phase1 PASS、layout_ops 30、ncl1d_act 23、checker 15/15、py_compile、QA 26/26。
- 计数（最终 main 实测）：根 `tools/*.py` **311**、根 `notes/*.md` **404** / `notes/` 顶层 **407** 文件、`git ls-files sdk/xmnpu` **860** files（基线 857 + 3 新文件）；字节与主仓 disk/du 见 `notes/xmnpu-p3-sdk-sync-20261228-r104.md` §6。
- 同步：`notes/xmnpu-p3-sdk-sync-20261228-r104.md`（Round 104 同步记录；含复审要点/回归/计数/提交链）、根 `README.md` Round 104 节、`notes/xmnpu-v1-acceptance.md` 顶部 Round104 注、`notes/xmnpu-p1-ncl1d-reduce.md` 集成记录、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像 `sdk/xmnpu/` 同步新增 lowering 新版本、新测试、p1 笔记、同步记录与 README/CHANGELOG/状态/验收/计数笔记。**仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；验收口径不变（验收 2 PASS Path C、3/4 PARTIAL，Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL，真实模型真机 17 = 15 f16 + 2 int8，5 合成非 CNN 单列，tinyyolov3 非目标）。

## §157 Round 103（2026-12-28）：Q10 P1 InstanceNormalization rank-3 NCL（1-D）主机 lowering 集成 + 文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`flash/integrate-r103`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r103`；TMPDIR `.tmp_flash_r103`），基线 main `6e0a8f5`（Round 102 同步提交；含 R99 常量 A transA=1、R100 Q7、R101 Q8 计数工具与 ULP smoke 修复、R102 动态 Gemm transA=1 等全部内容）；源分支 `qwen/instancenorm1d@f9d91de`（基线 `2b59136` = Round 101 校准提交，已在 main；源分支未含 R102），**仅 cherry-pick `ca1d7e2`（lowering）与 `f9d91de`（tests+notes）** → 提交 `5d8b0b2`、`c7e027b`，自动合并无冲突；**未带源分支基线历史**；diff vs `6e0a8f5` 恰 **3 files +970/-30**（`tools/xmnpu_lowering.py` +172/-30、新建 `tools/test_xmnpu_onnx_instancenorm1d.py` 694 行/45 项、新建 `notes/xmnpu-p1-ncl1d-instancenorm.md` 104 行）；`LOWERING_OPS` 49、IR registry 87 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/ABI/guard/preflight/阈值/默认行为/模型注册表结论未改。
- 语义：ONNX `InstanceNormalization`（opset 13–17 推理）rank-3 **NCL** `[N,C,L]`（1-D，H=1）**Stage A 主机 lowering**：f16、静态 shape、`N>=1`、单输出、`scale`/`B` 常量 rank-1 `[C]` 且 dtype 与输入一致、`epsilon` 默认 1e-5；输出逻辑 `[N,C,L]`、物理 `NHWC [N,1,L,Cp]`（`Cp=align16(C)`）。**复用 rank-4 路径**：`_init_state` 的 rank-3 `ncl_lift` 消费者元组追加 `InstanceNormalization`（8 者），rank-3 IN 图输入 lift 到 rank-4 `[N,C,1,L]` 后在 lifted NHWC buffer 上以 `H=1, W=L` 调用既有 `xmnpu_ops.instance_norm_f16`（per-(n,c) 归约仅依赖空间维，`H*W=L` 与 1-D 一致；实测 rank-3 与 rank-4 物理输出逐位一致 0.0）；提取共享 `_instance_norm_channel_const`（原 rank-4 闭包，错误码/消息逐字节不变）、新增 `_ncl_operand_ready_for_in`（接受 lifted rank-4 `[N,C,1,L]` 与 rank-3 GAP 输出 `[N,C,1]`，拒绝 NLC rank-3）与 `_lower_instance_norm_ncl1d`（`out_shape==in_shape`、`N,C,L>=1`、`epsilon` 非有限或 `<=0` → `E_LOWERING`、`Cp=_align(C)`、**超限守卫 `N*L*Cp > 512*65535` → `E_LOWERING`**、emit `instance_norm_f16(..., N, C, 1, L, epsilon=eps, scale=..., bias=..., cp=Cp, dtype="f16")`、ready 注册 `{"rank":4,"N","H":1,"W":L,"C","Cp","logical_shape":(N,C,1,L),"ncl1d":True,"ncl_logical_shape":(N,C,L)}`、`stats["instance_norm_ops"]+=1`）；`_lower_instance_norm` 开头 rank-3 分发，**rank-4 NCHW 路径逐字节不变**；**无新 kernel/ELF/runtime/plan ABI/guard/preflight/阈值/默认行为变更**。
- fail-closed：rank-2 `E_SHAPE_INFER`（importer）、rank-5 `E_LOWERING`、NLC rank-3 `E_LOWERING`（hint 改写 NCL）、动态 shape `E_DYNAMIC_SHAPE`/`E_GRAPH`、非 float `E_LOWERING`、scale/B 长度 `E_SHAPE_INFER`/dtype `E_DTYPE`、非常量 scale/B `E_LOWERING`、epsilon<0 `E_ATTR_VALUE`、epsilon<=0 或非有限 `E_LOWERING`、输出 shape 不符 `E_SHAPE_INFER`、超限 `E_LOWERING`。**限制**：仅 Stage A 主机 lowering（`interpret` 对拍），**未真机验证，不得写 device proven**；scale/B 必须常量；NLC rank-3 不支持；C 无显式上限（受 dense-cvt 总量守卫约束）；未做训练/反向/动态 shape/多输出；与 rank-4 IN 既有约束一致。
- 测试：`tools/test_xmnpu_onnx_instancenorm1d.py` **45/45 PASS**（独立 numpy fp32 参考 + onnx ReferenceEvaluator 对拍，atol/rtol 2e-2，固定种子 20261228；总体最大误差 `3.906e-3`，rank-3 vs rank-4 逐位一致 0.0；正例含 N=1/2、C=5/8/16/17、Cp>C padding、多种 epsilon/L、f16 图输入、极端/负值、Conv1d→IN→Relu/Add/BN1d 链、GAP rank-3→IN（L=1）、IN→IN、pack/unpack；负例覆盖全部门禁）。**主机回归**（TMPDIR `.tmp_flash_r103`；fixtures `models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 仅临时只读 symlink、跑后删除；`models/reports/p4_robustness.json` 已 `git checkout --` 还原；全部 RC=0）：**51 条目（50 测试脚本 + py_compile）+ QA 26/26** = in1d 45、bn1d 41、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d 148、pool1d_ext 139、gap1d 111、gmp1d 76、globalmaxpool 86、io_ncl1d 52、softmax 25、resize 36、slice 8、slice1d 38、split1d 33、bcast 35、bcast_pos 40、bcast_old 16、pad1d 65、concat1d 32、gemm_transa 63、gemm_transa_dynamic 23、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、ir 36、lowering 311、passes 35、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、doc_counts 15/15、e2e_registry 5、e2e_model 29、p4_evidence 8、compile 32、robustness 40、ops_kernels 8、ulp_report 23/23（worktree SKIP；main 真实多 key npz 环境 23/23）、ulp_accum PASS、ulp_phase1 PASS、layout_ops 30、ncl1d_act 23、checker 15/15、py_compile、QA 26/26。
- 计数（最终 main 实测）：根 `tools/*.py` **310**、根 `notes/*.md` **402** / `notes/` 顶层 **405** 文件、`git ls-files sdk/xmnpu` **857** files（基线 854 + 3 新文件）；字节与主仓 disk/du 见 `notes/xmnpu-p3-sdk-sync-20261228-r103.md` §6。
- 同步：`notes/xmnpu-p3-sdk-sync-20261228-r103.md`（Round 103 同步记录；含复审要点/回归/计数/提交链）、根 `README.md` Round 103 节、`notes/xmnpu-v1-acceptance.md` 顶部 Round103 注、`notes/xmnpu-p1-ncl1d-instancenorm.md` 集成记录、`notes/xmnpu-p4-doc-count-tool.md` 快照；SDK 镜像 `sdk/xmnpu/` 同步新增 lowering 新版本、新测试、p1 笔记、同步记录与 README/CHANGELOG/状态/验收/计数笔记。**仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；验收口径不变（验收 2 PASS Path C、3/4 PARTIAL，Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL，真实模型真机 17 = 15 f16 + 2 int8，5 合成非 CNN 单列，tinyyolov3 非目标）。

## §156 Round 102（2026-12-28）：Q9 P1 Gemm rank-2 transA=1 动态 A 主机 lowering 集成 + SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`flash/integrate-r102`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r102`；TMPDIR `.tmp_flash_r102`），基线 main `2b59136`（Round 101 校准提交；含 R99 Gemm transA=1 常量 A、R100 Q7、R101 Q8 计数工具与 ULP smoke 测试修复等全部内容）；源分支 `qwen/gemm-transa-dyn@7f05794`（父 `cacf090` = R99 校准提交，已在 main；未含 R100/R101），仅 cherry-pick `7f05794` → 提交 `e84533a`，无冲突；**未带源分支基线历史**；Q9 diff 恰 3 files +589/-22（`tools/xmnpu_lowering.py` +86/-22、新建 `tools/test_xmnpu_onnx_gemm_transa_dynamic.py` 402 行（23 项）、`notes/xmnpu-p1-matmul-batch.md` +101/-0）；IR registry 87、`LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为/模型注册表结论未改。
- 语义：Gemm `transA=1` 新增**动态 A**（图输入、或上游 op（Add/Mul 等）输出；逻辑 shape `[K,M]`、f16、静态、rank-2）× 常量 B `[K,N]`（transB=0）或 `[N,K]`（transB=1）→ 输出 `[M,N]` f16；alpha/beta/C 广播与转置规则与 transA=0/常量 transA=1 一致。动态 A 先 `_ensure_ready` 取 ready rank-2 buffer `[N=K, Cp=_align(M)]`，lowering 生成**每输出行 1 个 copy2d 节点、共 M 个**，转置物化为物理 `[M, Cp=_align(K)]` f16（零初始化 scratch 保证通道 padding `K..Cp-1` 为 0，并补全 `out_bytes`），随后复用既有 rank-2 Gemm/1x1-conv GEMM 路径（`stats["gemm_fused_conv"] >= 1`）；**无新 kernel/ELF/runtime/ABI**。常量 A 路径、transA=0 Gemm/MatMul、legacy IR 不变。
- fail-closed：动态 A 非 rank-2 → `E_LOWERING`（"transA=1 dynamic A must be rank-2 [K,M]"；常量 A 非 rank-2 仍 `E_SHAPE_INFER`）；f32/f64 动态 A → `E_LOWERING`（"must be f16..."; hint 改常量 A 或 f16 动态 A）；view 操作数 → `E_LOWERING`（"has view kind ...; dynamic transA=1 requires a materialized rank-2 [K,M] f16 buffer"）；ready buffer 布局不符 → `E_LOWERING`（"is not a materialized rank-2 [K=..., M=...] f16 buffer"）；动态 A shape 与输出所需 `[K,M]` 不符 → `E_SHAPE_INFER`；动态 B、`transA∉{0,1}`、非法 C → 既有结构化诊断；rank-3/4 动态 A 在导入期 `E_SHAPE_INFER`；不静默把 transA=1 当 0。**限制**：仅 rank-2 Gemm；动态 A 仅 f16 rank-2 物化 buffer（图输入/上游 op 输出，不支持 view/转置链）；物化引入 **O(M) 个 copy2d 节点**（M 大时节点数线性增长）；**仅主机 `interpret` 对拍，未真机验证，不得写 device proven**。
- 测试：`tools/test_xmnpu_onnx_gemm_transa_dynamic.py` **23/23 PASS**（worst positive `max_err=0.006886`，atol/rtol 2e-2；1 参考自校验（显式 fp64 循环 == numpy-matmul == ReferenceEvaluator）+ 14 正例（M=1/2/3/5、K=1/3/16（对齐/非对齐）、N=1/4/16、transB=0/1、alpha/beta、C omit/vec/scalar/full/row1/rowm、A 来源图输入 input 与上游 Add/Mul）+ 8 负例 fail-closed）。
- 主机回归（TMPDIR `.tmp_flash_r102`；fixtures `models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 仅临时只读逐文件 symlink、跑后删除；`models/reports/p4_robustness.json` 已 `git checkout --` 还原；全部 RC=0）：**50 条目（49 测试脚本 + py_compile）** = gemm_transa_dynamic 23/23、gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、doc_counts 15/15、ulp_report 23/23（worktree SKIP）/23/23（main 真实多 key npz，含 R101 修复保持）、e2e_registry 5、e2e_model 29、p4_evidence 8、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、softmax 25、resize 36、slice1d 38、split1d 33、bcast 35、bcast_pos 40、pad1d 65、concat1d 32、layout_ops 30、compile 32、robustness 40、ops_kernels 8、QA 26/26；另附加 checker 15/15、ncl1d_act 23、pool1d_ext 139、slice 8、bcast_old 16。
- 计数（最终 main 实测，`tools/xmnpu_doc_counts.py --json`）：根 `tools/*.py` **309**（基线 `2b59136` 308 + 1 新测试）；根 `notes/*.md` **400**（399 + 本同步记录），`notes/` 顶层共 **403** 文件（402 + 1）；`git ls-files sdk/xmnpu` **854** files（基线 852 + 2 新文件：新测试 + 本同步记录；更新 lowering/p1-matmul 笔记/toolchain/acceptance/README/CHANGELOG 与计数工具笔记）；tracked 字节与 `du -sb`、主仓 ff 后实测（find/du/git status clean）见 `notes/xmnpu-p3-sdk-sync-20261228-r102.md` §6（基线 R101 主仓 find 1,584/299,725,238 B、du 299,792,186 B）。
- 文档/SDK：README Round 102 节、本文件 §156、`notes/xmnpu-v1-acceptance.md` 顶部 Round102 注（口径不变）、`notes/xmnpu-p3-sdk-sync-20261228-r102.md`、`notes/xmnpu-p4-doc-count-tool.md`（示例快照按 R102 实测更新，工具语义不变）、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；SDK 镜像新增 `tools/test_xmnpu_onnx_gemm_transa_dynamic.py`、`notes/xmnpu-p3-sdk-sync-20261228-r102.md`，更新 `tools/xmnpu_lowering.py`、`notes/xmnpu-p1-matmul-batch.md`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-p4-doc-count-tool.md`。
- 验收结论不变（沿用 R100/ULP Path C）：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

## §155 Round 101（2026-12-28）：Q8 文档计数校验工具集成 + ULP smoke 测试环境缺陷修复 + SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`flash/integrate-r101`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r101`；TMPDIR `.tmp_flash_r101`），基线 main `a9fd0a8`（Round 100 校准提交；含 Q7 校验脚本/记录与 R99 计数更正等全部内容）；源分支 `qwen/doc-count-tool@754768c`（父 `4776ac4`），只 cherry-pick `4776ac4`（新增 `tools/xmnpu_doc_counts.py` 488 行 + `tools/test_xmnpu_doc_counts.py` 401 行（15 项），提交 `34d04aa`）与 `754768c`（新增 `notes/xmnpu-p4-doc-count-tool.md` 172 行，提交 `55b4f3e`）；无冲突；**未带源分支基线历史**；Q8 diff 恰 3 files +1061/-0；未改 `xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为/模型注册表结论。
- 计数工具：`tools/xmnpu_doc_counts.py`（仅标准库、**严格只读**）分口径输出 `tools_top_level_py`、`notes_md`、`notes_top_level_files`、`sdk_xmnpu.tracked`（git 索引）/`disk`（磁盘递归含 ignored）/`du`（含目录 inode），每字段标注 `source`；`--json`/`--root`/`--extra-dir`/`--expected`，退出码 0/1/2；无 git/du 时 `unavailable` 不猜测；不写文件/不刷新索引/不产生 `__pycache__`；测试 `test_xmnpu_doc_counts.py` **15/15 PASS**（含只读前后哈希不变与临时 git repo tracked<disk）。
- Q8 笔记计数修正：`notes/xmnpu-p4-doc-count-tool.md` 示例快照原为旧值（394 md/397 files、tools 306、sdk 843/21,122,176 B、du 21,163,476 B），按 R101 实测更新（399 md/402 files、tools 308、sdk tracked 852 等）并保留“活仓库会变”提示；工具语义不变；Q8 完成消息 `notes_md=394` 为旧快照。
- **ULP smoke 测试环境缺陷修复（仅测试健壮性，非产品语义/验收变化；提交 `97fb042`，1 file +41/-4）**：`tools/test_xmnpu_ulp_report.py::test_real_repo_smoke` 原取 `found[0]` 且不带 `--npz-key`；main 首个候选 `artifacts/xmnpu/fsr402_scale/ref_480x360_seed0.npz` 为 30-key npz（含 `input`/`output`/`passNN`/`meta`），CLI 按原语义返回 `rc=2`（`npz_ambiguous_key`），致 main 上 R100 该测试 1/23 失败；worktree `artifacts` 为 symlink、`os.walk` 不跟随故此前 SKIP 未暴露。修复：逐候选尝试，`.npz` 确定性选 key（`input` 优先，否则字典序首个），仅多 key 传 `--npz-key`，非 float/空/不可读跳过，无合格候选明确 SKIP；自对拍仍断言 `status=="ok"`、`max_ulp==0`。**未改 `tools/xmnpu_ulp_report.py` CLI 主逻辑**（多 key 无 `--npz-key` 仍 `rc=2`）；严格 ULP 诊断结论/Path C 口径不变。验证：main 真实环境（有 npz）**23/23 PASS**（`INFO real_repo_smoke: multi-key npz ref_480x360_seed0.npz -> --npz-key input`）；worktree 无 npz 时 `SKIP` 且 **23/23 PASS**。
- 主机回归（TMPDIR `.tmp_flash_r101`；fixtures `models/prepared` 23、`models/golden` 27、`tools/fsr4/tests` 4 仅临时只读逐文件 symlink、跑后删除；`models/reports/p4_robustness.json` 已 `git checkout --` 还原；全部 RC=0）：**48 条目（47 测试脚本 + py_compile）= doc_counts 15/15、checker 15/15、gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、QA 26/26、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、bcast_old 16、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23（worktree SKIP）/23（main 真实 npz）、e2e_registry 5、e2e_model 29**。
- 计数（worktree 实测，同步后）：根 `tools/*.py` **308**（基线 `a9fd0a8` 306 + Q8 2）；根 `notes/*.md` **399**（397 + Q8 笔记 + 本同步记录），`notes/` 顶层共 **402** 文件（400 + 2）；`git ls-files sdk/xmnpu` **852** files（基线 848 + 4 新文件：Q8 工具 2 + Q8 note + 本同步记录）；tracked 字节与 `du -sb`、主仓 ff 后实测（find/du/git status clean）见 `notes/xmnpu-p3-sdk-sync-20261228-r101.md` §6（基线 R100 主仓 find 1,580/299,646,478 B、du 299,713,220 B）。
- 文档/SDK：README Round 101 节、本文件 §155、`notes/xmnpu-v1-acceptance.md` 顶部 Round101 注（口径不变）、`notes/xmnpu-p3-sdk-sync-20261228-r101.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；SDK 镜像新增 `tools/xmnpu_doc_counts.py`、`tools/test_xmnpu_doc_counts.py`、`notes/xmnpu-p4-doc-count-tool.md`（计数修正）、`notes/xmnpu-p3-sdk-sync-20261228-r101.md`，更新 `tools/test_xmnpu_ulp_report.py`、`notes/xmnpu-toolchain-status.md`、`notes/xmnpu-v1-acceptance.md`。
- 验收结论不变（沿用 R100/ULP Path C）：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

## §154 Round 100（2026-12-28）：Q7 设备队列证据整理集成（只读校验脚本 + 12-26 复跑记录；非新设备实验）、R99 计数笔误更正与文档/SDK 同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`flash/integrate-r100`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r100`；TMPDIR `.tmp_flash_r100`），基线 main `cacf090`（Round 99 校准提交；含 R99 Gemm transA=1 等全部内容）；源分支 `qwen/device-evidence@30dd68d`（父 `ab95628`，再父 `c626990` = R98 校准，未含 R99），只 cherry-pick `ab95628`（新增 `tools/check_device_queue_evidence.py` 245 行，提交 `1e43bba`）与 `30dd68d`（新增 `notes/xmnpu-p4-device-rerun-20261226.md` 160 行，提交 `0172002`）；无冲突；**未带源分支基线历史**；Q7 diff 恰 2 files +405/-0；无其它源码/测试/配置改动，未改 `xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight/阈值/默认行为/模型注册表结论。
- **性质：Q7 是既有 2026-12-26 设备队列复跑证据的整理记录，不是新设备实验。** 证据源 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_device_queue/` 全程只读未改；本轮未重跑设备、未触 adb/su/NPU/重启、未写新设备结论；不得写 device proven。
- 校验脚本：`tools/check_device_queue_evidence.py`（仅标准库、只读）核对 `.tmp_device_queue/` 15 模型 plan sha256/bytes/tile_backend 与 `tools/xmnpu_p4_queue.py` 的 `PLAN_REGISTRY`、device_compare 与 12-22 旧队列报告、健康/退出码/bench；`--evidence-dir/--repo/--old-report/--old-bench` 默认值；RC=0 实测 **15/15 PASS**（plan sha/bytes/tile 与冻结注册表一致、device_compare 与旧队列 15/15 一致、健康 47 条 ok/root_uid_0、boot_id 唯一、QUEUE_EXIT=0、bench 正常）。
- Q7 记录限制全部保留：**int8 2 模型不在队列且存在 dry_run 口径冲突**（主报告 `mode=dry_run`/`status=fail`/`precision=f32` vs `models.json` e2e 标 `status=pass`/`mode=device` 引 12-23 证据，如实并存不裁决）；**5 个 synthetic 非 CNN 模型单列**不在本队列；**编译 HEAD/commit 未记录**（结果/报告无 git 字段，仅 md 文字开始 `b1a913c` 结束 `08c47f2`）；**`preflight_summary.json` `plan_sha256` 为 null、`sha_match=false`**（实际 sha 断言在 preflight log/设备报告 15/15 一致）；未做快照门禁；新报告未入库 `models/reports/`。Q7 证据仅支持 15 f16 模型单次窗口 fresh 编译 + 真机 pass、plan 与 12-22 冻结注册表逐字节一致。
- **R99 计数笔误更正（非验收结论变化）**：`notes/xmnpu-p3-sdk-sync-20261228-r99.md` §6（及 SDK 镜像）原写根 `tools/*.py` 348（基线 `c626990` 347），实测 main 顶层 = **305**（基线 304，R99 新增 `test_xmnpu_onnx_gemm_transa.py`）已改 305/304 并加更正说明；R99 notes 395 md / 398 files 与 `git ls-files sdk/xmnpu` 845 / 21,182,197 B 实测不变；仅计数笔误更正，不改验收口径/证据结论。
- 主机回归（TMPDIR `.tmp_flash_r100`；fixtures `models/prepared`/`models/golden`/`tools/fsr4/tests` 仅临时只读逐文件 symlink、跑后删除；`models/reports/p4_robustness.json` 已 `git checkout --` 还原；全部 RC=0）：**47 条目（46 测试脚本 + py_compile）= checker 15/15、gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、QA 26/26（36.8s，FAILS []）、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、bcast_old 16、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23/23（临时根单数组 npz，`test_real_repo_smoke` 已实际运行）、e2e_registry 5、e2e_model 29**；任务清单中的 `test_xmnpu_p4_evidence_matrix.py` 仓库不存在，对应 8 项回归为 `test_xmnpu_p4_evidence.py` 8/8 已覆盖。
- 计数（worktree 实测）：根 `tools/*.py` **306**（基线 `cacf090` 305 + checker 1）；根 `notes/*.md` **397**（395 + Q7 note + R100 sync note），`notes/` 共 **400** 文件（398 + 2）；`git ls-files sdk/xmnpu` **848** files / **21,233,115** B；`du -sb sdk/xmnpu` **21,274,735** B；worktree `find sdk/xmnpu -type f` 848；主仓 ff 后实测见同步记录 §6。
- 文档/SDK：README Round 100 节、本文件 §154、`notes/xmnpu-v1-acceptance.md` 顶部 Round100 注（口径不变）、`notes/xmnpu-p3-sdk-sync-20261228-r100.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；SDK 镜像新增 `tools/check_device_queue_evidence.py`、`notes/xmnpu-p4-device-rerun-20261226.md`、`notes/xmnpu-p3-sdk-sync-20261228-r100.md`，更新 `notes/xmnpu-p3-sdk-sync-20261228-r99.md`、toolchain/acceptance 镜像。
- 验收结论不变（沿用 R99/ULP Path C）：验收 2 PASS（Path C 口径）、验收 3/4 PARTIAL；Gate M1 PASS；Gate M4 项1 PASS、项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8、5 合成非 CNN 单列、tinyyolov3 非目标。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven。**

## §153 Round 99（2026-12-28）：P1 Gemm transA=1 常量 A 主机 lowering 集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`flash/integrate-r99`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r99`），基线 main `c626990`（Round 98 校准提交 = `b136f42` Q5 Pool1d 扩展 + `2fff8d9` R98 集成 + 校准；含 R98 Pool1d dilation/ceil 全部内容）；源分支 `qwen/gemm-transa@064c664`（基于 `69212df`），仅 cherry-pick `2a0ee21`（lowering：`_attr_bool01` + Gemm 常量 A transA=1 物化 A^T，提交 `9a5803e`）与 `064c664`（新 `tools/test_xmnpu_onnx_gemm_transa.py` 63 项 + `notes/xmnpu-p1-matmul-batch.md` 追加，提交 `6509f04`）；无冲突；**未带源分支基线历史**；diff vs `c626990` 3 files +656/-20（`tools/xmnpu_lowering.py` +79/-20、`tools/test_xmnpu_onnx_gemm_transa.py` 477 行新建、`notes/xmnpu-p1-matmul-batch.md` +100/-0）；IR registry 87 / `LOWERING_OPS` 49 不变；`LOWERING_OPS["Pool"]` 与 R98 Pool1d 改动保留；`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight 未改。
- 语义：`transA=1` **仅 rank-2 Gemm、A 必须常量**（initializer/Constant/常量折叠子图）、A shape `(K,M)` → 物化 `A^T` 为物理 NLC rank-2 f16 缓冲 `[M,_align(K)]`（通道零填充、`_hex_buf` 内容寻址）并**复用现有 rank-2 Gemm/1x1 conv GEMM 路径**（`stats["gemm_fused_conv"] >= 1`、输出 NC）；`alpha` 作用权重（与 transA=0 f16 舍入语义一致），`beta`/`C` 支持矩阵（omit/scalar/[N]/[1,N]/[M,N]/[M,1]）与 transA=0 对齐；`_attr_bool01` 严格 bool 整型读取（0/1、bool/False/True 接受，缺省 0，2/-1/1.0/"1"/None/tuple/list → `E_ATTR_VALUE`，绝不静默当 0/1）；importer 已先拒绝 transA/transB 非 0/1（`E_ATTR_VALUE`，`must be 0 or 1`）。
- 限制/fail-closed：动态 A + `transA=1` → `E_LOWERING`（hint：常量折叠主机侧 Transpose 或 `[M,K]` + transA=0；动态 C 同拒）；常量 A 非 rank-2 / K 不匹配 / 不可广播 C / M==1 scalar C → `E_SHAPE_INFER`（防御）；**rank-3 batched Gemm transA=1 在 importer 即 `E_SHAPE_INFER`**（`Gemm requires 2-D A and B (use MatMul for batched inputs)`；transA=0 同，行为不变）；**transA=0 Gemm/MatMul 与 legacy IR 不变**：`mlp_tabular`/`mnist`/`mobilenetv2`/`googlenet`/`efficientnet_lite4` 5 模型 `lower_graph(precision="f16").legacy_ir` 与基线 `c626990` 逐字节一致（shas 见同步记录 §4）；仅 rank-2 Gemm 支持 transA=1，未真机验证。
- 测试：新增 `tools/test_xmnpu_onnx_gemm_transa.py`（477 行）**63/63 PASS**（正例 26 组、负例 9 组、`_attr_bool01` 单元、参考自校验；对拍 ONNX ReferenceEvaluator + 独立 numpy 显式 fp64 循环，实测最大误差 0.01023，atol/rtol 2e-2，参考自校验 worst 4.768e-07）；`tools/test_xmnpu_lowering.py` 311/311、IR 36/36、passes 35/35、gemm_rank2_m 46/46、matmul_rank2_m 24/24、matmul_batch 19/19。
- 主机回归（TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r99`；fixtures `models/prepared`/`models/golden`/`tools/fsr4/tests` 仅临时只读逐文件 symlink、跑后删除；全部 RC=0）：py_compile + 44 脚本共 45 条目：gemm_transa 63、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、IR 36、passes 35、lowering 311、guard 209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、QA 26/26（37.0s，FAILS []）、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40（写回 `models/reports/p4_robustness.json` 已 `git checkout --` 还原）、ops_kernels 8、p4_evidence 8、ulp_report 23/23（临时根单数组 npz，`test_real_repo_smoke` 实际运行 PASS，文件已删）、e2e_registry 5、e2e_model 29；另附加 `test_xmnpu_bcast.py` 16/16。批量日志中 convtranspose 首行 RC=2 系脚本路径笔误（误写 `test_xmnpu_onnx_convtranspose.py`），用实际文件 `tools/test_xmnpu_convtranspose.py` 补跑 33/33 RC=0。
- 限制：**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；仅 rank-2 Gemm、A 必须常量；动态 A transA=1 fail-closed；rank-3 batched Gemm transA=1 fail-closed；transA=0 Gemm/MatMul 不变；无新 ELF/kernel/ABI/guard/阈值/默认行为/验收口径变更。
- 文档/SDK：README、本文件 §153、`notes/xmnpu-v1-acceptance.md` 顶部 Round99 注（口径不变）、`notes/xmnpu-p1-matmul-batch.md` 集成记录、`notes/xmnpu-p3-sdk-sync-20261228-r99.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；SDK 镜像 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_gemm_transa.py`、`notes/xmnpu-p1-matmul-batch.md`、`notes/xmnpu-p3-sdk-sync-20261228-r99.md`、toolchain/acceptance 镜像；计数校准见同步记录 §6。

## §152 Round 98（2026-12-28）：P1 rank-3 NCL Pool1d dilation/ceil_mode 主机 lowering 集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 分支/基线：`flash/integrate-r98`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r98`），基线 main `69212df`（Round 97 校准）；仅 cherry-pick `qwen/pool1d-ext@75814b7`（父 `6c571b5`）；4 files +693/-32（`tools/xmnpu_lowering.py` +65/-19、`tools/test_xmnpu_onnx_pool1d.py` +36/-13、`tools/test_xmnpu_onnx_pool1d_ext.py` 499 行新建、`notes/xmnpu-p1-ncl1d-pool-ext.md` 93 行新建）；无冲突；提交 `b136f42`（随后文档/SDK 同步与计数校准提交）；未带源分支基线历史；IR registry 87 / `LOWERING_OPS` 49 不变；`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight 未改。
- 语义（rank-3 NCL `[N,C,L]` f16）：`MaxPool` 支持 `dilation>1` 与 `ceil_mode=1`（含组合）；`AveragePool` 支持 `ceil_mode=1`（**AveragePool 无 `dilations` 属性**，ONNX checker 直接拒绝，语义不适用）；仅经 gather+tile fallback；`_pool_common_1d` 移除拒绝门禁并按 ONNX 规则推断 OW（ceil 边界 `if (OL-1)*S >= L+pl: OL-=1`；`num<0`/`OL<1` → `E_SHAPE_INFER`）；`_lower_pool` rank-3 读取 dil/ceil、rank-4 恒 dil=1/ceil=0（2D 逐字节不变）；kc-asm `xmnpu_kernels_pool` 路径仅 `dil==1 and ceil_mode==0` 使用，否则回退 fallback（非静默误算）；`_pool_fallback` 新增 dil 参数 + tail padding + `kw*dil` 索引，dil=1/ceil=0 时 tail=0 逐字节不变；AveragePool `avg_scale_pos` 改为 dilation/ceil 感知（零有效窗口仍拒绝）。
- 复审：rank-4 2D pool `dilation!=1`/`ceil_mode!=0` 仍 fail-closed（`_pool_common` 未改），12 例 rank-4 2D 与 rank-3 标准路径 plan md5 与基线 `69212df` 逐项一致；AveragePool+dilations 由 ONNX checker 拒绝；`eff_k>L+pl+pr` → `E_SHAPE_INFER`；输入非 f16/f32/rank!=3/非 lifted NCL 既有门禁不变；`tools/test_xmnpu_onnx_pool1d.py` 旧负例 `dilation=2`/`ceil_mode=1` 改为正例（144→148）。
- 测试：新增 `tools/test_xmnpu_onnx_pool1d_ext.py`（499 行）**139/139 PASS**，对拍 ONNX ReferenceEvaluator + 独立 numpy，最大误差 0.000890（ATOL 2e-2）；`tools/test_xmnpu_onnx_pool1d.py` **148/148 PASS**；`tools/test_xmnpu_lowering.py` 311/311。
- 主机回归（TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r98`；fixtures 仅临时只读 symlink、跑后删除；全部 RC=0）：py_compile；pool1d_ext 139、pool1d 148、lowering 311、conv1d 13、gap1d 111、gmp1d 76、globalmaxpool 86、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、concat1d 32、pad1d 65、io_ncl1d 52、softmax 25、resize 36、ncl1d_act 23、bn1d 41、ops_kernels 8/8、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、runner_preflight 14/14、frame_manifest 13/13、p4_evidence 8/8、ulp_report 23/23（首跑因 worktree `artifacts` 为 symlink 造成 `npz_ambiguous_key`，置根临时单数组 npz 后 PASS，临时文件已删，非回归）、e2e_registry 5/5、e2e_model 29/29、pool_local 13、slice1d 38、split1d 33、layout_ops 30/30、bcast 16、robustness 40/40、compile 32/32、ncl1d_bcast 35、ncl1d_bcast_pos 40、QA 26/26（35.2s，FAILS []）。
- 限制：**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；dilation/ceil 为 P1 主机支持，未真机验证；rank-4 2D pool `dilation!=1`/`ceil_mode!=0` 仍 fail-closed；AveragePool+dilations 由 ONNX checker 拒绝；无新 ELF/kernel/ABI/guard/阈值/默认行为/验收口径变更。
- 文档/SDK：README、本文件 §152、`notes/xmnpu-v1-acceptance.md` 顶部 Round98 注（口径不变）、`notes/xmnpu-p1-ncl1d-pool-ext.md` 集成记录、`notes/xmnpu-p3-sdk-sync-20261228-r98.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`；SDK 镜像 `tools/xmnpu_lowering.py` + 2 个 pool1d 测试、`notes/xmnpu-p1-ncl1d-pool-ext.md`、`notes/xmnpu-p3-sdk-sync-20261228-r98.md`、toolchain/acceptance 镜像。

## §151 Round 97（2026-12-28）：P1 rank-3 NCL Softmax + Resize 主机 lowering 集成与 `_expand_resize_nearest` 修正（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 基线/分支：`6c571b5`（main，Round 96 同步 + ULP Path C 文档 `5c66a2b` + AB2b 备注）/ `flash/integrate-r97`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r97`；TMPDIR `.tmp_flash_r97`）；仅 cherry-pick `qwen/resize-softmax@54a220f`（lowering+ops）→ `8a70636` 与 `1875b9d`（tests+note）→ `85aed8c`，**未带源分支基线历史**；两提交**无冲突**自动应用（基线 `7d280de` 与 `6c571b5` 间仅 ULP Path C 文档与 AB2b 备注，无重叠），提交（首）`8a70636`+`85aed8c`；diff vs `6c571b5` = **5 files +1096/-7**：`tools/xmnpu_lowering.py` +115/-6、`tools/xmnpu_ops.py` +10/-1、`tools/test_xmnpu_onnx_ncl1d_resize.py` 452 行新建（36/36）、`tools/test_xmnpu_onnx_ncl1d_softmax.py` 373 行新建（25/25）、`notes/xmnpu-p1-ncl1d-resize-softmax.md` 146 行新建；保留 Round 94/95/96、ULP Path C 口径与 AB2b 备注；IR registry **87 不变**、`LOWERING_OPS` **49 不变**；`xmnpu_ir.py`/importer/registry 未改。上游 note §3 diffstat `+121/−7`/`+11/−1`（变更行数合计）按实测修正为 `+115/−6`/`+10/−1`。
- 语义 1（Softmax）：ONNX rank-3 NCL `[N,C,L]` f16 `Softmax` **仅 `axis=1 (C)`**：C 在物理 NHWC `[N,1,L,Cp]` 每 `(n,l)` 行内连续，走 `softmax_f16(rows=N*L, cols=C, cp=Cp)`，行内和 `max|sum−1|=0.000250`；`axis` 负值归一化（`axis=-2→1` 成功）；`axis=0/2` fail-closed `E_LOWERING`；**NLC（rank-3 linear）旧行为不变：仅 `axis=2`**，`axis=0/1` fail-closed；rank-2/rank-4 不变；输出为 rank-4 lifted ncl1d ready（logical `[N,C,L]`/layout=NCL/phys `[N,1,L,Cp]`/`Cp=_align(C)`）。正例最大误差 ≤**0.001247**（Conv1d→Softmax N=2 C=16 L=7 OC=12），NLC 回归 ≤0.000292。
- 语义 2（Resize）：ONNX rank-3 NCL `[N,C,L]` f16 `Resize` **仅 nearest/asymmetric/floor**（`nearest_mode` floor；`nearest` 为防御性死代码，importer 拒绝该非法值），**N/C 必须不变**，输入必须是 **lifted ncl1d**（普通 rank-3 NLC 输入 `E_LOWERING`「not a lifted NCL buffer」），scales 输入 `[1,1,sl]`（sl 有限 >0，`out_len=floor(L*sl)`）或 sizes 输入（scale=OL/L）；复用 `XOPS.resize_nearest(N,1,L_phys,Cp, 1,OL, scale_h=1.0, scale_w=sw)`；输出 rank-4 lifted ncl1d ready。**fail-closed**：linear/cubic、half_pixel/align_corners/pytorch_half_pixel、round_prefer_floor/round_prefer_ceil/ceil、scales 改 N/C（`E_SHAPE_INFER`）、非 ncl1d 输入、rank≠3/4；scales/sizes 必须 const。正例最大误差 NCL scales ≤8.58e-03、NCL sizes ≤1.51e-02、链式 ≤3.92e-03。
- 语义 3（`tools/xmnpu_ops.py::_expand_resize_nearest` 修正，`tools/xmnpu_ops.py` +10/-1）：`_horizontal_copy_chunks(nodes, used, x, target, M, W, OW, C, cmap, target_bytes=None)` 仅在 `OW==W and cmap==range(W)` 时 `return x`，否则写 target 并 `return None`；调用处 `hsrc = _horizontal_copy_chunks(...)`，`if hsrc is None: hsrc = htarget`。旧 `elif hsrc is not None:` 在 vertical-identity（`OH==H, ymap==range(H)`）且 horizontal 非 identity 时恒真，再发 `_copy2d(x, out, "f16", N*H, OW*C, W*C, OW*C, 0,0, out_bytes=total_out)` 覆盖已 gather 写入 `out` 的列（`OW<W` 静默截断、`OW>W` TMA box-width 错）。修正为 `elif hsrc == x:`（仅水平真 identity 才直拷 x→out）；vertical 非 identity 的 `_vertical_copy_chunks(hsrc, out, ...)` 不变，`_expand_pad_reflect` 自带 `src is not None` 逻辑不受影响。**只修复既有损坏用例，正确旧行为逐字节不变**；rank-4 回归 6 例（双 identity、vertical-identity+horizontal upscale 2x、vertical-identity+horizontal downscale 0.5x、vertical-upscale+horizontal-identity、双 2x、双 mixed vert 2x/horiz 1.5x）在 `tools/test_xmnpu_onnx_ncl1d_resize.py:381 rank4_regression` 全过（vs_np/vs_ref 一致，≤9.76e-04；formula 一致性 ≤2.86e-06）。
- 测试：新增 `tools/test_xmnpu_onnx_ncl1d_softmax.py` **25/25 PASS**（正例 Conv1d/BN1d/GAP1d→Softmax、链 Relu/Add、行和为 1 性质、NLC 回归、输出 IO 契约、负例 NCL a=0/2 与 NLC a=0/1 fail-closed、NCL a=-2→1）；新增 `tools/test_xmnpu_onnx_ncl1d_resize.py` **36/36 PASS**（NCL scales 10 + sizes 7 + 链 3 + 负例 10 + rank-4 回归 6；独立 numpy fp32 参考 + ONNX ReferenceEvaluator + `GC.interpret`，consistency ≤2.86e-06）。
- 主机回归（TMPDIR `.tmp_flash_r97`，fixtures 仅临时只读 symlink、跑后删除；全部 RC=0，37 条目 + QA）：py_compile；softmax 25/25；resize 36/36；lowering **311/311**；ncl1d_act 23/23；conv1d 13；conv1d_batch 19；conv_batch 15；convtranspose 33；convtranspose_batch 24；convtranspose1d 30；convtranspose1d_batch 35；concat1d 32；pad1d 65；pool1d 144；gap1d 111（max_abs 0.000464）；gmp1d 76；globalmaxpool 86；bn1d 41；io_ncl1d 52；ops_kernels 8/8（21 诊断负例）；IR 36/36；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；p4_evidence 8/8；ulp_report 23/23（1 条件 SKIP：无 npz，**先在无夹具状态下运行**）；e2e_registry 5/5；e2e_model 29/29；slice1d 38；split1d 33；slice 8；bcast 35；bcast_pos 40；layout_ops 30/30；compile 32/32；robustness 40/40；QA **26/26 PASS**（36.0s，FAILS []）。
- 限制：Softmax 仅 rank-3 NCL `axis=1 (C)`（NLC 仅 `axis=2`）；Resize 仅 nearest/asymmetric/floor、N/C 不变、需 lifted ncl1d，linear/cubic/half_pixel/align_corners/pytorch_half_pixel/round_prefer_* /ceil 等 fail-closed；rank-4 旧路径除上述修复用例行为不变；无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/waiver/阈值/默认行为/融合框架/QA/验收口径/模型注册表结论；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改；**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；Softmax/Resize 为 P1 主机支持，未真机验证。
- 文档/SDK：`README.md` Round 97 节与 notes 计数、`notes/xmnpu-v1-acceptance.md` Round 97 顶部注（不改验收口径）、`notes/xmnpu-p1-ncl1d-resize-softmax.md` §9 集成记录、新 `notes/xmnpu-p3-sdk-sync-20261228-r97.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与 SDK 镜像（`tools/xmnpu_lowering.py`、`tools/xmnpu_ops.py`、2 新测试、notes、sync note、toolchain/acceptance 镜像；`diff -q` 校验）；计数/校准见同步记录。

## §150 Round 96（2026-12-28）：P1 rank-3 NCL 逐点常量位置/批次广播（Stage C）主机 lowering 集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 基线/分支：`7d280de`（main，Round 95 同步 + P2 TMA-in-loop/loop8 决策 note）/ `flash/integrate-r96`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r96`；TMPDIR `.tmp_flash_r96`）；仅 cherry-pick `qwen/bcast-pos@a6f6fbe` 单提交（父 `52b9ddb`；4 files +671/-41：`tools/xmnpu_lowering.py` +101/-27、`tools/test_xmnpu_onnx_ncl1d_bcast.py` +10/-14、`tools/test_xmnpu_onnx_ncl1d_bcast_pos.py` 427 行新建（40/40）、`notes/xmnpu-p1-ncl1d-bcast-pos.md` 133 行新建）；无冲突自动合并，提交 `effca50`，diff vs `7d280de` 为 4 files +671/-41；保留 R95 Slice/Split、R95 校准、P2 TMA-in-loop/loop8 决策 note 与 R94/R93/R91/R89–R90 全部内容；**仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不写 device proven。上游 note §3 的 `tools/xmnpu_lowering.py` diffstat `+111/−41` 本轮按实测修正为 `+101/−27`（整体 diff 不变）。
- 语义：ONNX **rank-3 NCL `[N,C,L]` f16 逐点 `Add`/`Sub`/`Mul` 常量操作数位置/批次广播（Stage C）**：`_ncl1d_const_bias_buf` 在既有标量/通道偏置（`[C,1]`/`[1,C,1]`，Stage B）之上新增 `[C,L]`/`[1,C,L]`/`[1,1,L]`（`L>1`，行块 tile N 次）与 `[N,C,1]`（`N>1`，行块每行 repeat L 次）；常量可在任一操作数位置，`Sub` 保持 ONNX 顺序；新增 `_materialize_rows_block(block16, times, mode, tag)` 以行块 tile/repeat 物化完整 NHWC f16 缓冲 `[N,1,L,Cp]`（`N*L` 行 × `Cp`，值 + `(Cp-C)` 零填充），缓存键 `("rowsblk_full", 行块字节hex, times, mode)`，全零行块用 `_zero_buf`，`size==0`/`times<1` → `E_LOWERING`；输出仍为 rank-4 lifted ncl1d ready。标量、同 shape 双 ncl1d、通道偏置、NLC/rank-4/rank-2 路径逐字节不变。
- fail-closed/限制：**仅常量操作数**支持位置/批次广播；动态 `[N,C,1]`/`[C,L]`/`[1,1,L]` 显式 `E_LOWERING`（动态位置/批次广播未实现）；`[1,L]`、rank-1 `[C]`、`[N,1,1]`、`[C,L,1]`、rank-4/5 → `E_LOWERING`/导入期 `E_SHAPE_INFER`；`[C,L']`/`[C',L]` → 导入期 `E_SHAPE_INFER`；f64 常量 `E_DTYPE`；NLC/NCL 混用 `E_LOWERING`；物化为完整 hex 常量缓冲（`N*L*Cp` f16），超大 `N*L` 线性增长（P1 已知取舍，无 stride-0 TMA）。无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/waiver/阈值/默认行为/融合框架/QA/验收口径/模型注册表结论；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。
- 测试：新增 `tools/test_xmnpu_onnx_ncl1d_bcast_pos.py` **40/40 PASS**（正例 27 + 负例 13；独立 numpy fp32 参考 + `GC.interpret`，正例最大误差 **0.011019**，ATOL=2e-2）；`tools/test_xmnpu_onnx_ncl1d_bcast.py` **35/35 PASS**（移除 4 个已支持形状的 fail-closed 断言并改指向新测试，新增 `[N,1,1]` 负例；最大误差 0.013078）。主机回归（全部 RC=0，fixtures 仅临时只读 symlink 后全部删除；34 条目）：py_compile、bcast_pos 40、bcast 35、lowering 311、ncl1d_act 23、bn1d 41、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、concat1d 32、pad1d 65、pool1d 144、gap1d 111、gmp1d 76、globalmaxpool 86、io_ncl1d 52、slice1d 38、split1d 33、slice 8、IR 36、passes 35、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP：无 npz）、e2e_registry 5/5、e2e_model 29/29、QA 26/26（35.7s）。`ulp_report` 在无 npz 链接状态下运行（带多 key fsr4 npz 夹具时其既有 smoke 假设单数组报 `npz_ambiguous_key`，非代码回归）。
- 文档/SDK：`notes/xmnpu-p1-ncl1d-bcast-pos.md`（新增，133 行，修正 §3 diffstat）、`notes/xmnpu-toolchain-status.md` §150、`notes/xmnpu-v1-acceptance.md` Round 96 注、`notes/xmnpu-p3-sdk-sync-20261228-r96.md`、`README.md` Round 96 节与 notes 计数、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与 SDK 镜像（`diff -q` 校验）；计数/校准见同步记录。**仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不得写 device proven**；位置/批次广播为 P1 主机支持，未真机验证。

## §149 Round 95（2026-12-28）：P1 rank-3 NCL Slice/Split 主机 lowering 集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 基线/分支：`52b9ddb`（main，Round 94 同步后）/ `ice/integrate-r95`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r95`；TMPDIR `.tmp_ice_r95`）；仅 cherry-pick `qwen/slice-split@613e59e` 单提交（父 `52b9ddb`；4 files +1086/-2：`tools/xmnpu_lowering.py` +166/-2、`tools/test_xmnpu_onnx_slice1d.py` 411 行新建（38/38）、`tools/test_xmnpu_onnx_split1d.py` 376 行新建（33/33）、`notes/xmnpu-p1-ncl1d-slice-split.md` 133 行新建）；无冲突，提交 `ed78efb`，diff vs `52b9ddb` 为 4 files +1086/-2；保留 R94/R93/R91/R89–R90 全部内容；**仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不写 device proven。
- 语义：ONNX **rank-3 NCL `[N,C,L]` f16 Slice/Split 主机 lowering**：`_lower_slice`/`_lower_split` 插入 `r.get("ncl1d") and rank == 3` 分支（在 rank4/rank3 布局分支前）；`_lower_slice` 将 `_ensure_ready` 提前到 axis 范围检查后，并把既有通道 step 检查加 `and not r.get("ncl1d")` 守卫（NCL axis==2 为 L 轴）；新增 `_ncl1d_geom(r, in_shape, label, op)`、`_lower_slice_ncl1d(...)`、`_lower_split_ncl1d(...)`；输出恒写 rank-4 lifted ncl1d ready（`logical_shape=(N_o,1,L_o,Cp_o)`、`ncl_logical_shape=(N_o,C_o,L_o)`、`Cp_o=_align(C_o)`），可作 Conv1d/Relu/Concat/Pad 输入及图输出。纯拷贝/重排：Slice 纯拷贝 max error **0**、链式 **0.000460885**；Split 纯拷贝 **0**、链式 **0.000307381**（ATOL_CHAIN=2e-2）。覆盖 axis N/C/L、负 axis/indices、N/L 正向 step、C 非对齐（`Cp`/`Cp_o` 行距与逐段对齐）、L 奇偶、N=1/2、图输出 IO（`logical_layout=NCL`/`physical_layout=NHWC`/`logical_shape`）与链式 Conv1d→Slice→Relu/Concat/Pad、Split→Relu/Concat、Conv1d→Split→Relu。
- fail-closed 限制：**C 轴 step>1 `E_LOWERING`**（hint 改写为通道轴 Gather/逐通道 Slice 链）；负 step 全局拒绝；多轴 Slice `E_LOWERING`；strided N/L 上限 `length≤4096` / `N*length≤4096`（copy2d 行循环 `rows≤65535`）；零尺寸输出/段 `E_SHAPE_INFER`；split 段和≠轴维 `E_SHAPE_INFER`；part<=0 拒；axis 越界 `E_ATTR_VALUE`；动态 shape/非 const starts/ends/axes/steps/split 不支持（importer 既有约束）；仅主机 `interpret` 对拍，**未真机验证**；无新 ELF/kernel/runtime/plan ABI；不改 guard/preflight/阈值/默认行为/融合框架/QA；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改（IR registry 87、`LOWERING_OPS` 49 不变）。
- 主机回归（`.tmp_ice_r95/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0）：slice1d 38/38、split1d 33/33、slice 8/8、lowering 311/311、IR 36/36、passes 35/35、guard 209/209、preflight 65/65、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33（`test_xmnpu_convtranspose.py`）、convtranspose_batch 24（`test_xmnpu_onnx_convtranspose_batch.py`；另 convtranspose1d 30、convtranspose1d_batch 35）、concat1d 32、pad1d 65、pool1d 144、gap1d 111、gmp1d 76、gmp 86、bn1d 41、io_ncl1d 52、p4_evidence 8/8、ulp_report 23/23（1 条件 SKIP：无 npz）、e2e_registry 5/5、e2e_model 29/29、QA 26/26（35.4s）、py_compile 通过。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261228-r95.md`。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。Slice/Split 为 P1 主机支持，无新 ELF/kernel/runtime/plan ABI；C 轴 step>1/负 step/多轴/动态 shape 等按上文 fail-closed。

## §148 Round 94（2026-12-28）：P4 证据矩阵 + 严格 ULP 诊断只读工具集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- 基线/分支：`08c47f2`（main，Round 93 校准提交后）/ `qwen/r94-r95`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_r94_r95`；TMPDIR `.tmp_qwen_r94_r95`）；仅 cherry-pick `qwen/p4-matrix@337d226`（3 files +1463：`tools/xmnpu_p4_evidence.py` 912、`tools/test_xmnpu_p4_evidence.py` 416、`notes/xmnpu-p4-evidence-matrix.md` 135）与 `qwen/ulp-diag@f1ee33d`（3 files +1313：`tools/xmnpu_ulp_report.py` 734、`tools/test_xmnpu_ulp_report.py` 444、`notes/xmnpu-p4-ulp-diag.md` 135）；均无冲突，提交 `1b0ae1f`/`76528d3`，diff vs `08c47f2` 为 6 files +2776；**仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不写 device proven。
- 工具1 `tools/xmnpu_p4_evidence.py`（P4 证据矩阵/门禁摘要只读复核）：schema `xmnpu.p4_evidence_matrix.v1`，纯 stdlib；对仓库内证据（`models/models.json` 注册表、e2e 报告、bench 快照）做声明计数 vs 重算计数一致性核验，**mismatches=0**（registry 23、real_f16 15、real_int8 2、real device_pass 17、synthetic_noncnn 5、non_goal_local_fail 1（tinyyolov3）、total_device_pass 22）；如实标记缺口（`strict_ulp_coverage`、`same_precision_device_ab`、`ort_gpu_baseline`、`xnnl_baseline`，missing_files=0）；历史 int8 fail/dry_run 快照标记 `historical_fail_superseded_by_bitwise_exact` 保留原样；**不修改门禁/阈值/验收口径/证据，不宣告新 PASS**。测试 `tools/test_xmnpu_p4_evidence.py` **8/8 PASS**（含真实仓库 smoke 只读校验）。
- 工具2 `tools/xmnpu_ulp_report.py`（严格 ULP 诊断只读工具）：IEEE-754 有序整数键 ULP（基 `tools/xmnpu_model_lib.py:1093` `ulp_diff` 的 `ieee_ordered_uint`，含 subnormal↔normal 边界）；默认策略镜像 `tools/xmnpu_e2e_model.py`（atol=rtol=0.02、ulp_target=2、ulp_domain_min_abs=1e-3），CLI 可覆盖并记录 `policy_source`；输出无时间戳字节确定，退出码 0 全部可比/1 致命/2 结构化错误对；只读（拒绝写输出到输入路径）。**现状：严格 ≤2 ULP 当前 Fail**（`strict_ulp_required=false`，门禁仍 atol/rtol；max_ulp 多数远超 2，如 mobilenetv2 15115、candy 20681、mosaic 22266），**atol 门禁 Pass**（15 f16 + 5 extended device PASS，fail_count=0）；根因为 f16 存储舍入逐层累积、conv bias device second-rounding（主机仿真最大 94–95 ULP，融合 bias 后 1 ULP）、累加顺序差异、near-zero ULP 放大（非单点 bug）；**Path A/C 口径决策仍待用户确认**（见 `notes/xmnpu-p4-ulp-fix.md` 头部）；工具不改变该状态、不宣告达标。测试 `tools/test_xmnpu_ulp_report.py` **23/23 PASS**（1 条件 SKIP：仓库无 .npy/.npz，真实数据需先经 e2e/runner 落盘）。
- 主机回归（`.tmp_qwen_r94_r95/logs/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0）：p4_evidence 8/8、ulp_report 23/23、IR 36/36、lowering 311/311、passes 35/35、e2e_registry 5/5、e2e_model 29/29、QA 26/26（34.6s）、py_compile 4 新文件 PASS。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261228-r94.md`。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不得写 device proven。两工具均为只读诊断/复核，不改编译器/内核/runtime/ELF/plan/guard/preflight/阈值/验收口径/模型注册表结论；严格 ULP 达标与否的口径决策（Path A/C）仍待用户确认，不宣告达标。

- 基线/分支：`b1a913c`（Round91 校准提交）/ `flash/integrate-r92`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r92`；TMPDIR `.tmp_flash_r92`）；**仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不写 device proven。
- 口径（统一并落文档）：**真实模型真机通过 = 15 f16 + 2 int8 = 17**；P4 5 个合成非 CNN 单列（独立 f16 atol=rtol=0.02 设备门禁 5/5），不计入 17；`tinyyolov3` v1 非目标 local fail；23 模型注册表 = 15 + 2 + 5 + 1，device_pass 条目 22 = 17 + 5。Gate M1 **PASS**；验收 1 **PASS**；验收 2/3/4 **PARTIAL**；Gate M4 项1 **PASS**、项2/3/4 **PARTIAL**。
- 改动：`models/models.json` 新增顶层 `device_pass_counts`（registry 23 / total_device_pass 22 / real 17 = 15 f16 + 2 int8 / synthetic 5 / local_fail 1）与 `e2e_summary.real_model_device_pass`、`e2e_summary.synthetic_noncnn_device_pass`、`e2e_summary.clarified_at`；更新 `non_v1_diagnostic_note`、`e2e_summary.note`、`report_consistency.non_v1_report_note`；**保留** `m1_mobilenetv2_int8.json`/`m1_shufflenetv2_int8.json` 历史 dry_run/fail 快照与全部 e2e 结果/plan_sha 不改写（`e2e_summary.updated_at` 保持 2026-12-25）。`tools/test_xmnpu_e2e_registry.py` 在既有 `test_e2e_summary_metadata_matches_registry` 增计数断言（仍 5/5）；SDK 镜像同步。
- 文档：`notes/xmnpu-v1-acceptance.md` 顶部 Round 92 注、§0（2026-12-26 校准）、§1.1/§1.2/§1.4 与 §2 M4 过期 int8/合成计数/交付行；`notes/xmnpu-p4-final.md` 加 12-26 校准注；`models/README.md` 计数口径；`README.md` 行 21/23/128–132；`sdk/xmnpu/README.md`/`CHANGELOG.md`；`notes/xmnpu-p3-sdk-sync-20261226-r92.md`。
- 主机回归：见 `notes/xmnpu-p3-sdk-sync-20261226-r92.md` §3（registry 5/5、e2e 29/29、IR 36/36、lowering 311/311、robustness 40/40、QA 26/26、py_compile 全绿）。
- 限制：仅文档/元数据/测试断言；无编译器/内核/runtime/ELF/plan/QA 行为改动；`m1_*_int8` 历史报告保留原样（不覆盖历史证据）；校准提交待 main ff 后实测计数。**不得写 device proven**。

## §145 Round 91（2026-12-26）：P1 rank-3 NCL `[N,C,L]` f16 Pad 主机 lowering 集成（仅主机/离线）

- 基线/分支：`67acc35`（Round90）/ `flash/integrate-r91`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r91`）；仅 cherry-pick `qwen/pad1d@8102568` 单提交（父 `eb08fcf`；3 files +690/-5：`tools/xmnpu_lowering.py` +105/-5、`tools/test_xmnpu_onnx_pad1d.py` +492 新建、`notes/xmnpu-p1-pad1d.md` +93 新建）；**未 pick 基线 `eb08fcf`**（= Round89，已在 main；该分支未含 R90 bcast、main 有）；自动合并无文本冲突，提交 `887a788`；diff vs `67acc35` 为 **3 files +690/-5**；IR registry **87 不变**、`LOWERING_OPS` **49 不变**。
- 保留：`_f32_activation_layout` **14 元组**（含 `ncl1d` 字段）、`_ready_after_f32_activation(..., ncl1d=...)`、`_lower_elementwise` `ncl1d_ctx`（R89）、`_ncl1d_const_bias_buf`（R90）、`_init_state` rank-3 `ncl_lift` 消费者**七者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`，R87/R88）与 R84–R90 全部既有行为；`_lower_pad` 的 rank-4/rank-3 NLC/rank-2 分支未改。
- 语义：ONNX **rank-3 NCL `[N,C,L]` f16 `Pad` 主机 lowering**：逻辑输入 `[N,C,L]`/物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`），输出 `[ON,OC,OL]=[N+n0+n1,C+c0+c1,L+l0+l1]`/物理 `[ON,1,OL,Cp_out]`（`Cp_out=align16(OC)`）。`ncl1d_in = r.get("ncl1d") and r.get("rank")==4 and r.get("H")==1` 为真时 pads 按 **NCL 顺序 `[n0,c0,l0,n1,c1,l1]`** 解析；否则沿用 legacy **NLC 顺序**。constant 0：无 C pad 逐 batch `copy2d(rows=L, copy=Cp)`；有 C pad 逐 batch `copy2d(rows=L, copy=C)` 到 `((n+n0)*OL+l0)*Cp_out+c0`、`Cp_out` 重对齐（如 C=18→OC=18、`Cp_out=32`）；reflect 仅 L 轴（`XOPS.pad_reflect(N,1,L,Cp, pt=0, pl=pl0, pb=0, pr=pl1)`），N/C 轴 pad 或 `pl0/pl1>=L` → `E_LOWERING`。输出 ready 保持 `ncl1d` lifted-ready 元数据（`logical_shape`、`ncl_logical_shape=(ON,OC,OL)`），下游 Conv1d/Pool1d/Activation/BN1d 与 Stage C pack/unpack 兼容。修复 rank-3 NCL 输入校验 tuple 顺序 bug（`(r["N"],r["W"],r["C"])!=(N,L,C)`）与 `_finish` rank-3 输出物理 buffer sizing（`r.get("ncl1d")` 时 `nb *= N*W*Cp`）。
- 限制（fail-closed，结构化 `E_*`）：`mode=edge`、`constant_value!=0`（`E_LOWERING`）、负 pads（`E_ATTR_VALUE`，importer）、rank-5（`E_LOWERING`）、f64（`E_DTYPE`）、动态 shape、NLC↔NCL 混用、reflect 的 N/C 轴 pad 或 `pl>=L`（`E_LOWERING`）、输出 shape 不符（`E_SHAPE_INFER`）均拒绝；N>4096 且 C pad 受 copy2d 节点上限约束（`E_LOWERING`）；仅主机/离线，未触设备/adb/su/NPU，不 push，**不得写 device proven**。
- 测试：新增 `tools/test_xmnpu_onnx_pad1d.py` **65/65 PASS**（独立 numpy fp32 参考 + `GC.interpret` 对拍、`pack_input` staging 逐位；实测最大绝对误差 **0.011920**，atol 2e-2、Cp 重对齐 3e-2；正例 N=1/2、C=16/3、奇偶 L、L 非对称 pad、N pad、C pad 含 16→32 重对齐、constant 0、reflect-L、链 Conv1d→Pad→Conv1d/Relu/MaxPool1d/AveragePool1d/BN1d；负例 edge/nonzero const/负 pads/rank5/f64）。
- 回归：`.tmp_flash_r91/`（logs/results/run_all.sh；fixtures 仅临时只读 symlink，跑后删除）**61 条目 + QA 26/26 全绿，全部 RC=0**：pad1d 65、ncl1d_bcast 38、ncl1d_act 23、bn1d 41、gmp1d 76、globalmaxpool 86、pool1d 144、gap1d 111、io_ncl1d 52、IR 36、lowering 311、lowering_extra 65、conv1d 13、conv1d_batch 19、conv_batch 15、conv_diag 6、convtranspose 33、ct_batch 24、ct1d 30、ct1d_batch 35、range 19、onehot 21、cumsum 24、matmul_bcast 37、matmul_b3 30、matmul_batch 19、gemm_rank2_m 46、matmul_rank2_m 24、convgen 43、combos 1、model_lib 8、passes 35、erf 12、topk 26、argmaxmin 18、gather 12、scatter 12、gather_nd 15、gather_elements 15、scatter_elements 16、gather_k64 13、guard 209、conv_guard 11、preflight 65、runner_preflight 14、frame_manifest 13、ULP 2 PASS、io_cache 17、memplan 40、tilegen 190、conv_ops 17、onnx_int8 3、int8_graph_compile 16、int8_quant_dd PASS、int8_qdq 6、int8_qadd 6、compile 32、onnx_conv --local-only 9、fsr402_scale PASS、QA 26/26（37.1s）；py_compile 通过。
- 计数/校准：见 `notes/xmnpu-p3-sdk-sync-20261226-r91.md` §4（main ff 后实测校准，root tools 293 / notes 379 md·382 files；sdk tracked 818 files / 20,594,079 B）。
- 限制边界：仅 rank-3 NCL f16 Pad；rank-2 NC/rank-3 NLC/rank-4 NCHW Pad 行为字节不变；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。

## §144 Round 90（2026-12-26）：P1 rank-3 NCL 通道偏置广播 `[C,1]`/`[1,C,1]` 主机 lowering 集成（仅主机/离线）

- 基线/分支：`eb08fcf`（Round89）/ `flash/integrate-r90`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r90`）；仅 cherry-pick `qwen/ncl1d-bcast@1cacd66` 单提交（父 `3a80c6c`，未 pick `3a80c6c`——Stage A 已在 main `ac2968b`）；自动合并无文本冲突，提交 `3434553`；diff vs `eb08fcf` **3 files +606/-13**（`tools/xmnpu_lowering.py` +57/-13、`tools/test_xmnpu_onnx_ncl1d_bcast.py` +431 新建、`notes/xmnpu-p1-ncl1d-bcast.md` +118 新建）；保留 R84–R89 全部行为、`_init_state` ncl_lift 消费者七者、`_f32_activation_layout` 14 元组/ncl1d、`_lower_elementwise` ncl1d_ctx；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改（IR registry 87、LOWERING_OPS 49 不变）。
- 语义：ONNX rank-3 NCL `[N,C,L]` f16 `Add`/`Sub`/`Mul` 常量通道偏置广播：接受常量 `[C,1]`/`[1,C,1]`（任一操作数位置；Sub 保持 ONNX 顺序），`_ncl1d_const_bias_buf` 校验 `shape[0]==1`/`shape[1]==1`（`E_LOWERING`）与通道维 `==C`（`E_SHAPE_INFER`），物化完整 NHWC f16 缓冲 `[N,1,L,Cp]`（`Cp=align16(C)`，每通道行 `N*L` 重复、填充 `[C,Cp)` 置零；按 `N*L*Cp` 增长，无 stride-0 TMA）；标量/双 ncl1d 保持；位置/批次广播（`[C,L]`/`[1,C,L]`/`[N,C,1](N>1)`/`[1,1,L]`/`[1,C]`/rank-1 `[C]` 可广播情形）仍 fail-closed；rank-3 NLC/rank-4/rank-2 不变。R89/BN1d 限制更新为「**通道偏置 `[C,1]`/`[1,C,1]` 已支持；其他非标量广播仍不支持**」。
- 测试：新增 `tools/test_xmnpu_onnx_ncl1d_bcast.py` **38/38 PASS**（26 正例 + 12 负例；独立 numpy fp32 参考 + `GC.interpret`；正例最大误差 0.013078，ATOL=2e-2；负例含 `[C,L]`/`[1,C,L]`/`[N,C,1](N>1)`/`[1,1,L]`/`[1,C](C==L)`/rank-1 `[C]`/C 不匹配/f64/rank-5/NLC-NCL 混用）。
- 回归：`.tmp_flash_r90/`（logs/results/run_all.sh；fixtures 仅临时只读 symlink，跑后删除）**59 条目 + QA 26/26 全绿，全部 RC=0**：ncl1d_bcast 38、ncl1d_act 23、bn1d 41、gmp1d 76、globalmaxpool 86、pool1d 144、gap1d 111、io_ncl1d 52、IR 36、lowering 311、lowering_extra 65、conv1d 13、conv1d_batch 19、conv_batch 15、conv_diag 6、convtranspose 33、ct_batch 24、ct1d 30、ct1d_batch 35、range 19、onehot 21、cumsum 24、matmul_bcast 37、matmul_b3 30、matmul_batch 19、gemm_rank2_m 46、matmul_rank2_m 24、convgen 43、combos 1、model_lib 8、passes 35、erf 12、topk 26、argmaxmin 18、gather 12、scatter 12、gather_nd 15、gather_elements 15、scatter_elements 16、gather_k64 13、guard 209、conv_guard 11、preflight 65、runner_preflight 14、frame_manifest 13、ULP 2 PASS、io_cache 17、memplan 40、tilegen 190、conv_ops 17、onnx_int8 3、int8_graph_compile 16、int8_quant_dd PASS、int8_qdq 6、int8_qadd 6、compile 32、onnx_conv --local-only 9、fsr402_scale PASS、QA 26/26（35.1s）；py_compile 通过。
- 计数/校准：见 `notes/xmnpu-p3-sdk-sync-20261226-r90.md` §4（main ff 后实测校准，root tools 292 / notes 377 md·380 files；sdk tracked 815 files / 20,535,544 B）。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**；仅常量通道偏置 `[C,1]`/`[1,C,1]`；其他非标量广播仍 fail-closed；物化缓冲按 `N*L*Cp` 增长；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为/融合框架/QA 改动。

## §143 Round 89（2026-12-26）：P1 rank-3 NCL 逐点激活/Add-Sub-Mul 主机 lowering 集成（仅主机/离线）

- 基线/分支：`27dee4b` / `flash/integrate-r89`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r89`）。
- 集成：仅 cherry-pick `qwen/relu-ncl1d@3a80c6c` 单提交（父 `1422979`；3 files +630/-31：`tools/xmnpu_lowering.py` +156/-31、`tools/test_xmnpu_onnx_ncl1d_act.py` +361 新建、`notes/xmnpu-p1-ncl1d-act.md` +113 新建）到 `27dee4b`（保留 Round80–R88 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A、R87 GMP rank-3 Stage B、R88 BN1d Stage A）；**未 pick `1422979`**（已在 main 以 `7d8db32` 存在；R88）；与 R87/R88 **自动合并无冲突**，提交 `ac2968b`；diff vs `27dee4b` **3 files +630/-31**；`_init_state` rank-3 `ncl_lift` 消费者保持**七者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`）；IR registry **87 不变**、`LOWERING_OPS` **49 不变**；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver 未改。
- 语义：ONNX **rank-3 NCL `[N,C,L]` f16 逐点/激活主机 lowering**。Stage A：`Relu` 支持 ncl1d lifted ready（`_f32_activation_layout` 13→**14 元组**加 `ncl1d` 字段；`_ready_after_f32_activation(..., ncl1d=...)` 传播；`_lower_elementwise` ncl1d_ctx 语义统一处理），覆盖 `Conv1d/MaxPool1d/AveragePool1d/GAP1d/BN1d → Relu` 链（`GAP1d→Relu` 仅 `L==1`）；同一路径一元激活 `Neg`/`Abs`/`Clip`/`LeakyRelu`/`HardSigmoid`/`HardSwish` 支持 ncl1d lifted。Stage B：`Add`/`Sub`/`Mul` 支持两个 ncl1d 同形张量或一个 ncl1d + 常量标量广播；**非标量常量广播（NCL 通道/位置广播等）fail-closed**（结构化 `E_LOWERING`/`E_SHAPE_INFER`）；rank2 / rank3 NLC / rank4 行为不变；rank5 / f64 / f32 compile / 动态 shape / NLC-NCL 混用 fail-closed；无新 ELF/kernel/runtime/plan ABI（复用既有 f16 tile 原语）；R88 “rank-3 BN→逐点链未支持”限制同步更新为：Relu、Add/Sub/Mul（标量/双 ncl1d）与通道偏置 `[C,1]`/`[1,C,1]` 现支持（Round 90 补齐通道偏置），其他非标量广播仍不支持（不夸大）。
- 测试：新增 `tools/test_xmnpu_onnx_ncl1d_act.py` **23/23 PASS**（20 正例：Conv1d/MaxPool1d/AveragePool1d/GAP1d/BN1d→Relu、Conv1d→Relu→Add(scalar)、Conv1d+Conv1d、Conv1d→Sub(scalar)、Conv1d→Mul(scalar)；3 负例：Relu rank-5、Relu f64、Add ncl1d+channel-broadcast；独立 numpy f32 参考；f16 max_abs 0.000199–0.009853）；主机 ad-hoc 探针另行验证 `Conv1d→Neg/Abs/Clip/LeakyRelu/HardSigmoid/HardSwish`（max_abs 0.000669–0.003374）、双 ncl1d `Sub`/`Mul`（0.004896/0.018017）、`Sub`/`Mul` 通道广播 fail-closed（E_LOWERING），未改仓库测试。
- 回归（`.tmp_flash_r89/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；**58 条目 + QA 26/26**）：py_compile PASS；ncl1d_act 23/23；bn1d 41/41；gmp1d 76/76；globalmaxpool 86/86；pool1d 144/144；gap1d 111/111；io_ncl1d 52/52；IR 36/36；lowering 311/311；lowering_extra 65/65；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17/17；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）；QA 26/26（FAILS []，35.6s）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r89.md`（final main ff 后实测；R88 基线：root tools 290 py / notes 373 md·376 files；sdk tracked 809 files·20,423,710 B / find 1,541 files·298,837,073 B / du 298,901,601 B）。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/其他 worktree/分支。**不得写 device proven**。

## §142 Round 88（2026-12-26）：P1 rank-3 NCL f16 BatchNormalization Stage A 主机 lowering 集成（仅主机/离线）

- 基线/分支：`d18f9fe` / `flash/integrate-r88`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r88`）。
- 集成：cherry-pick `qwen/bn1d@1422979`（分支基线/父 `7bd7670`，**单提交**；3 files +821/-12：`tools/xmnpu_lowering.py` +88/-12、`tools/test_xmnpu_onnx_bn1d.py` +627 新建、`notes/xmnpu-p1-bn1d.md` +106 新建）到 `d18f9fe`（保留 Round80–R87 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A、R87 GMP rank-3 Stage B）。唯一冲突在 `tools/xmnpu_lowering.py` `_init_state` rank-3 `ncl_lift` 消费者元组与注释（三处 hunk，:471-486）：分支基线（父 `7bd7670`）为 `Conv/ConvTranspose/MaxPool/AveragePool/GlobalAveragePool` 五者，Qwen 补丁加入 `BatchNormalization`（其说明写 5→6），main `d18f9fe` 已含 R87 的**六者**（加 `GlobalMaxPool`）；按语义取**并集七者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`，:483-485，`BatchNormalization` :485），注释合并为 1-D pool / 1-D GAP / 1-D GMP / 1-D BN 说明（:474-480、:488）；提交 `7d8db32`；diff vs `d18f9fe` **3 files +821/-11**（比上游少 1 行删除，因保留 R87 GMP 注释行）。IR registry **87 不变**、`LOWERING_OPS` **49 不变**；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/guard/preflight/阈值/默认行为/融合框架/ELF/内核库/runtime/plan ABI/QA/waiver 未改。
- 语义：ONNX **rank-3 NCL `[N,C,L]` `BatchNormalization` f16 主机 lowering（Stage A，standalone、无相邻 Conv 可折叠）**：推理 `training_mode=0`、静态 shape、N≥1、C≥1、L≥1、`spatial=1`、单输出 `Y`、`scale`/`B`/`mean`/`var` 常量 `[C]`（dtype 同输入）；逻辑 `[N,C,L]`、物理 NHWC `[N,1,L,Cp]`（`Cp=align16(C)`，H=1 物理 MFM 行布局）。`_init_state` `ncl_lift` 消费者含 `BatchNormalization`，把 NCL 图输入 lift 到 rank-4 `[N,C,1,L]`，standalone BN 在 lifted NHWC buffer 上以 `H=1,W=L` 跑与 rank-4 **完全相同**的 f32 affine；`_ncl_operand_ready_for_bn`（:2743-2796）只接受 rank-4 lifted `[N,C,1,L]`（`H==1`；图输入 lift / Conv1d 输出 / BN 输出）与 rank-3 GAP 输出 `[N,C,1]`（`H==W==L==1`），NLC/非 lifted/几何或 `Cp` 不匹配结构化拒绝；`_lower_standalone_bn`（:2798-2862）rank-3 分支（:2807-2816，`ncl1d=True`）与 rank-4 共享 f32 affine：预计算 f32 `sc=scale/sqrt(var+eps)`、`sh=bias-mean*sc`（:570-572），`dense_f16_f32`（:2835）→ `tile_mul_f32`（:2845）→ `tile_add_f32`（:2850）→ `dense_f32_f16`（:2854），full32 广播向量按 `N*H*W=N*L` 重复（:2836-2840），**仅最后一次舍入回 f16**；输出 ready 条目按 `ncl1d` 登记 `logical_shape=(N,C,1,W)`、`ncl_logical_shape=(N,C,L)`（:2856-2859），io_entry/pack_input/unpack_output 走既有 NCL 边界约定。**rank-3 与 rank-4 `[N,C,1,L]` 同仿射物理输出逐位一致**（`np.array_equal`，误差 0.0）；**rank-4 NCHW standalone BN 路径逐字节不变**；`_lower_gap`/`_lower_gmp`/rank-4 BN 未改；R84–R87 行为保留。
- BN 折叠（相邻 Conv，基线 rank-agnostic）：post-conv（`Conv -> BN` 折入 conv 权重/bias，`folded_bn=1`）与 pre-conv（`BN -> Conv`）折叠逻辑只改 conv 权重/bias，本轮未改；测试确认 rank-3 post-conv 折叠与 `BN -> Conv1d` 数值正常（不夸大：新增的是无相邻 Conv 的 standalone rank-3 路径）。
- 限制（fail-closed，结构化 `E_*`）：rank-2/rank-5、NLC rank-3、f64/f32 compile、动态 shape、`training_mode=1`（importer `E_ATTR_VALUE`）、`spatial!=1`、`epsilon<0`、extra outputs、`scale`/`B`/`mean`/`var` 长度或 dtype 不符、非常量操作数、声明/推理输出 shape 不符、lifted buffer 几何/`Cp` 不匹配等拒绝（`E_LOWERING`/`E_SHAPE_INFER`/`E_DTYPE`/`E_DYNAMIC_SHAPE`/`E_ATTR_VALUE`）。**BN→逐点（Relu/Add 等）链在 rank-3 当时不支持**：elementwise 的 exact 匹配不接受 BN 输出的 ncl1d lifted buffer（`_broadcast_nonconst` 要求 src/dst rank 相等），属后续任务（**Round 89 已补齐 Relu 与 Add/Sub/Mul 标量/双 ncl1d，Round 90 补齐通道偏置 `[C,1]`/`[1,C,1]`；其他非标量广播仍不支持**，见 §143/§144）；本轮以 `BN -> BN` 链（两 standalone）验证链式幂等。**Stage A 真机未做**；仅主机/离线，未触设备/adb/su/NPU，不 push，**不得写 device proven**。
- 测试：新增 `tools/test_xmnpu_onnx_bn1d.py` **41/41 PASS**（独立 numpy f32 仿射参考，f16 参考 `max_abs 0.000488–0.001953`，atol 2e-2；rank-3 `[N,C,L]` vs rank-4 `[N,C,1,L]` 逐位一致；post-conv 折叠 `folded_bn=1`、`BN->Conv1d`、GAP→BN、BN→BN 链、f16 图输入、pack/unpack 往返；11 负例：training_mode=1、scale 错长、scale dtype、错输出 shape、rank-5、rank-2、f64、eps<0、非常量 scale、动态、NLC rank-3）；`tools/test_xmnpu_onnx_gmp1d.py` **76/76**；`tools/test_xmnpu_onnx_globalmaxpool.py` **86/86**；`tools/test_xmnpu_onnx_pool1d.py` **144/144**；`tools/test_xmnpu_onnx_gap1d.py` **111/111**；`tools/test_xmnpu_io_ncl1d.py` **52/52**；`tools/test_xmnpu_ir.py` **36/36**；`tools/test_xmnpu_lowering.py` **311/311**；`tools/test_xmnpu_p1_lowering_extra.py` **65/65**。
- 回归（`.tmp_flash_r88/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；**57 条目 + QA 26/26**）：py_compile PASS；bn1d 41/41；gmp1d 76/76；globalmaxpool 86/86；pool1d 144/144；gap1d 111/111；io_ncl1d 52/52；IR 36/36；lowering 311/311；lowering_extra 65/65；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17/17；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）；QA 26/26（FAILS []，35.2s）。首跑因 `models/golden` 缺 `*.npz` 只读 symlink 导致 lowering/lowering_extra/model_lib/passes/memplan/onnx_int8/int8_* 失败，补夹具后全部重跑 PASS（无代码/测试改动）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r88.md`（root tools 290 py、notes 373 md/376 files；sdk tracked 809 files/20,423,710 B、find 1,541 files/298,837,073 B、du 298,901,601 B（main ff 后实测校准）；基线 R87：root tools 289、notes 371 md/374 files、sdk tracked 806/20,344,790 B、find 1,538/298,758,153 B、du 298,822,537 B）。

## §141 Round 87（2026-12-26）：P1 rank-3 NCL f16 GlobalMaxPool Stage B 主机 lowering 集成（仅主机/离线）

- 基线/分支：`7bd7670` / `flash/integrate-r87`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r87`）。
- 集成：cherry-pick `qwen/gmp-rank3@f92887b`（分支基线 `c5e6d21`，单提交；4 files +626/-33：`tools/xmnpu_lowering.py` +83/-22、`tools/test_xmnpu_onnx_gmp1d.py` +426 新建、`tools/test_xmnpu_onnx_globalmaxpool.py` +10/-6、`notes/xmnpu-p1-globalmaxpool.md` +107/-5）到 `7bd7670`（保留 Round80–R86 全部内容，含 R84 GAP1d、R85 Pool1d Stage B、R86 GMP rank-4 Stage A）。**仅 pick f92887b，不 pick `c5e6d21`**（rank-4 Stage A 已在 main `2ccb7e2`）。唯一冲突在 `_init_state` rank-3 NCL 消费者元组与注释：分支基线（父 `c5e6d21`）为 `Conv/ConvTranspose/MaxPool/AveragePool/GlobalMaxPool`，main 为含 `GlobalAveragePool` 的五者，按语义取**并集六者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`，:479-480），注释合并为 1-D pool / 1-D GAP / 1-D GMP 说明（:471-475、:485-486）；提交 `06d7c0d`；diff vs `7bd7670` **4 files +629/-38**；IR registry 87 不变、`LOWERING_OPS` 49 不变；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry/guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver。
- 语义：ONNX **rank-3 NCL `[N,C,L]` `GlobalMaxPool` f16 主机 lowering（Stage B）**：逻辑 `[N,C,L]`→`[N,C,1]`、物理 NHWC `[N,1,1,Cp]`（`Cp=align16(C)`），静态 shape、N/C/L≥1；`_lower_gmp`（:4639）对 rank-3 入口路由 `_lower_gmp_rank3`（:4708），校验输出 `[N,C,1]`、非正维度、输入须为 ncl1d lifted buffer（`xr["ncl1d"]`、`rank==4,H==1`，物理 `[N,1,L,Cp]`，:4734-4739）、布局一致（:4741）、`Cp<=MAX_DIM`（:4747），然后发射 `xops.reduce(self, xr["buf"], out_buf, "max", N, L, Cp, dtype="f16")`（:4752，即 `xmnpu_ops.reduce_f16 mode="max"`，outer=N, D=L, inner=Cp；与 ReduceMax 同一原语）；`stats["reduce_ops"]+=1`；注册 ready 条目 `rank=4, N=N, H=1, W=1, C=C, Cp, logical_shape=(N,C,1,1), ncl1d=True, ncl_logical_shape=(N,C,1)`（:4757-4759），io_entry/pack_input/unpack_output 走 NCL 边界约定。**rank-4 NCHW 路径（:4665-4706）逐字节不变**；NaN 传播/平局语义同 ReduceMax（`tile_max_f16 -> np.maximum`）；max 在 f16 下逐位精确；无 gap-max 内核（`xmnpu_kernels_pool.POOL_OPS` 无 gap-max），无新 ELF/kernel/runtime/plan ABI。
- 限制（fail-closed）：rank-5、f64、动态 shape、错误输出 shape、非正维度、plain NLC rank-3 buffer、const NLC buffer（测试显式 `fold_constants=False`；fold=True 会被 importer 常量折叠而不进入 lowering 门禁）、rank-3 通道交换视图（Transpose `[0,2,1]` 等）、`Cp>MAX_DIM=65535`、输入缓冲区布局不匹配均结构化 `E_*` 拒绝（`E_LOWERING`/`E_SHAPE_INFER`/`E_DYNAMIC_SHAPE`）；`GlobalMaxPool` 无属性；不静默截断/忽略。**Stage B 真机未做**（`reduce_f16 max` 原语已在 ReduceMax 路径真机验证；本 op 复用该原语，仍需 lead 另排真机最小用例）；仅主机/离线，未触设备/adb/su/NPU，不 push，**不得写 device proven**。
- 测试：新增 `tools/test_xmnpu_onnx_gmp1d.py` **76/76 PASS**（独立 numpy fp32 显式 max 参考，**max_abs=0.0** 逐位一致；N/C/L 组合、C 对齐/padding、L=1、f32 staging、NaN 传播、链式幂等、io 契约、rank5/f64/动态/错误输出 shape/plain NLC/const NLC/通道交换视图负例、lowering 表断言）；`tools/test_xmnpu_onnx_globalmaxpool.py` **86/86 PASS**（rank-3 负例改成错误输出 shape 负例）；`tools/test_xmnpu_onnx_pool1d.py` **144/144**；`tools/test_xmnpu_onnx_gap1d.py` **111/111**；`tools/test_xmnpu_io_ncl1d.py` **52/52**；`tools/test_xmnpu_ir.py` **36/36**；`tools/test_xmnpu_lowering.py` **311/311**；`tools/test_xmnpu_p1_lowering_extra.py` **65/65**。
- 回归（`.tmp_flash_r87/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；**56 条目 + QA 26/26**）：py_compile PASS；globalmaxpool 86/86；gmp1d 76/76；pool1d 144/144；gap1d 111/111；io_ncl1d 52/52；IR 36/36；lowering 311/311；lowering_extra 65/65；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17/17；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）；QA 26/26（FAILS []，35.7s）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r87.md`（root tools 289 py、notes 371 md/374 files；sdk tracked 806 files/20,344,790 B、find 1,538 files/298,758,153 B、du 298,822,537 B）。

## §140 Round 86（2026-12-26）：P1 rank-4 NCHW f16 GlobalMaxPool Stage A 主机 lowering 集成（仅主机/离线）

- 基线/分支：`753627a` / `flash/integrate-r86`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r86`）。
- 集成：cherry-pick `qwen/globalmaxpool@c5e6d21`（分支基线 `00f008a`，单提交；3 files +547/-1：`tools/xmnpu_lowering.py` +74/-1、`tools/test_xmnpu_onnx_globalmaxpool.py` +361 新建、`notes/xmnpu-p1-globalmaxpool.md` +113 新建）到 `753627a`（保留 Round80–R85 全部内容，含 R84 GAP1d 与 R85 Pool1d Stage B）；唯一冲突 hunk 在 `_lower_gap`/`_lower_gap_rank3` 与新增 `_lower_gmp` 之间（上游基线 `00f008a` 尚无 R84/R85 内容），按语义并集解决：保留 HEAD 的 `_lower_gap`（:4562）/`_lower_gap_rank3`（:4588）与 R80–R85 全部行为，追加 `_lower_gmp`（:4638）与 dispatch（:6330）；提交 `2ccb7e2`（沿用上游 author/date/message）；diff vs `753627a` 为 **3 files +547/-1**；IR registry **87 不变**（`LOWERING_OPS` 48→49）；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`。
- 语义：ONNX **rank-4 NCHW `GlobalMaxPool` f16 主机 lowering（Stage A）**：逻辑 `[N,C,H,W]`→`[N,C,1,1]`、物理 NHWC `[N,1,1,Cp]`（`Cp=align16(C)`），静态 shape、N≥1、C/H/W≥1；`_lower_gmp`（:4638-4698）逐项校验后发射 `xops.reduce(self, xr["buf"], out_buf, "max", N, H * W, Cp, dtype="f16")`（:4694），与 ReduceMax axes={2,3} keepdims=1 同一 `reduce_f16` 原语（outer=N, D=H*W, inner=Cp）；NaN 传播/平局语义与 ReduceMax 一致（`tile_max_f16 -> np.maximum`）；无 gap-max 内核（`xmnpu_kernels_pool.POOL_OPS` 仅 maxpool/avgpool/gap_f16），无新 ELF/kernel/runtime/plan ABI；`LOWERING_OPS` 注册（:198）、docstring（:49）、dispatch（:6330）、hint（:6418）；NHWC 图输入经 Transpose `[0,3,1,2]` 视图支持，直接 NHWC 逻辑视图拒绝。**保留 R84 GAP1d**：`_init_state` `ncl_lift` 消费者仍为 Conv/ConvTranspose/MaxPool/AveragePool/GlobalAveragePool 五者（`GlobalMaxPool` 未加入）；`_lower_gap`/`_lower_gap_rank3`/`_materialize_gap` 未改；R85 Pool1d Stage B 行为保留。
- 限制（fail-closed）：rank-3 NCL、rank-5、f64、动态 shape、直接 NHWC 逻辑视图、错误输出 shape、非正维度、带属性、`Cp>MAX_DIM=65535`、输入缓冲区布局不匹配均结构化 `E_*` 拒绝；**Stage B 真机未做**（`reduce_f16 max` 原语已在 ReduceMax 路径真机验证过；本 op 复用该原语，仍需 lead 另排真机最小用例）；仅主机/离线，未触设备/adb/su/NPU/重启，不 push，**不得写 device proven**；未改 guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver。
- 测试：新增 `tools/test_xmnpu_onnx_globalmaxpool.py` **86/86 PASS**（max_abs=0.0，逐位一致；正例 shape/NaN/f32 staging/NHWC-Transpose/链式/io 契约/负例/表断言）；`test_xmnpu_onnx_pool1d.py` **144/144**；`test_xmnpu_onnx_gap1d.py` **111/111**；`test_xmnpu_io_ncl1d.py` **52/52**；`test_xmnpu_ir.py` **36/36**（registry 87）；`test_xmnpu_lowering.py` **311/311**；`test_xmnpu_p1_lowering_extra.py` **65/65**；上游 `notes/xmnpu-p1-globalmaxpool.md` 原样引入（保留分支基线历史表述）。
- 回归（`.tmp_flash_r86/`，全部 RC=0，fixtures 仅临时只读 symlink 后删除；**55 条目 + QA 26/26**）：py_compile PASS；globalmaxpool 86/86；pool1d 144/144；gap1d 111/111；io_ncl1d 52/52；IR 36/36；lowering 311/311；lowering_extra 65/65；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv_diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（errs=0）；QA 26/26（FAILS []，35.8s）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r86.md`（root tools 288 py、notes 370 md/373 files；sdk tracked 804 files/20,284,319 B、find 1,536 files/298,697,682 B、du 298,761,952 B）。

## §139 Round 85（2026-12-26）：P1 rank-3 NCL 1D MaxPool/AveragePool Stage B（N≥1）f16 主机 lowering 集成（仅主机/离线）

- 基线/分支：`4e078fb` / `flash/integrate-r85`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r85`）。
- 集成：cherry-pick `qwen/pool1d-batch@9febfe2`（分支基线 `c747667`，单提交；3 files +220/-78：`tools/xmnpu_lowering.py` +12/-13、`tools/test_xmnpu_onnx_pool1d.py` +140/-18、`notes/xmnpu-p1-pool1d.md` +68/-47）到 `4e078fb`（保留 Round80–R84 全部内容，含 R82 Pool1d Stage A、R83 边界 IO rank-3 NCL Stage C、R84 rank-3 NCL GlobalAveragePool Stage A）；**无冲突自动合并**，提交 `cb8b5d2`（沿用上游 author/date/message）；diff vs `4e078fb` 为 **3 files +220/-78**；IR registry **87 不变**（`LOWERING_OPS` 48 不变）；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`。
- 语义/实现：ONNX rank-3 NCL `[N,C,L]` `MaxPool`/`AveragePool` f16 主机 lowering 扩展到 **batch N≥1（Stage B）**。`_pool_common_1d`（:4372）删除 `N != 1` 门禁（基线 Stage A 仅 N=1）；docstring 改述 Stage B，hint（:6343）`rank-3 NCL N=1`→`N>=1`；其余 Stage A 实现不变：升维 `[N,C,1,L]`（`KH=1,KW=K`、pad `[0,p_begin,0,p_end]`、stride `[1,s]`）、1D 几何校验、`_lower_pool`（:4497）登记逻辑 NCL/物理 NHWC `[N,1,OL,Cp]`、f16 计算。**两条发射路径本就 batch-aware**：`xmnpu_kernels_pool` 展开按 batch 逐批计算 `src_off`/`dst_off`；gather+tile fallback 携带 `dims=[N,H*W,Cp]` 并逐 batch `copy2d`（既有 rank-4 N=2 pool 用例已证明），因此 N>1 无需逐 batch 分解/重构；消费者（`_io_entry`、`_init_state` rank-3 `ncl_lift`、output registration）均按 N 参数化。**N=1 行为与 rank-4 2D pool 行为逐字节不变**。无新 ELF/kernel/runtime/plan ABI；`xmnpu_dense.py` overflow `RuntimeWarning` 为既有现象。
- 语义：MaxPool pad `-inf`；AveragePool pad 对和贡献 0，`count_include_pad=1` 除数恒 K，`cip=0` 除数为有效槽数（全 pad 窗口拒绝）；逐 batch 独立无串扰；对比独立显式循环 numpy fp32 参考（atol=rtol=2e-2，链式 3e-2）。
- 限制（fail-closed，结构化 `E_LOWERING`/`E_SHAPE_INFER`/图输入门禁）：rank-5 3D pool、`dilation > 1`、`ceil_mode = 1`、非 f16/f32 dtype、动态 shape、量化、`storage_order != 0`、空窗口、AveragePool 全 pad `cip=0`、rank-3 NLC 等拒绝；本次仅解除 batch N≥1 限制。
- 回归遗留保留：**R84 GAP1d 保留**（`_init_state` rank-3 `ncl_lift` 消费者含 `Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool` 五者；`_lower_gap`（:4557）/`_lower_gap_rank3`（:4583）/`_materialize_gap`（:1573）未改）；**Stage C `pack_input`/`unpack_output` 已在 main**（R83 集成，io_ncl1d 52/52 回归仍在）；Gap1d Stage A 已在 main（R84，111/111 回归仍在）；上游 `notes/xmnpu-p1-pool1d.md` 保留分支基线历史表述（"Stage C 未实现/另一分支负责"、"gap1d 跳过"）。
- 测试：`tools/test_xmnpu_onnx_pool1d.py` 92→**144/144 PASS**（Stage A 92 − 1 个 N=2 负例 + 53 个 batch 断言；`max_abs 0.000977`，多 band OL=260 N=2；新增 batch MaxPool/AveragePool N=2/3/4、非对称 pads、cip、auto_pad、f16 输入、Cp padding、多 band、链式 Conv1d→MaxPool N=2/3 与 MaxPool→MaxPool N=2）；`test_xmnpu_onnx_gap1d.py` **111/111**（max_abs 0.000464）；`test_xmnpu_io_ncl1d.py` **52/52**；`test_xmnpu_ir.py` **36/36**（registry 87）；`test_xmnpu_lowering.py` **311/311**；`test_xmnpu_p1_lowering_extra.py` **65/65**。
- 主机回归（`.tmp_flash_r85/`，fixtures 临时只读 symlink 到主仓 `models/*`、`tools/fsr4/tests` 后全部删除；全部 RC=0，54 条目 + QA 26/26）：py_compile PASS；pool1d 144/144；gap1d 111/111；io_ncl1d 52/52；IR 36/36；lowering 311/311；lowering_extra 65/65；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS（ulp_accum、ulp_mobilenet）；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，errs=0）；QA 26/26（FAILS []，35.5s；首跑 17/26 因缺 `tools/fsr4/tests` 只读夹具 symlink 9 项 `fsr4_ref_64x40_seed0.npz` 缺失失败，补齐后 26/26）。
- 计数（main ff 后实测）：root tools **287 py**；root notes **368 md / 371 files**；sdk notes **368 md / 371 files**；`git ls-files sdk/xmnpu` **801 files / 20,228,510 B**；`find sdk/xmnpu -type f` **1,533 files / 298,641,873 B**；`du -sb sdk/xmnpu` **298,705,963 B**（= find+64,090；含 main 未入库 `sdk/xmnpu/artifacts` 等；worktree 无这些未入库目录）。R84 基线（`4e078fb`）：root tools 287、notes 367 md/370 files、tracked 800/20,192,380 B、find 1,532/298,605,743 B、du 298,669,767 B。
- 文档/口径：`notes/xmnpu-p3-sdk-sync-20261226-r85.md`；root README/toolchain-status/acceptance 与 SDK 镜像 README/CHANGELOG 同步；计数/校准见该同步记录。保持 R72–R84 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/runtime/plan ABI/QA/waiver；`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry 未改。**不得写 device proven**。

## §138 Round 84（2026-12-26）：P1 rank-3 NCL GlobalAveragePool（1-D）f16 主机 lowering 集成（仅主机/离线）

- 基线/分支：`00f008a` / `flash/integrate-r84`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r84`）。
- 集成：cherry-pick `qwen/gap1d`（父 `54e2adc`，单提交 `dd47a94`；3 files +598/-5：`tools/xmnpu_lowering.py` +68/-5、`tools/test_xmnpu_onnx_gap1d.py` +446 新建、`notes/xmnpu-p1-gap1d.md` +84 新建）到 `00f008a`（保留 R82 Pool1d Stage A 与 R83 边界 IO rank-3 NCL Stage C）；**唯一冲突 hunk** 在 `_init_state` 的 rank-3 `ncl_lift` 消费者与注释（HEAD `("Conv","ConvTranspose","MaxPool","AveragePool")` vs 分支 `("Conv","ConvTranspose","GlobalAveragePool")`），按语义并集解决为 `("Conv","ConvTranspose","MaxPool","AveragePool","GlobalAveragePool")` + 合并注释；提交 `3baad78`；diff vs `00f008a` **3 files +596/-2**（lowering +66/-2；相对原提交 -2 行来自 op 列表/注释折行合并）；IR registry **87 不变**（`LOWERING_OPS` 48 不变）；未改 `xmnpu_ir.py`/`xmnpu_onnx_importer.py`。
- 语义/实现：ONNX `GlobalAveragePool` rank-3 NCL `[N,C,L]` → `[N,C,1]` f16 主机 lowering（Stage A）；N≥1（N>1 经现有 N-aware GAP kernel/fallback 逐 batch 验证）、C 对齐或 padding（`Cp=_align16(C)>=C`）、L≥1、静态 shape、f16。`_init_state` rank-3 `ncl_lift`（:471-478）消费者含 `GlobalAveragePool`；`_lower_gap`（:4558）头部 rank-3 dispatch（:4561-4563）→ 新增 `_lower_gap_rank3`（:4584-4633），校验 `len(xin_shape)==3`、`ncl1d`、`ncl_logical_shape==graph shape`、lifted 缓冲（rank-4 `[N,C,1,L]`）、`out_shape==[N,C,1]`，写 GAP view（`H=1, W=L, out_rank=3`）复用现有 GAP emit；`_materialize_gap`（:1573）新增 `elif len(out_shape)==3`（:1586）→ ready `rank=3, H=1, W=1, L=1, ncl1d=True, ncl_logical_shape=out_shape`（物理 NHWC `[N,1,1,Cp]`）；rank-2/4 分支不变。复用 GAP `gap_f16` kernel（f32 累加）/`L>1024` gather+tile_add fallback（f16 累加，既有 GAP 行为）；无新 ELF/kernel/runtime/plan ABI。io_entry：输入 NCL `[N,C,L]`/物理 `[N,1,L,Cp]`、输出 `[N,C,1]`/物理 `[N,1,1,Cp]`（padding 通道为 0）；与 R83 `pack_input`/`unpack_output` 组合往返实测 **GAP1D_IO_ROUNDTRIP_OK**（N=2 C=5 L=13，max_abs 0.000104）。
- 限制（fail-closed）：rank-5 GAP 输入→ `E_LOWERING "graph input 'x' has unsupported rank 5"`；NLC rank-3 const（`fold_constants=False`）→ `E_LOWERING "...NLC rank-3 input is not supported"`（防御性；importer 常量按 NCL 解释并正确 lowering）；错误输出 shape `[N,C,2]`/通道 `[N,7,1]`→ importer `E_SHAPE_INFER`；f64 precision→`E_LOWERING`、DOUBLE 输入→`E_LOWERING "unsupported dtype 'f64'"`、f32 compile→`E_DTYPE "P1 lowering computes in f16 only"`、f64 compile→`E_DTYPE "unsupported --precision"`；动态 shape/量化不在 Stage A。rank-4 GAP 行为逐字节不变（`test_xmnpu_lowering.py` 311/311）。`xmnpu_dense.py` overflow `RuntimeWarning` 为既有 rank-4 同样现象。
- 测试：新增 `tools/test_xmnpu_onnx_gap1d.py` **111/111 PASS**（max_abs **0.000464**，atol 2e-2；独立 numpy fp32 三重循环 L 轴均值参考，lowering+GC interpret 对拍，手动 staging 不依赖 io-ncl1d；正例 10 组含 Conv1d→GAP 链式与 `L=1100` fallback；负例 8 组 rank5/nlc_const/wrong_out_shape/wrong_out_channels/f64_precision/f64_input/f32_compile/f64_compile）；`test_xmnpu_ir.py` **36/36**（registry 87）；`test_xmnpu_lowering.py` **311/311**；`test_xmnpu_p1_lowering_extra.py` **65/65**；`test_xmnpu_onnx_pool1d.py` **92/92**（R82 Stage A 仍在）；`test_xmnpu_io_ncl1d.py` **52/52**（R83 Stage C 仍在）。
- 回归（`.tmp_flash_r84/`，fixtures 临时只读 symlink 后删除；全部 RC=0，54 条目 + QA 26/26）：py_compile PASS；gap1d 111/111；pool1d 92/92；io_ncl1d 52/52；IR 36/36；lowering 311/311；lowering_extra 65/65；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convtranspose 33/33；ct_batch 24/24；ct1d 30/30；ct1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，errs=0）；QA 26/26（FAILS []，35.4s）。
- 文档/口径：`notes/xmnpu-p3-sdk-sync-20261226-r84.md`；`notes/xmnpu-p1-gap1d.md`（随 cherry-pick 引入）；root README/toolchain-status/acceptance 与 SDK 镜像 README/CHANGELOG 同步；计数/校准见该同步记录（main ff 后实测）。保持 R72–R83 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver。**不得写 device proven**。

## §137 Round 83（2026-12-26）：P1 边界 IO rank-3 NCL `pack_input`/`unpack_output` 修复集成（仅主机/离线）

- 基线/分支：`c747667` / `flash/integrate-r83`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r83`）。
- 集成：cherry-pick `qwen/io-ncl1d`（父 `54e2adc`，单提交 `1c0c907`；3 files +584/-7：`tools/xmnpu_lowering.py` +56/-7、`tools/test_xmnpu_io_ncl1d.py` +427 新建、`notes/xmnpu-p1-io-ncl1d.md` +101 新建）到 `c747667`；`tools/xmnpu_lowering.py` 自动合并**无冲突**（Round82 Pool1d Stage A 位于 :4306-4540，边界 IO 位于 :6581+，不同区域），提交 `53dbc5b`；diff vs `c747667` 仍为 3 files +584/-7；保留 Round80 MatMul batch=1 广播、Round81 Range/OneHot 与 Round82 rank-3 NCL 1D Pool Stage A；IR registry **87 不变**（`LOWERING_OPS` 48 不变）。
- 语义/实现（Stage C 缺口修复）：`pack_input`/`unpack_output` 识别 rank-3 `io_entry` 且 `logical_layout=="NCL"` 的路径，逻辑 `[N,C,L]` ↔ 物理 NHWC `[N,1,L,Cp]`：pack 将输入 `transpose(0,2,1)` 写入 `phys[:,0,:,:C]`、`Cp-C` 补零列保持 0（uint8 1D 字节，长度 `N*1*L*Cp*2`）；unpack 取 `phys[:,0,:,:C]`、`transpose(0,2,1)` 回 `[N,C,L]`、`np.ascontiguousarray` 后 f32。新增 `_ncl_rank3(io_entry, lshape)` 校验：`channel_pad < C` 或 `physical_shape != [N,1,L,Cp]` 误标 → 清晰 `ValueError`；`logical_shape`/`channel_pad` 缺失由 KeyError 改清晰 `ValueError`。rank-3 NLC（`"linear"` 或缺失 `logical_layout`）、rank-4 NCHW/NHWC、rank-2 NC、int 路径逐字节不变。
- 限制/口径：仅主机侧边界辅助函数，未改 lowering 算法/张量布局策略/设备路径；设备侧 rank-4 专用 `_unpack_output` 辅助未动；**当前无 NCL 设备路径**——未来 Conv1d/Pool1d 真机若需 NCL 设备路径另处理；仅主机/离线，未触设备/adb/su/NPU，不 push，**不得写 device proven**；无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动。
- 测试：新增 `tools/test_xmnpu_io_ncl1d.py` **52/52**（真实 Conv1d lowerer io_entry、N=1/N=2、C 对齐 C=16 与不对齐 C=5、L∈{1,4,13}、随机/非对称/极端/NaN/inf、f16 输入、退形 L=0/C=0、手工 Pool1d 等价 entry、rank-3 NLC/rank4/rank2 回归、负例 ValueError）；staged 路径经 legacy interpret 对拍与手动 staging 逐位一致、numpy fp32 Conv1d 参考 **max_abs≈1.8e-3**（实测 0.001798）；Round82 真实 Pool1d lowerer `io_entry` 只读 demo 验证 **POOL1D_IO_CONTRACT_OK**（`[1,5,13]→[1,1,13,16]`、`[1,5,12]→[1,1,12,16]`，Cp=16；脚本在 TMPDIR，未入库）；笔记 `notes/xmnpu-p1-io-ncl1d.md`（随 cherry-pick 引入）。
- 回归（`.tmp_flash_r83/`，fixtures 临时只读 symlink 后删除；全绿，50 条目 + QA 26/26，全部 RC=0）：py_compile PASS；io_ncl1d 52/52；pool1d 92/92（Round82 Stage A 仍在）；IR 36/36；lowering 311/311；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convtranspose 33/33；convtranspose_batch 24/24；convtranspose1d 30/30；convtranspose1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209（ran=209 failures=0 errors=0 skipped=0）；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS（ulp_accum、ulp_mobilenet）；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（`--selftest --selftest-large`，errs=0）；QA 26/26（FAILS []，36.6s）。
- 文档/口径：`notes/xmnpu-p3-sdk-sync-20261226-r83.md`；root README/toolchain-status/acceptance 与 SDK 镜像 README/CHANGELOG 同步；计数/校准见该同步记录（main ff 后实测）。保持 R72–R82 计数校准与 AGENTS §5 原样。

## §136 Round 82（2026-12-26）：P1 rank-3 NCL 1D MaxPool/AveragePool Stage A 主机 lowering 集成（仅主机/离线）

- 基线/分支：`54e2adc` / `flash/integrate-r82`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r82`）。
- 集成：cherry-pick `qwen/pool1d-stage-a`（父 `b5fc081`，单提交 `0f994d9`；3 files +769/-9）到 `54e2adc`；`tools/xmnpu_lowering.py` 自动合并**无冲突**，提交 `2ebdea5`；diff vs `54e2adc` 仍为 3 files +769/-9；保留 Round80 MatMul batch=1 广播与 Round81 Range/OneHot；IR registry **87 不变**。
- 语义/实现：rank-3 NCL `[N,C,L]` MaxPool/AveragePool Stage A f16 N=1 主机 lowering。`xmnpu_lowering.py` 新增 `_pool_common_1d`（:4361）将 `[N,C,L]` 升维为等价 2D 几何 `[N,C,1,L]`（`KH=1,KW=K`；pad `[0,p_begin,0,p_end]`；stride `[1,s]`），复用既有 2D pool 路径/kernel 选择；`_lower_pool`（:4497）`out_rank == 3` 时登记逻辑 NCL、物理 NHWC `[N,1,OL,Cp]`（:4535-4541，沿用 Conv1d Stage A 的 NCL/NHWC IO 契约）。支持 MaxPool/AveragePool × kernel{1,2,3} × stride{1,2} × pads{0,非对称} × count_include_pad{0,1} × auto_pad（importer 归一 SAME_UPPER/SAME_LOWER/VALID）；f16 计算。
- 限制（fail-closed）：N>1、rank-5、dilation>1、ceil_mode=1、非 f16/f32 dtype、storage_order!=0、直接 IR auto_pad!=NOTSET、空窗口、输出 shape 不符、AveragePool cip=0 全 pad 窗口均显式 `E_LOWERING`/`E_SHAPE_INFER`；动态 shape、量化不支持；rank-4 2D pool 行为逐字节不变；`pack_input` 的 rank-3 NCL Stage C 属既有缺口，本轮未改。无新 ELF/kernel/runtime/plan ABI/guard/preflight/waiver/阈值/默认行为改动。
- 测试：新增 `tools/test_xmnpu_onnx_pool1d.py` **92/92**（独立显式循环 numpy fp32 参考对拍，容差 2e-2/链式 3e-2，实测 max_abs **0.000935**，多 band OL=260；含各 fail-closed 负例）；`tools/test_xmnpu_ir.py` **36/36**（registry 87）；`tools/test_xmnpu_lowering.py` **311/311**；笔记 `notes/xmnpu-p1-pool1d.md`（随 cherry-pick 引入）。
- 回归（`.tmp_flash_r82/`，fixtures 临时只读 symlink 后删除；全绿，51 条目 + QA 26/26）：py_compile PASS；pool1d 92/92；IR 36/36；lowering 311/311；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convtranspose 33/33；convtranspose_batch 24/24；convtranspose1d 30/30；convtranspose1d_batch 35/35；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS；QA 26/26（FAILS []）。
- 文档/口径：`notes/xmnpu-p3-sdk-sync-20261226-r82.md`；root README/toolchain-status/acceptance 与 SDK 镜像 README/CHANGELOG 同步；计数/校准见该同步记录（main ff 后实测）。保持 R72–R81 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver。**不得写 device proven**。

## §135 Round 81（2026-12-26）：P1 Range + OneHot 主机 MVP 集成（仅主机/离线）

- 基线/分支：`7e0e513` / `flash/integrate-r81`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r81`）。
- 集成：cherry-pick `qwen/range-onehot`（父 `ea2496e`，单提交 `5e3b62c`；7 files +1071/-7）到 `7e0e513`；**实际冲突 3 文件**（`tools/test_xmnpu_ir.py`、`tools/xmnpu_ir.py`、`tools/xmnpu_lowering.py`），`tools/xmnpu_onnx_importer.py` 自动合并；语义解冲突后 diff vs `7e0e513` 仍为 **7 files +1071/-7**，提交 `4d9252b`；保留 Round77 CumSum 与 Round79/R80 MatMul 能力。冲突解决：`test_xmnpu_ir.py` registry **85→87**（main CumSum 85 + Range/OneHot 2；:383/:387）；`xmnpu_ir.py` 保留 CumSum + Range + OneHot 的 `EXTRA_OPS`（:545-546）、`OP_CATEGORY`（:579-580）与 `Graph.interpret` 分支（CumSum :1737、Range :1764、OneHot :1781）；`xmnpu_lowering.py` 保留 CumSum（:6142）+ Range（:6149）+ OneHot（:6158）三处显式 `E_LOWERING`。
- 语义/实现：Range（opset 13-17）由 `_op_Range`（`xmnpu_onnx_importer.py:1429-1488`）实现：三标量常量 `start/limit/delta`（共享 T）→ 一维静态长度 `ceil((limit-start)/delta)`；T 限 `RANGE_DTYPES`（`xmnpu_ir.py:111`）`{f32,f64,f16,i16,i32,i64}`（f16 支持；bf16/complex `E_DTYPE`）；`range_length`（:258）/`range_host`（:237）镜像 ONNX reference/`np.arange`（负 step、整数截断、浮点 epsilon）；`delta==0`→`E_ATTR_VALUE`、非标量→`E_SHAPE_INFER`、非常量→`E_DYNAMIC_SHAPE`、`length>max_numel`→`E_LIMIT`（分配前）、无属性（`stash_type` opset19+ 按未知属性拒绝）。OneHot（opset 16-17）由 `_op_OneHot`（`xmnpu_onnx_importer.py:1490-1557`）实现：indices i32/i64 静态 shape（值可动态）、常量 scalar depth>0、常量 1-D values `[off,on]`（dtype 限 `ARITH_DTYPES`）；输出 dtype=values dtype、shape=`indices.shape[:axis]+[depth]+indices.shape[axis:]`；axis 归一化（默认 -1，负 axis `+rank+1`，合法 `[-(rank+1),rank+1]`）；负 in-range indices `+depth` 回绕、越界全 off；`onehot_host`（`xmnpu_ir.py:284`）镜像 reference；非常量 depth/values→`E_DYNAMIC_SHAPE`、depth<=0/axis 越界→`E_ATTR_VALUE`、values 非一维 len2→`E_SHAPE_INFER`、indices/depth dtype 非 i32/i64→`E_DTYPE`、indices 动态 shape→`E_DYNAMIC_SHAPE`、输出 rank/numel 超限→`E_LIMIT`；全常量折叠，动态 indices 保留节点 + `Graph.interpret`。IR：registry 87（Range 分类 shape、OneHot 分类 index，均非 lowerable）；`_UNSUPPORTED_HINTS` 移除 Range/OneHot。lowering 显式 fail-closed `E_LOWERING`（Range "no device/kernel/runtime Range ABI is wired"；OneHot "no device/kernel/runtime OneHot ABI is wired"；host-only hint）。
- 限制（fail-closed）：Range 仅常量三标量输入、支持 dtype 集合、非标量/非常量/delta==0/超 max_numel/未知属性拒绝；OneHot 仅静态 indices shape、常量 depth/values、i32/i64 indices/depth、axis 合法；其余结构化诊断拒绝；无 plan lowering/设备/ELF/ABI/kernel/runtime/guard/preflight/waiver/阈值/默认行为改动。
- 测试：新增 `tools/test_xmnpu_onnx_range.py` **19/19**、`tools/test_xmnpu_onnx_onehot.py` **21/21**（固定种子 20261226；对拍 `np.arange`/独立 numpy/`ReferenceEvaluator`，最大误差 0 逐位一致；ReferenceEvaluator 仅 ImportError 跳过）；`test_xmnpu_ir.py` **36/36**（registry 87 + Range/OneHot host-only 断言；:422-428）；`test_xmnpu_lowering.py` **311/311**。
- 回归（`.tmp_flash_r81/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0，52 条目 + QA 26/26）：py_compile PASS；range 19/19；onehot 21/21；cumsum 24/24；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13 + diagnostic OK；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（首次 25/26 仅 `fsr402_p0` 缺既有构建产物 `tools/npu/out/xmnpu_kgraph_run`，只读 symlink main `tools/npu/out` 后复跑 26/26，环境缺口非回归）。
- 文档/口径：`notes/xmnpu-p3-sdk-sync-20261226-r81.md`；`notes/xmnpu-p1-range-onehot.md`（随 cherry-pick 引入）；root README/toolchain-status/acceptance 与 SDK 镜像 README/CHANGELOG 同步。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r81.md`（main ff 后实测）。保持 R72–R80 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver。**不得写 device proven**。

## §134 Round 80（2026-12-26）：P1 rank-3 MatMul batch 维广播（batch=1）主机 lowering 集成（仅主机/离线）

- 基线/分支：`b5fc081` / `flash/integrate-r80`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r80`）。
- 集成：cherry-pick `qwen/matmul-b-broadcast` 三提交 `9d2f868` + `0f6a21a` + `c6a0874`（base `a0f0c8e`，4 files +890/-40；`xmnpu_lowering.py` 自动合并无冲突，`notes/xmnpu-p1-matmul-batch.md` 尾部冲突按保留 Round79 全部内容 + 追加「扩展：batch 维广播（batch=1）」节解决；保留 Round74–R79 全部内容）-> ONNX MatMul rank-3 batch 维广播（batch=1）主机 lowering（f16、静态 shape、B 常量），两方向 + 双 batch=1。
- 语义/实现：`_lower_matmul_batch`（:5509-5710，Round80 集成后 main 行号）；A rank-3 `[1,M,K]` × B `[B,K,N]` → `[B,M,N]`：`Ab==1` → `a_shared=True`、`a_off=0`，要求 `ar["N"]==1`（否则 `E_LOWERING` "physical batch dim %d != 1 for batch=1 broadcast"），A 的 `[1,M,Cp]` 偏移 0 切片直接喂每个 batch（无抽取 copy2d）；A rank-3 `[B,M,K]` × B `[1,K,N]` → `[B,M,N]`：`b_shared_w=(B_b==1)`，仅一个权重常量缓冲（`src = B_raw[0]` 构建 `Wconv[:N,0,0,:K]=src.T`，复用 rank-2 共享权重路径），不逐 batch 重复；B rank-3 校验 `B_b==1` 或 `B_b==B`（否则 `E_SHAPE_INFER` "B batch dim %d incompatible with output batch %d (rank-3 B needs batch dim 1 for broadcast or %d to match)"，替换旧 "B batch dim %d != A batch dim %d"）；双 batch=1 输出 batch=1 保持；A rank-3 校验 `Ab==1` 或 `Ab==B`（否则 `E_SHAPE_INFER` "A shape %r incompatible with batched output %r"）；逐 batch rank-3 B（`B_b==B`）与 rank-2 B 共享权重路径、rank-2 MatMul/Gemm 行为不变；notes 四分支（逐 batch rank-3 B / 广播 rank-3 B `[1,K,N]` 共享权重 / 广播 A（rank-2 或 rank-3 `[1,M,K]`）+ 共享 rank-2 B / 共享 rank-2 B）。无新 ELF/kernel/runtime/plan ABI；importer 无需改动（`_broadcast_shapes` 已支持两方向）。
- 限制（fail-closed）：A/B batch 均>1 且不等（importer `E_SHAPE_INFER` "MatMul batch dims are not broadcastable"）；B 非常量（`E_LOWERING` "B operand must be a constant initializer"）；B rank>3/rank<2（`E_SHAPE_INFER` "need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights"）；A rank>3（`E_LOWERING` "batched/rank-4 MatMul is not supported"）；A 非 NLC/未物化（带 hint）；K/N 不匹配（importer "inner dimensions do not match" / lowering `E_SHAPE_INFER`）；batched Gemm（importer `E_SHAPE_INFER` "Gemm requires 2-D A and B"）；单 batch 1x1 conv smem 超限（`E_LOWERING` "exceeds stock conv smem and xmnpu_convgen batched GEMM is not wired for batched lowering"；convgen batched GEMM 未接入）。N=1 与既有路径行为不变。
- 测试：新增 `tools/test_xmnpu_onnx_matmul_bcast.py` **37/37**（ref 自检 2 + 方向 1 正例 9 + 方向 2 正例 8 + 双 batch=1 正例 2 + 结构 2（方向 2 共享单权重缓冲 distinct=1；逐 batch 三不同缓冲 distinct=3）+ 负例 7 + 回归 7；实测 max_abs **0.00553**，方向 2 B=2,M=2,K=16,N=16）；`test_xmnpu_onnx_matmul_b3.py` 第 14 项「B batch dim 1 != A batch dim 2」负例改为正例（行为变更），仍 **30/30**；`matmul_batch` 19/19、`matmul_rank2_m` 24/24、`gemm_rank2_m` 46/46。
- 回归（`.tmp_flash_r80/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0，50 条目）：py_compile PASS；matmul_bcast 37/37；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；cumsum 24/24；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13 + diagnostic OK；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（35.7s, FAILS []）。
- 文档/口径：`notes/xmnpu-p3-sdk-sync-20261226-r80.md`；`notes/xmnpu-p1-matmul-batch.md` 新增「扩展：batch 维广播（batch=1）」节 + 「Round80 集成记录」（集成冲突解决保留 Round79 全部内容；行号校准到集成后 main）；root README/toolchain-status/acceptance 与 SDK 镜像 README/CHANGELOG 同步。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r80.md`（main ff 后实测）。保持 R72–R79 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver。**不得写 device proven**。

## §133 Round 79（2026-12-26）：P1 batched MatMul 常量 rank-3 B（逐 batch 权重）+ 可选 A rank-2 广播主机 lowering 集成（仅主机/离线）

- 基线/分支：`1a47bbd` / `flash/integrate-r79`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r79`）。
- 集成：cherry-pick `qwen/matmul-b-rank3` 两提交 `43c5a8c` + `a0f0c8e`（base `ea2496e`，4 files +815/-58；`xmnpu_lowering.py` 自动合并无冲突，`notes/xmnpu-p1-matmul-batch.md` 头尾冲突保留 Round78「Gemm 完整 C / 行广播 C」节 + 新增「batched MatMul 常量 rank-3 B」节；保留 Round74–R78 全部内容）-> ONNX MatMul 常量 rank-3 B `[B,K,N]`（逐 batch 权重；A rank-3 逐 batch / A rank-2 广播）+ rank-2 B 共享权重（字节不变）主机 lowering。
- 语义/实现：`_lower_matmul_batch`（:5509-5671，Round79 集成后 main 行号）；A rank-3 `[B,M,K]`（NLC 物理 `[B,M,Cp]`，`Cp=_align(K)`）或 rank-2 `[M,K]` 广播（`[M,Cp]`，`a_shared=True` 复用同一缓冲）；B 常量 rank-3 `[B,K,N]` 逐 batch `Wconv_b[oc,0,0,k] = B[b][k,oc]`（`w[:N,0,0,:K] = B_raw[b].T`，padding 0，f32→f16 常量缓冲 `[OCp,1,1,Cp]`）；每 batch 一次单图 stock 1x1 conv GEMM（`H=M,W=1,C=Cp,OC=OCp,KH=KW=1,pad=0`）+ `copy2d` 拼装到输出 `[B,M,OCp]`（`dst_off=b*M*OCp`）；输出 ready `{"rank":3,"N":B,"L":M,"C":N,"Cp":OCp}`。无新 ELF/kernel/runtime/plan ABI。
- 限制（fail-closed）：B 非常量（`E_LOWERING` "B operand must be a constant initializer"）；B rank>3/rank<2（`E_SHAPE_INFER` "need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights"）；B batch ≤0（`E_SHAPE_INFER`）/与 rank-3 A batch 不匹配（`E_SHAPE_INFER`；B_b=1 由 lowering、B_b=3 由 importer "batch dims are not broadcastable" 拒绝）；B K/N 不匹配；A rank>3（`E_LOWERING` "batched/rank-4 MatMul is not supported"）；A 非 NLC/未物化（带 hint）；单 batch 1x1 conv smem 超限（`E_LOWERING` "exceeds stock conv smem and xmnpu_convgen batched GEMM is not wired for batched lowering"；convgen batched GEMM 未接入）；batched Gemm（importer `E_SHAPE_INFER` "Gemm requires 2-D A and B"）。rank-2 MatMul/Gemm 与 rank-2 B 共享权重路径行为不变。
- 测试：新增 `tools/test_xmnpu_onnx_matmul_b3.py` **30/30**（ref 自检 2 + A rank-3×B rank-3 9 组 + A rank-2 广播 3 组 + 负例 7 + 回归 3；实测 max_abs **0.00341**，rank-3 A 次大 0.003273，共享 B 回归 ≤0.001395）；`test_xmnpu_onnx_matmul_batch.py` 第 10 项负例→正例（行为变更），仍 **19/19**；`gemm_rank2_m` 46/46、`matmul_rank2_m` 24/24。
- 回归（`.tmp_flash_r79/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0，49 套件）：py_compile PASS；matmul_b3 30/30；matmul_batch 19/19；gemm_rank2_m 46/46；matmul_rank2_m 24/24；cumsum 24/24；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；gather_k64 13/13 + diagnostic OK；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（35.6s, FAILS []）。
- 文档/口径：`notes/xmnpu-p3-sdk-sync-20261226-r79.md`；`notes/xmnpu-p1-matmul-batch.md` 新增「扩展：batched MatMul 常量 rank-3 B」节（集成冲突解决保留两节）；root README/toolchain-status/acceptance 与 SDK 镜像 README/CHANGELOG 同步。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r79.md`（main ff 后实测）。保持 R72–R78 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver。**不得写 device proven**。

## §132 Round 78（2026-12-26）：P1 Gemm rank-2 M>1 完整 [M,N] / [M,1] 行广播 C 主机 lowering 集成（仅主机/离线）

- 基线/分支：`ec5bc87` / `flash/integrate-r78`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r78`）。
- 集成：cherry-pick `qwen/gemm-full-c` 两提交 `10fe6d3` + `56e702a`（base `ea2496e`，3 files +181/-24，无冲突；`xmnpu_lowering.py` 自动合并；保留 Round74–R77 全部内容）-> ONNX Gemm rank-2 M>1 完整 `[M,N]` 矩阵 C 与 `[M,1]` 行广播 C 主机 lowering。
- 语义：`Y = alpha*A'@B' + beta*C`；M>1 时列广播 C（标量/`[N]`/`[1,N]`）仍走 `_bias_broadcast(rows=M)`；新增 `csh == (M,N)` / `(M,1)` 分支构造逐行 bias 矩阵 `[M,OCp]`（`beta*C`），f32→f16 物化常量缓冲后以既有 `tile_add_f16` 逐元素相加（f16 二次舍入）；实测 max_abs 0.007977（atol=2e-2）。
- 限制（fail-closed 不变）：不可广播 C、`transA=1`、B 非常量、B rank-3、A rank>2（非 flatten）、batched Gemm、C 非常量、stock conv smem 不足且 M>1（`E_LOWERING` "convgen rank-2 M>1 lowering is not wired"）；新增常量缓冲 `M*OCp*2` 字节；无新 ELF/ABI/kernel/runtime/plan/guard/preflight/阈值/默认行为/QA/waiver 改动。
- 测试：`tools/test_xmnpu_onnx_gemm_rank2_m.py` 扩展 30→46（46/46，worst max_abs 0.007977）；`matmul_rank2_m` 24/24、`matmul_batch` 19/19、`M==1` 回归数值 max_abs ≤ 0.00041。
- 回归（`.tmp_flash_r78/`，fixtures 仅临时只读 symlink 后删除；48 套件全部 RC=0）：py_compile PASS；gemm_rank2_m 46/46；matmul_rank2_m 24/24；matmul_batch 19/19；cumsum 24/24；IR 36/36；lowering 311/311；passes 35/35；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；model_lib 8/8；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（36.1s, FAILS []）。
- 文档/口径：`notes/xmnpu-p3-sdk-sync-20261226-r78.md`；`notes/xmnpu-p1-matmul-batch.md` 新增「扩展：Gemm 完整 C / 行广播 C」节并补齐两处小节换行；root README/toolchain-status/acceptance 与 SDK 镜像 README/CHANGELOG 同步。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r78.md`（main ff 后实测）。保持 R72–R77 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver。**不得写 device proven**。

## §131 Round 77（2026-12-26）：P1 CumSum 常量轴主机 MVP 集成（仅主机/离线）

- 基线/分支：`4b0553e` / `flash/integrate-r77`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r77`）。
- 集成：cherry-pick `qwen/cumsum-mvp@0c98c67`（base `ea2496e`，单提交 6 files +608/-4，无冲突；保留 Round74–R76 全部内容；`xmnpu_lowering.py` 自动合并）-> ONNX CumSum 常量轴主机 MVP（importer + IR/interpret）；IR registry **84→85**。
- 语义：`CumSum` 常量标量 int32/int64 axis（负轴归一化）、`rank>=1`、`exclusive`/`reverse` 仅 0/1；严格镜像 `onnx.reference.ops.op_cum_sum`（reverse 先翻转、exclusive 零首元素、dtype=x.dtype 累加、dtype 集合 f32/f16/f64/i32/i64/u32/u64；bfloat16 拒绝 `E_DTYPE`）；静态 shape；常量输入折叠；非法 shape/axis/dtype/属性/输入数结构化诊断。**lowering 显式 fail-closed `E_LOWERING`**（无设备/kernel/runtime/plan CumSum ABI）。
- 测试：新增 `tools/test_xmnpu_onnx_cumsum.py` 24/24；更新 `tools/test_xmnpu_ir.py` registry 84→85 与 CumSum 断言。
- 回归（`.tmp_flash_r77/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0）：py_compile PASS；cumsum 24/24；IR 36/36（registry 85）；erf 12/12；topk 26/26；argmaxmin 18/18；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；lowering 311/311；passes 35/35；model_lib 8/8；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；matmul_batch 19/19；matmul_rank2_m 24/24；gemm_rank2_m 30/30；guard 209/209；conv_guard 11/11；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；fsr402_scale PASS（本地 full-chain，errs=0）；QA 26/26（35.5s, FAILS []）。注：`matmul_b3`/`matmul_bcast` 不在 main 4b0553e（未集成 qwen 分支），未运行。
- 文档/口径：当前 v1 op 子集已包含 CumSum 主机 MVP（importer + IR interpret）；R76 记录中“CumSum 不在 v1 op 子集内/outside”的说明已过时，并在 `notes/xmnpu-p3-sdk-sync-20261226-r76.md` 加注更正。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r77.md`（main ff 后实测）。保持 R72–R76 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver。CumSum 仅 importer+IR interpret 主机 MVP；动态/运行时 axis、非标量 axis、rank0、bfloat16 等 fail-closed；无 plan lowering/设备/新 ELF/ABI/runtime/kernel。**不得写 device proven**。

## §130 Round 76（2026-12-26）：ConvTranspose1d rank-3 N>1 主机 lowering 集成（仅主机/离线）

- 基线/分支：`a43744e` / `flash/integrate-r76`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r76`）。
- 集成：cherry-pick `qwen/ct1d-stage-b@642fe93`（Qwen 子代理 `local-qwen4-ct1d-b`，父 `e223119` Stage A，单提交，无冲突；保留 Round75 全部内容）-> ONNX ConvTranspose rank-3 NCL `[N,C,L]` f16 N≥1 主机 lowering：移除 rank-3 CT N>1 fail-closed 门（保留 rank>3 拒绝），复用既有逐 batch 分解（stride 零插入上采样与等效 Conv 逐 batch、`bias` 每 batch 仅一次）于抬升 H=1、W=L 几何；N=1（Stage A）路径与 rank-4 CT N=1/N>1、Conv1d 行为不变；无新 lowering 代码路径。
- fail-closed（`E_LOWERING`）：rank>3、动态权重/偏置、直接 IR `auto_pad != NOTSET`、负等效 Conv pads；importer：`output_padding` 越界 `E_ATTR_VALUE`、负输出空间维 `E_SHAPE_INFER`。
- 新增/更新测试：新增 `tools/test_xmnpu_onnx_convtranspose1d_batch.py` 35/35（13 正向 N=2/3 数值对拍 + 逐 batch 独立性 2 检查（带 bias，与独立 N=1 运行逐位一致 `max_abs=0`）+ 5 负例 fail-closed，f16 容差 2e-2/DW 3e-2，实测 max_abs `3.84e-4`）；更新过时负例：`test_xmnpu_onnx_convtranspose1d.py`（#12）、`test_xmnpu_onnx_convtranspose_batch.py`（#11）、`test_xmnpu_onnx_conv1d_batch.py`/`test_xmnpu_onnx_conv_batch.py`（docstring）；`notes/xmnpu-p1-convtranspose1d.md` 增补 §8 并校准 §1/§3 支持口径为 N=1/N>1。
- 回归（`.tmp_flash_r76/`，fixtures `models/prepared`、`models/golden`、`tools/fsr4/tests/*.npz` 仅临时只读 symlink 后删除；全部 RC=0，46 套件）：py_compile PASS；convtranspose1d_batch 35/35；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；IR 36/36（registry 84）；lowering 311/311；passes 35/35；gather 12/12；gather_elements 15/15；gather_nd 15/15；scatter 12/12；scatter_elements 16/16；topk 26/26；erf 12/12；argmaxmin 18/18；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；matmul_batch 19/19；matmul_rank2_m 24/24；gemm_rank2_m 30/30；fsr402_scale PASS（本地 full-chain）；QA 26/26（43.5s, FAILS []）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r76.md`（main ff 后实测）。保持 R72/R73/R74/R75 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver。rank-3 CT1d N>1 逐 batch 上采样缓冲随 `N` 线性增长；下游 batch-aware 消费者未验证；rank>3/动态权重/直接 IR `auto_pad != NOTSET` fail-closed。**不得写 device proven**。

## §129 Round 75（2026-12-26）：ConvTranspose1d rank-3 N=1 主机 lowering 集成（仅主机/离线）

- 基线/分支：`ea2496e` / `ice/integrate-r75c`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r75c`）。
- 集成：cherry-pick `ice/ct1d-stage-a@e223119`（Qwen 子代理 `local-qwen4-ct1d`，单提交，无冲突；保留 Round74 全部 Gemm/MatMul 改动）-> ONNX ConvTranspose rank-3 NCL `[N,C,L]` N=1 f16 主机 lowering：输入 lift `[N,C,1,L]`（物理 `[N,1,L,Cp]`、逻辑 NCL）、输出 lift `[N,M,1,OL]`，复用既有 2D CT 路径（zero-insertion 上采样 + 空间翻转等效 Conv；stride/dilation/非对称 pads/output_padding/group/bias）；rank-4 CT N=1/N>1 与 Conv1d 行为不变。
- fail-closed（`E_LOWERING`）：rank-3 N>1（仅 N=1 Stage A）、rank>3、动态权重、直接 IR `auto_pad != NOTSET`、负等效 Conv pads；importer：`output_padding` 越界 `E_ATTR_VALUE`、负输出空间维 `E_SHAPE_INFER`。
- 新增/更新测试：新增 `tools/test_xmnpu_onnx_convtranspose1d.py` 30/30（11 正例 + 6 负例，独立 numpy fp64 scatter-add 对拍，f16 容差 2e-2/DW 3e-2，实测 max_abs 4.09e-4）；5 处陈旧负例更新（`test_xmnpu_convtranspose.py`、`test_xmnpu_onnx_conv1d.py`、`test_xmnpu_onnx_conv1d_batch.py`、`test_xmnpu_onnx_convtranspose_batch.py`、`test_xmnpu_p1_conv_diagnostics.py`）。
- 回归（`.tmp_flash_r75c/`，fixtures `models/prepared`、`models/golden`、`tools/fsr4/tests/*.npz` 仅临时只读 symlink 后删除；全部 RC=0）：py_compile PASS；convtranspose1d 30/30；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；model_lib 8/8；IR 36/36；lowering 311/311；passes 35/35；gather 12/12；gather_elements 15/15；gather_nd 15/15；scatter 12/12；scatter_elements 16/16；topk 26/26；erf 12/12；argmaxmin 18/18；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；fsr402_scale PASS（本地 full-chain）；QA 26/26（36.2s, FAILS []；首次因 worktree 缺 `tools/fsr4/tests/*.npz` 夹具 17/26，只读 symlink 后复跑通过）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r75.md`（main ff 后实测）。保持 R72/R73/R74 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。rank-3 ConvTranspose1d N>1 fail-closed；rank-3 N>1 待下游 batch-aware；**不得写 device proven**。

## §128 Round 74（2026-12-26）：Gemm rank-2 M>1 主机 lowering 集成（仅主机/离线）

- 基线/分支：`bb9106b` / `ice/integrate-r74`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r74`）。
- 集成（Qwen 子代理，lead 复核）：`qwen/gemm-rank2-m@25b4450`（仅该提交；不重复已在 main 的 Round72/73 提交）-> Gemm rank-2 materialized A `[M,K]`（`M>1`）× const B `[K,N]` → `[M,N]` 主机 lowering（复用单图 1x1 conv GEMM，`conv_H=M`，f16/NLC，per-batch bias）；`M==1` 原路径字节不变。Gemm C 仅支持标量/`[N]`/`[1,N]` 列广播；完整 `[M,N]` 与 `[M,1]` 行广播 fail-closed `E_SHAPE_INFER`；`transA=1` fail-closed；convgen rank-2 M>1 未接入（显式 `E_LOWERING`）；batched/rank-3 Gemm importer 拒绝（rank-2 only）；MatMul 不变；仅 host lowering，无新 ELF/ABI/runtime/plan。
- 新增/更新测试：`tools/test_xmnpu_onnx_gemm_rank2_m.py` 30/30；`tools/test_xmnpu_onnx_matmul_rank2_m.py` 24/24。
- 回归（`.tmp_r74/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0）：py_compile PASS；gemm_rank2_m 30/30；matmul_rank2_m 24/24；matmul_batch 19/19；convtranspose 33/33；convtranspose_batch 24/24；conv1d 13/13；conv1d_batch 19/19；conv_batch 15/15；conv diag 6/6；convgen 43/43；convgen phase2_combos 1/1；IR 36/36；lowering 311/311；model_lib 8/8；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；int8_qadd 6/6；compile 32/32；onnx_conv --local-only 9/9；gather_k64 13/13 + diagnostic OK；fsr402_scale PASS（本地 full-chain）；QA 26/26（35.3s, FAILS []）。
- 计数/校准见 `notes/xmnpu-p3-sdk-sync-20261226-r74.md`（final main ff 后实测）。保持 R72/R73 计数校准与 AGENTS §5 原样。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。Gemm C `[M,N]`/`[M,1]` 行广播 fail-closed；transA=1 fail-closed；convgen rank-2 M>1 未接入；batched/rank-3 Gemm importer 拒绝；M==1/MatMul 行为不变。**不得写 device proven**。

## §122 Round 69（2026-12-25）：Stage B Conv batch N>1 主机 lowering + 测试卫生收尾（仅主机/离线）

- 基线/分支：`526bd24` / `ice/integrate-r69`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r69`）。
- 集成（Qwen 子代理，lead 复核）：`qwen/conv-batch-n@1ce252c+ef30997` -> rank-4 Conv2D f16 `N>1` Stage B 主机逐 batch lowering（`extract(copy2d) -> 单图 conv（复用 stock/convgen） -> assemble(copy2d)`；单次 bias；`N==1` 路径不变）。Conv1d rank-3 `N>1` / ConvTranspose `N>1` 仍显式 `E_LOWERING` fail-closed；下游消费者需 batch-aware；无设备/新 ELF/runtime/plan/kernel ABI 变更。
- 集成：`ice/test-hygiene2@c1a7bf2` -> fsr402_scale IR 审查异常不再空转通过且 perf_report 记录不可读文件；argmaxmin checker 仅容忍 shape 类 ValidationError；gather_k64 `BaseException->Exception`；int8_qadd onnxruntime 仅 `ImportError` 保护。
- Round69 适配：`test_xmnpu_p1_conv_diagnostics.py`（root+SDK）更新 N=2 rank-4 Conv 预期为 Stage B 成功。
- 回归（`.tmp_r69/`，fixtures 仅临时只读 symlink 后删除；全部 RC=0）：py_compile PASS；conv_batch 15/15；conv1d 13/13；onnx_conv --local-only 9/9；convgen 43/43；convgen phase2_combos 1/1；conv diag 6/6；IR 36/36（registry 84）；lowering 311/311；passes 35/35；erf 12/12；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；ulp_accum PASS；ulp_mobilenet PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32；gather_k64 13/13 + diagnostic OK；int8_qadd 6/6；fsr402_scale PASS（本地 full-chain）；QA 26/26（34.3s）。
- 数值：conv_batch max_abs 误差 ≤ ~0.0083（f16 rounding）。计数/校准见 `notes/xmnpu-p3-sdk-sync-20261225-r69.md`。
- 限制：仅主机/离线；未触设备/adb/su/NPU/重启；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库。Conv1d N>1/ConvTranspose N>1 仍 fail-closed；ScatterND lowering 仍暂停。**不得写 device proven**。

## §121 Round 68（2026-12-25）：Conv1d Stage A 集成 + 提示/注释/测试卫生清理（仅主机/离线）

- 分支：`ice/integrate-r68`（基线 `main 3ecef7d` / Round67）。
- 变更（无 guard/preflight/阈值/默认行为/ELF/内核库/设备改动）：
  - cherry-pick `ice/conv-batch-rank3@efa41d7`（`5d7a8da`）：Conv1d rank-3 NCL Stage A host lowering（`_lower_conv1d`，仅 N=1；N>1 显式 `E_LOWERING` fail-closed；无 Stage B/plan/device/ELF/runtime）。
  - 清理 3 条陈旧 `_UNSUPPORTED_HINTS`（`ScatterND`/`QLinearMatMul`/`Resize`，handler 已存在；不改 handler 行为）。
  - Qwen 审计（lead 核验）注释/提示文案修正（无生产行为变更）：ConvTranspose fallback hint 泛化（stride>=1/dilation>=1/output_padding/auto_pad=NOTSET）；lowering 模块 docstring 去“五模型”硬编码；importer 多输出 docstring 补 TopK 并限定 extra-output 拒绝范围；IR `Graph.interpret` docstring 收窄为实际 dispatch 子集。
  - cherry-pick `qwen/test-hygiene@15c97d9`（`aad881a`，Qwen 子代理，lead 核验）：`test_xmnpu_onnx_scatter.py` / `test_xmnpu_lowering.py` ReferenceEvaluator/onnxruntime 仅 `ImportError` 导入保护，断言不再被吞。
  - `AGENTS.md` 补充本地 Qwen 子代理口径（2026-12-25）：provider `orange`（Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf）可作子代理、可与免费模型同时使用；本地服务单槽，Qwen4 只能单并发。
- 回归（主机，TMPDIR `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r68`，fixtures 临时只读 symlink 后删除；全部 RC=0）：py_compile PASS；conv1d 13/13；conv diag 6/6；convgen 43/43；convgen combo 1/1；onnx_conv --local-only 9/9；erf 12/12；IR 36/36（registry 84）；lowering 311/311；passes 35/35；gather 12/12；scatter 12/12；gather_nd 15/15；gather_elements 15/15；scatter_elements 16/16；argmaxmin 18/18；topk 26/26；runner_preflight 14/14；frame_manifest 13/13；guard 209/209；preflight 65/65；ULP 2 PASS；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；compile 32/32；QA 26/26（35.6s）。
- 计数：见 `notes/xmnpu-p3-sdk-sync-20261225-r68.md`（含 Round67 256B 偏差校准；最终 main ff 后实测校准）。
- 限制：Conv1d 仅 Stage A（N=1）host lowering；N>1/不支持形状显式 fail-closed；无设备证据/新 ELF/runtime；注释/提示/测试卫生清理不改变生产语义；未触设备/adb/su/NPU；未 push。

## §119 Round 66（2026-12-25）：P1 TopK host MVP 集成（仅主机/离线）

- 分支/基线：`ice/integrate-r66`（base `fa04ddd`，main clean）；cherry-pick `ice/topk-mvp@e1bbf6e`（survey）+ `@05fe7b8`（TopK host MVP，base 85a6222）；按 hunk 解冲突保留 Round64/65 Gather/Scatter/ArgMax/ArgMin 全部 op + TopK；主机/离线，未触设备/adb/su/NPU，未 push。
- 变更：
  - `tools/xmnpu_onnx_importer.py`：`_op_TopK`（const int64 `K` shape `[1]`、静态 `X` rank>=1、`axis` 默认 -1 归一化、`largest`/`sorted` ∈ {0,1}；双输出 `Values, Indices`；shape 推导与约束 fail-closed）。
  - `tools/xmnpu_ir.py`：`TopK` 注册（EXTRA_OPS/OP_CATEGORY=index）+ `Graph.interpret` 最小 host 执行（双输出；主键按 value、tie 按原索引升序；`sorted==0` 保持确定性选择顺序；约束 fail-closed）。
  - `tools/xmnpu_lowering.py`：TopK 显式 fail-closed `E_LOWERING`（host-only，不路由 device/plan lowering）。
  - `tools/test_xmnpu_onnx_topk.py`：26/26（覆盖 importer/interpret/shape/attrs/tie/sorted/非法输入等）。
  - `tools/test_xmnpu_ir.py`：registry 82->83 + TopK host-only MVP 断言。
  - `notes/xmnpu-p1-topk-mvp.md`、`notes/xmnpu-p1-topk-survey.md`、`notes/xmnpu-p3-sdk-sync-20261225-r66.md`。
- 语义/限制：TopK 仅 host importer + IR interpret MVP；**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停；未触 e35488f。
- 回归（`.tmp_r66/logs/r66_regress.log`，全部 RC=0）：py_compile PASS；topk 26/26；argmaxmin 18/18；gather_elements 15/15；gather_nd 15/15；scatter_elements 16/16；scatter 12/12；gather 12/12；IR 36/36（registry 83）；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag 6/6；convgen combo 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（fixture 缺口只读 symlink 主仓后复跑通过并移除）。
- 计数：计数实测（worktree，同步+提交后实测，最终提交口径）：root tools 269 py；notes 338 md / 341 files；sdk/xmnpu tools 269 py / notes 338 md / 341 files；sdk/xmnpu find 753/19,358,209 B；tracked `git ls-files sdk/xmnpu` 753/19,358,209 B；`du -sb sdk/xmnpu`=19,394,387 B。主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`（R66 合入后 main 1f068da 实测，含未入库 artifacts，本轮未改其 artifacts）：find 1,485/297,771,572 B，`du -sb` 297,832,872 B，tracked 753/19,358,209 B（R65 erratum 后基线为 tracked 749/19,293,319 B、find 1,481/297,706,682 B、du-sb 297,767,784 B）。

## §116 Round 63（2026-12-25）：P1 ScatterElements 常量索引 host MVP 集成（仅主机/离线）

- 分支/基线：`ice/integrate-r63`（base `a61a8d0`，main clean）；cherry-pick `ice/scatterelements-mvp@3d8f625`（`443af58`）+ `@5b6a53c`（`ed3656d`）后追加测试加固 `1d2fe66`；主机/离线，未触设备/adb/su/NPU，未 push。
- 变更：
  - `tools/xmnpu_onnx_importer.py`：`_op_ScatterElements`（常量 indices initializer/int64、reduction=none/缺省、全静态 shape、rank 一致、axis 默认 0 且归一化（含负 axis）、indices.shape==updates.shape、`indices.shape[i] <= data.shape[i]` for all `i!=axis`（`E_SHAPE_INFER`）、负索引归一化/OOB `E_INDEX_OOB`、重复目标坐标 `E_SCATTER_DUPLICATE_INDEX`；不支持项结构化 fail-closed）。
  - `tools/xmnpu_ir.py`：`ScatterElements` 注册（EXTRA_OPS/OP_CATEGORY=index）+ `Graph.interpret` 最小 host 执行（同上语义/约束 fail-closed，结构化 XmnpuError，非原生 IndexError）；重复检测注释修正为 per same full output element index tuple (all coords, with axis replaced by normalized index)。
  - `tools/xmnpu_lowering.py`：`ScatterElements` 显式 fail-closed `E_LOWERING`（host importer/interpret MVP only, no device/runtime lowering）。无 plan lowering/设备/新 ELF/runtime/kernel。
  - `tools/test_xmnpu_onnx_scatter_elements.py`：16/16（rank2/axis0 f32、rank2/axis-1 负 axis+负 indices f32、rank3/axis1 f16 负 indices、i32+u8、非轴维小于 data 合法；负例：dynamic indices、reduction=add、非 int64 indices、shape mismatch、rank mismatch、非轴维超 data（importer + IR interpret 直测 fail-closed）、bad axis、OOB、duplicate；lowering fail-closed；ScatterND 回归）。ReferenceEvaluator 对拍仅在可导入时执行，断言失败不得被吞（1d2fe66 加固）。
  - `tools/test_xmnpu_onnx_scatter.py`：保持 12/12（动态 indices 用例更新为 ScatterElements `E_SCATTER_DYNAMIC_INDEX` 语义）。
  - `tools/test_xmnpu_ir.py`：注册表计数 77→78（含 ScatterElements）。
  - `notes/xmnpu-p1-scatterelements-mvp.md`。
- 语义/限制：仅 host importer + IR interpret MVP；**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；lowering 对 ScatterElements 明确 `E_LOWERING`。ScatterND lowering 仍暂停（本轮未改）。
- 回归（`.tmp_r63/logs/`，TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r63，全部 RC=0）：py_compile PASS；scatter_elements 16/16；scatter 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum PASS + ULP phase1 PASS；Conv diag (`test_xmnpu_p1_conv_diagnostics.py`) 6/6；convgen combo (`test_xmnpu_convgen_phase2_combos.py`) 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；`xmnpu_conv_ops.py --check-tpl` 17/17；onnx_int8 3/3；int8_graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（35.0s）。
- 计数（实测，Round63 worktree）：tools 顶层 265 py；notes 330 md / 333 文件；sdk/xmnpu/tools 265 py；sdk/xmnpu/notes 330 md / 333 文件；sdk/xmnpu find 741 文件 / 19,176,348 B，`git ls-files sdk/xmnpu` tracked 740 / 19,163,149 B，`du -sb sdk/xmnpu`=19,217,932 B。主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`（含未入库 artifacts，R63 当时主仓基线）：find 1,470 文件 / 297,561,450 B，`du -sb`=297,611,662 B，tracked 738，untracked 732。Round62 notes 计数口径更正：实测基线 328 md/331 files（Round62 文档写 327/330，漏计 1）；Round63 为 330/333。
- 限制：仅主机/离线；未触设备/adb/su/NPU；未真机；不得写 device proven。


## §118 Round 65（2026-12-25）：P1 ArgMax/ArgMin 常量/静态输入 host MVP 集成（仅主机/离线）

- 分支/基线：`ice/integrate-r65` @ worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r65`，base=`33ac644`（main）。
- cherry-pick：`ice/argmaxmin-mvp@783beac`（base `a61a8d0`，单提交）-> `741fa0b`；按 hunk 解冲突保留 Round64 Gather/Scatter 全部 op（ScatterND/ScatterElements/GatherElements/GatherND）+ ArgMax/ArgMin（`tools/xmnpu_ir.py`/`tools/xmnpu_onnx_importer.py`/`tools/xmnpu_lowering.py`/`tools/test_xmnpu_ir.py`）。IR registry 实测 80->82（+ArgMax、+ArgMin）；`test_xmnpu_ir.py` 计数/断言同步。
- 语义（host-only MVP，保留 783beac）：常量/静态输入；rank-0 按 ONNX 拒绝；axis/keepdims/select_last_index 校验；`select_last_index=0` 默认（tie 取低索引）；常量折叠；importer+IR interpret；`test_xmnpu_onnx_argmaxmin.py` 18 例；lowering 显式 `E_LOWERING`（`"ArgMax/ArgMin MVP is host-side only..."`，不路由 device/plan lowering）。
- 未做/边界：**无 plan lowering/设备/新 ELF/runtime/kernel/guard/preflight/waiver/阈值/默认行为改动**；ScatterND lowering 仍暂停；未触 `e35488f`；未改 device path。仅主机/离线，未触设备/adb/su/NPU，未真机，不得写 device proven。
- 主机回归（`.tmp_r65/logs/r65_regress.log`，TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_r65，全部 RC=0）：py_compile PASS；argmaxmin 18/18；gather_elements 15/15；gather_nd 15/15；scatter_elements 16/16；scatter 12/12；gather 12/12；IR 36/36；lowering 311/311；passes 35/35；guard 209/209；preflight 65/65；runner_preflight 14/14；frame_manifest 13/13；convgen 43/43；ULP accum+phase1 PASS；Conv diag (`test_xmnpu_p1_conv_diagnostics.py`) 6/6；convgen combo (`test_xmnpu_convgen_phase2_combos.py`) 1/1；io_cache_plan 17 PASS；memplan 40/40；tilegen 190/190；conv_ops --check-tpl 17/17；onnx_int8 3/3；int8 graph_compile 16/16；int8_quant_dd PASS；int8_qdq 6/6；QA 26/26（35.4s；首次因 worktree 缺 fsr4 tests npz 夹具失败为环境缺口，只读 symlink 主仓后复跑通过并移除 symlink）。
- 计数（实测，Round65 worktree，文档同步后）：tools 顶层 268 py；notes 335 md / 338 文件；sdk/xmnpu/tools 268 py；sdk/xmnpu/notes 335 md / 338 文件；sdk/xmnpu find 749 / 19,293,319 B；`git ls-files sdk/xmnpu` tracked 749 / 19,293,319 B；`du -sb sdk/xmnpu`=19,329,299 B（worktree 无未入库 artifacts）。主仓 `/vol1/1000/DeepSeek 工作区/小米Pad项目/sdk/xmnpu`（含未入库 artifacts，本轮未改其 artifacts）find 1,481 / 297,706,412 B，`du -sb`=297,767,514 B，tracked 749 / 19,293,319 B（Round65 最终 ff-only 合入 main 后实测，2026-12-25）。
- 证据：`notes/xmnpu-p1-argmaxmin-mvp.md`、`notes/xmnpu-p3-sdk-sync-20261225-r65.md`。

## §164 Round 110（2026-12-28）：Q18 LayerNorm NCL1d + P3 preflight budget=0 + 契约测试 + P4 矩阵/设备审计/性能协议+工具 批次集成与 SDK/文档同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- **基线/分支**：`ice/batch-r110` 基于 main `532a825`（Round 109）。按顺序 cherry-pick 7 提交（逐提交）→ `adcc5a8`←`88e6f80`←`9697c0b`←`d77bbc3`←`35ae838`←`3cea7da`←`dd544fa`（源 aec83ec/bc4cbfc/2da7ef1/c9c55c7/ab50f39/83c9905/66018fa）。冲突 1 处：`tools/test_xmnpu_runner_preflight.py`（Q19 budget=0 语义测试 vs P3 源码契约/边界/split-segments 测试）——合并保留两侧全部测试，未改生产语义/阈值/默认行为。无其它冲突。
- **内容**：Q18 rank-3 NCL `[N,C,L]` LayerNormalization 主机 lowering（Stage A，`tools/xmnpu_onnx_importer.py` 尾轴归约 + stash/epsilon/ScaleB 校验；`tools/xmnpu_lowering.py` ncl1d 广播物化/elementwise+Sqrt+Div/Reduce/Identity 上下文；`tools/xmnpu_ops.py` D==1 reduce dst_row 步长修复）+ `tools/test_xmnpu_onnx_layernorm_ncl1d.py`（82）；Q19 `tools/xmnpu_runner_preflight.py` 预算 `<=0` 视未设置（对齐 runner）/负值拒绝 + 4 用例；P3 `test_xmnpu_runner_preflight.py` 契约补强 + `test_xmnpu_kgraph_runner_lifecycle.py` 空格 TMPDIR fixture 修复 + `test_xmnpu_kgraph_bundle.py` 缺 mnist 显式 SKIP sections 8-12 + `tools/test_xmnpu_p3_split_contract.py`（16）+ `notes/xmnpu-p3-split-contracts.md`；Q20 `notes/xmnpu-v1-release-matrix.md`（基于 243a8f7/R109 前审计口径，集成时点 532a825+本批，不伪造更新）；Q21 `notes/xmnpu-host-only-device-verify-audit.md`；Q22 `notes/xmnpu-v1-perf-ab-protocol.md`（未执行）；Q23 `tools/xmnpu_perf_ab.py` + `tools/test_xmnpu_perf_ab.py`（17）+ `notes/xmnpu-perf-ab-tool.md`。无新 kernel/ELF/runtime/plan ABI/guard/阈值/模型注册表结论改动。
- **本地适配**：Q18 扩展 rank-1 `[L]` 位置偏置后，`tools/test_xmnpu_onnx_ncl1d_bcast.py` / `tools/test_xmnpu_onnx_ncl1d_maxmin.py` 各 1 条“`C==L` rank-1 fail-closed”负例改为正向接受断言（与 Q18 语义一致）；`C!=L` rank-1 fail-closed 保留。
- **测试（主机/离线，mlvenv + TMPDIR=/vol1；夹具为主仓只读临时 symlink，跑后清理）**：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 36.1s, FAILS: []**；`tools/test_xmnpu_runner_preflight.py` **21 PASS**；`tools/test_xmnpu_p3_autosplit.py` **16/16 OK**（补 symlink `asm_param.elf` 等后）；P3 契约：preflight 21 PASS、lifecycle 4/4 PASS、bundle **53 passed, 0 failed**、split_contract **16/16 PASS**、guard advisory 4/4 OK；Q18 LayerNorm **82/82 PASS** + 回归 conv1d 13/0、bn1d 41/0、gap1d 111/0、conv1d_batch 19/0、ncl1d_act 23/0、ncl1d_bcast 35/0、ncl1d_bcast_pos 40/0、ncl1d_maxmin 80/0、ncl1d_resize 36/0、ncl1d_softmax 25/0、ncl1d_softmax_axis2 32/0；`tools/test_xmnpu_perf_ab.py` **17/17 OK**；`tools/test_xmnpu_lowering.py` **311 passed, 0 failed**（补 symlink mac-analysis kernels/tileir 后）、`tools/test_xmnpu_ir.py` **36/36 passed**。
- **计数（worktree 实测，`tools/xmnpu_doc_counts.py --json`）**：`tools_top_level_py=323`、`notes_md=426`、`notes_top_level_files=429`；`sdk_xmnpu.tracked count=881 file_bytes=22060033`、`sdk_xmnpu.disk count=893 file_bytes=22206511`、`sdk_xmnpu.du du_bytes=22250851`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径；commit/ff 后以 main 实测为准）。
- **SDK/文档**：新增 `notes/xmnpu-p3-sdk-sync-20261228-r110.md`（根+SDK 镜像）；更新根/SDK `README.md`、`sdk/xmnpu/CHANGELOG.md`、`notes/xmnpu-v1-acceptance.md` 顶部 Round110 注（事实性，不改验收口径）、`notes/xmnpu-p4-doc-count-tool.md`；Q18/Q19/P3/Q23 tools+tests+7 源笔记根↔SDK `cmp` 字节一致。
- **限制**：仅主机/离线，未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。Q20/Q21/Q22 为审计/协议笔记（无新设备证据）；Q23 未实测性能。验收口径/证据结论不变（验收 2 PASS Path C、3/4 PARTIAL，Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL，真实模型真机 17 = 15 f16 + 2 int8，5 合成非 CNN 单列，tinyyolov3 非目标）。

## §170 Round 116（2026-12-28）：AB2b-B8 单窗探针 + Q34 golden 审计 + Q35 MiMo 资产盘点 批次集成与 SDK/文档同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- **基线/分支**：`ice/batch-r116` 基于 main `52bde77`（R115 后）。仅 worktree 本地 git 集成；**不触设备/adb/su/NPU/重启；不 push；不 ff main；不改 Timeline**。不改 `AGENTS.md`；不改验收 PASS/PARTIAL 判定/门禁/阈值/AGENTS ULP 口径。
- **按序 cherry-pick（无冲突）**：`e5df020`（`ds/p2-ab2b-b8` @36c2dc2）→`7631903`（AB2b-B8 单窗探针：`tools/xmnpu_p2_tma_probe_ab2b.py`、`tools/test_xmnpu_p2_tma_probe_ab2b.py`、`tools/xmnpu_p2_tma_probe_ab2b_run.py`、`tools/xmnpu_guard.py` AB2b-B8 waivable 合同登记、`notes/xmnpu-p2-ab2b-b8-implementation.md`）；`d199798`→`311429e`（`tools/test_xmnpu_guard.py` 补 AB2b-B8 waivable 合同回归断言）；`2a5f1bc`（`qwen/v1-golden-repro-audit`）→`b19e952`（`notes/xmnpu-v1-golden-repro-audit.md`）；`ce0d60a`（`qwen/mimo-assets-inventory`）→`3106f99`（`notes/xmnpu-mimo-xiaoai-assets-inventory.md`）。
- **AB2b-B8 受控单窗证据（M2 仍未达成）**：设备单窗 PASS 证据由 lead 复制到主仓 ignored `artifacts/xmnpu/qa/ab2b_b8_evidence_20261228_225426/`（manifest/result/repro_command/device 等；本轮未复跑、不入库）。事实：B 组 `BBOX8`，`OC/8=64`，`K=8` 八个输出行均参与；C row0 首 2048B 对 `ref_c0` byte-match（4KB 中后 2048B 与首块重复，属合同内未定义现象）；`C[1..7,:]` 未定义（非预期对照失败，已记录）；`f00/f10` 描述符语义仍未解码。**仅单窗受控探针证据，不构成通用 K-slice / 通用 GEMM 能力证据；M2 仍未达成。**
- **Q34 golden 审计（事实）**：27 个 `models/golden/*.npz` 均有已跟踪逐位生成脚本（抽查 `mnist`、`densenet121` SHA-256 等于现有 golden）；缺口为版本/环境钉住与文档补齐，不是“无来源”。
- **Q35 MiMo/Xiaomi NPU 资产盘点**：独立研究记录，**不纳入 xmnpu 编译器验收结论**。
- **测试（worktree；缺夹具用主仓只读临时 symlink/副本，跑后清理）**：`tools/xmnpu_p2_tma_probe_ab2b.py --check` PASS（contract=`tma_probe_ab2b_b8_f32_plan`，waived=18）；`tools/test_xmnpu_p2_tma_probe_ab2b.py` **17/17 PASS**；`--emit` 两次确定性（SHA256 `ab7ce0b9...` 一致）；`tools/xmnpu_guard.py plan --no-waiver artifacts/xmnpu/p2gemm_static/ab2b_b8/tma_ab2b_b8_m8k8n512.xkg` **FAIL exit=1**（18 条 `ISA_CTRL`/`ISA_SYNC_UNVERIFIED`，预期）；`tools/test_xmnpu_guard.py` **214/214 PASS**；`tools/test_xmnpu_p2_gemm_ab2.py` **269/269 PASS**；`tools/test_xmnpu_p2_tma_probe_a.py` **17/17 PASS**；`tools/test_xmnpu_p2_tma_probe_a_run.py` **12/12 PASS**；`tools/test_xmnpu_guard_gemm_v5_registry.py` **7/7 PASS**；`tools/test_xmnpu_guard_v5safe_registry.py` **6/6 PASS**；`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 37.7s, FAILS: []**（临时只读 symlink `artifacts/`/`models/prepared`/`tools/fsr4`/`tests/tools/npu/out` 等 + mlvenv 副本绑定 worktree WS；QA logs/results 本地；清理后状态干净）。
- **文档/计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`，mlvenv，TMPDIR on /vol1）**：`tools_top_level_py=337`、`notes_md=448`、`notes_top_level_files=451`；`sdk_xmnpu.tracked count=925 file_bytes=22868750`、`sdk_xmnpu.disk count=925 file_bytes=22868750`、`sdk_xmnpu.du du_bytes=22914966`（tracked=git 口径；disk/du 此处与 tracked 一致；commit 后 tracked 将包含本同步新增文件，ff 后以 main 实测为准）。
- **SDK/文档同步**：更新 `README.md`、`docs/final-report.md`（R116 事实补充，不改 §1-§17）、`docs/xmnpu-v1.0-release-notes-draft.md`（R116 草案事实同步，仍未批准）、`notes/xmnpu-v1-acceptance.md`（Round 116 事实注记，不改判定）、`notes/xmnpu-toolchain-status.md` §170、`sdk/xmnpu/CHANGELOG.md`、`sdk/xmnpu/README.md`、`notes/xmnpu-p3-sdk-sync-20261228-r116.md`；镜像 AB2b/Q34/Q35/R116 sync 笔记与 release/acceptance/toolchain/final-report 到 `sdk/xmnpu/`。
- **限制**：仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不 ff main。**不得写 device proven**（AB2b 证据为 lead 复制的既有单窗记录，本轮未复测）。不得把验收 3/4 PARTIAL 改为 PASS；不得宣称 M2/M3/验收通过/发布就绪。AB2b `f00/f10` 未解码、C row1..7 未定义、无通用 K-slice；Q35 不入验收结论。

## §169 Round 115（2026-12-28）：Q29/Q30/Q32/Q33 + ds mnist/googlenet perf notes 发布事实同步批次与 SDK/计数同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- **基线/分支**：`ice/batch-r115` 基于 main `3ad1cb4`（Round 114）。按序 cherry-pick 4 提交（无冲突）→ `c894026`←`2e3c008`←`dd3f932`←`8a10425`（源 d6b1901/25faa5b/87b7144/a131d72）。另 2 源已在 main：`9772c3f`（Q29，已为 `9ad333f`/R112）与 `f07d602`（Q30，已为 `aa14473`/R113）跳过不重复 cherry-pick。**Q31 `9b95e5e` 被 Q32 `d6b1901` 取代**（Q32 含 Q31 host-prep 主体并刷新到 Q25/3ad1cb4），本批不单独 cherry-pick Q31。
- **内容（docs/notes-only）**：Q32 perf host-prep 清单 + protocol 受控频率/记录位追加；ds mnist R1c base-vs-base 单窗协议验证（同 bundle/sha256 `68b069c5...`，8 runs exit0、输出全 MISMATCH 0、timed n=3 中位 1172.0ms vs 1171.7ms；仅协议验证，非验收 3）；ds googlenet f16 tileir off/on 单窗（同 bundle/sha256 `c59a3a8c...`，8 runs exit0、输出 sha `5a5ddc84...` 相同、timed n=3 中位 off 4658.4ms vs on 4705.6ms +1.01% 范围重叠、未控频；不构成退化/提升/验收 3 PASS）；Q33 发布包 dry-run 审计（P0 none；P1 SDK 镜像滞后 6+3+golden 无脚本+缺失笔记含发布草案引用 rerun note；P2 payload-dumper-go 无关文件/SDK README title stale）。
- **发布事实同步（不改未授权发布决定）**：`docs/xmnpu-v1.0-release-notes-draft.md` 刷新为 R115 事实同步（基线/已合入项/Q32+Q31 取代/mnist+googlenet 协议验证/Q33 结论；明确不宣称验收 3 完成、不宣称验收通过/发布就绪；用户待决项与 AGENTS ULP/M2 未达保留）。`notes/xmnpu-v1-release-readiness-checklist.md` 追加 R115 同步注记（保留原 6b243c9 审计主体）。
- **Q33 P1 修复（本批落地）**：SDK 镜像补齐 6 diff（`sdk/xmnpu/tools/xmnpu_compile.py`、`xmnpu_lowering.py`、`test_xmnpu_fsr402_scale.py`、`test_xmnpu_int8_qadd.py`、`test_xmnpu_onnx_argmaxmin.py`、`test_xmnpu_onnx_gather_k64.py` 对齐 b67f330/a2355e1）与 3 缺失笔记（`xmnpu-p2-reduce-anyd-optin.md`、`xmnpu-p2-tma-loop-decision.md`、`xmnpu-p4-device-rerun-20261228.md`）；新增 R115 perf/审计笔记与 `docs/xmnpu-v1.0-release-notes-draft.md` 镜像。P2 待决未处理：`sdk/xmnpu/tools/README.md` 与 `sdk/xmnpu/tools/CHANGELOG.md`（payload-dumper-go 无关）不删除；`sdk/xmnpu/README.md` 标题/quickstart 待决。
- **测试（主机/离线，mlvenv + 只读临时 symlink 指向主仓 artifacts/tools/fsr4/tests/tools/npu/out/models/prepared+golden npz，跑后清理）**：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 34.75s, FAILS: []**；`tools/test_xmnpu_doc_counts.py` **18/18 PASS**；`tools/xmnpu_doc_counts.py --json` 通过；`git diff --check` 通过。
- **计数（worktree commit 前实测，`tools/xmnpu_doc_counts.py --json`）**：`tools_top_level_py=334`、`notes_md=444`、`notes_top_level_files=447`；`sdk_xmnpu.tracked count=916 file_bytes=22742212`（commit 前 tracked 基线；本批新增 sdk 文件 commit 后将增加）、`sdk_xmnpu.disk count=924 file_bytes=22856211`、`sdk_xmnpu.du du_bytes=22902359`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径；commit/ff 后以 main 实测为准）。
- **SDK/文档**：新增 `notes/xmnpu-p3-sdk-sync-20261228-r115.md`（根+SDK 镜像）；更新根/SDK `README.md`、`sdk/xmnpu/CHANGELOG.md`、`notes/xmnpu-toolchain-status.md` §169、`notes/xmnpu-v1-acceptance.md` 顶部 Round115 注（事实性，不改验收口径）；Q32/ds/Q33 笔记与 Q33 6+3 镜像根↔SDK 字节一致。
- **限制**：仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不 rebase 源分支；未动其他 `.worktrees/` 或主仓工作区。**不得写 device proven**（mnist/googlenet 为源 note 既有单窗协议验证记录，本轮未复测；未做受控 A/B）。不得把验收 3/4 PARTIAL 改为 PASS；不得宣称 M2/M3/验收通过/发布就绪。未修改 `AGENTS.md`；未删除 `sdk/xmnpu/tools/README.md`、`sdk/xmnpu/tools/CHANGELOG.md`。性能结论待严格受控 A/B。

## §168 Round 114（2026-12-28）：Q25 e2e 安全 runner 参数透传（--runner-*）批次集成与 SDK/文档同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- **基线**：`fd551b8`（R113 后 main / `ice/batch-r114`）。cherry-pick `80297ee`（Q25，分支 `qwen/v1-e2e-runner-flags`，基底 `532a825`；`tools/xmnpu_e2e_model.py` +133/-4、`tools/test_xmnpu_e2e_model.py` +194（5 项新测）、`notes/xmnpu-e2e-runner-flags.md` +93）→ `51ac5db`，**无冲突**。
- **内容**：`tools/xmnpu_e2e_model.py` 新增 `_runner_extra_args(...)` 与 6 个安全 runner 参数（固定顺序）`--runner-timing/--runner-iters N/--runner-reuse N/--runner-frames N/--runner-reuse-stream/--runner-quiet`；参数校验（iters/reuse 正整数>=1、frames 1..1000000、reuse/frames 互斥、reuse-stream 需 reuse/frames、reuse 需 iters=1）失败抛 `E_RUNNER_ARGS`/`ModelE2EError`；`stage_device_artifacts()`/`run_case()` 新增 6 个可选 kwarg（默认 None/False，兼容旧调用），flags 追加在 `--split-nodes` 后并在 `--in-list` 重写中保留；`main()` 在 `run_case` 前校验非法组合（`ap.error` exit 2）。默认 `runner_args`/默认参数路径保持不变（`_runner_extra_args()==[]`，默认 runner_timing=False、runner_iters/reuse/frames=None、runner_reuse_stream/quiet=False）。未放开风险 flag（`--reuse-subgraph*`/`--reuse-fd-budget`/`--reuse-progress` 等）。
- **测试（主机/离线，mlvenv + TMPDIR=$PWD/.tmp on /vol1；只读临时 symlink/补丁副本跑后清理）**：`tools/test_xmnpu_e2e_model.py` **34/34 PASS**（含 Q25 新增 5 项：`test_runner_flag_defaults_unchanged`、`test_runner_flags_reach_device_command`、`test_runner_flags_survive_in_list_rewrite`、`test_runner_flag_validation_rejects_bad_combos`、`test_run_case_runner_flags_device_passthrough`）；`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 88.55s, FAILS: []**（worktree 缺 `artifacts/`、`tools/fsr4/tests`、`tools/npu/out`、`models/prepared`、`models/golden/*.npz`，用主仓只读临时 symlink + `.tmp/run_qa.py` 补丁副本执行后清理）。`--help` 核验显示 `--runner-*`；默认行为与 Q25 note 一致。`git diff --check` 通过。
- **文档/计数（同步后、commit 前实测）**：`tools/xmnpu_doc_counts.py --json`（mlvenv，TMPDIR on /vol1）→ 见 `notes/xmnpu-p3-sdk-sync-20261228-r114.md`（commit 前实测）。根↔SDK 同步：e2e 工具/测试/笔记 + R114 同步记录 + README/CHANGELOG/acceptance/status 字节一致；`sdk/xmnpu/README.md` 保留历史头部。
- **限制**：仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不 rebase 源分支；未动其他 `.worktrees/` 或主仓工作区。**不得写 device proven**（runner flags 真机透传本轮未复测）。未修改 `AGENTS.md`；未修改 `docs/xmnpu-v1.0-release-notes-draft.md`（仍待 Q32 刷新）。不改验收 PASS/PARTIAL 判定/门禁/阈值/AGENTS ULP 口径；**不得把验收 3/4 PARTIAL 改为 PASS，不得宣称 M2/M3 达成**。详见 `notes/xmnpu-p3-sdk-sync-20261228-r114.md`。

## §167 Round 113（2026-12-28）：P4 dev-verify GEMM→stock 1×1 conv + Q30 发布说明草案事实更新 批次集成与 SDK/文档同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- **基线**：`3305dde`（R112 后 main / `ice/batch-r113`）。按序 cherry-pick 2 提交（无冲突，内容不改）：`f07d602` → `aa14473`（Q30 发布说明草案事实更新，分支 `qwen/v1-release-notes-update`，仅 `docs/xmnpu-v1.0-release-notes-draft.md` +72/-43，本轮不额外改写）；`57c4170` → `600f71f`（P4 GEMM→stock 1×1 conv 主机+单窗真机验证工具与记录，分支 `ds/p4-dev-verify-gemm-conv`，新增 `tools/xmnpu_dev_verify_gemm_conv.py`、`tools/test_xmnpu_dev_verify_gemm_conv.py`、`notes/xmnpu-dev-verify-gemm-conv.md`）。
- **内容**：dev-verify 为**单窗本地证据**（M=4,K=64,N=32 f16、1 节点 stock conv、1 次真机执行；f16-operand 参考 127/128 逐位、max 1 ULP；对 f32-logical 参考 16/128 >2 ULP；§5 atol/rtol gate 通过，atol=rtol=2e-2，sanity gate 非 ULP-bound；**不代表全模型/其他形状/convgen 分块/性能**）。证据位于 worktree ignored `artifacts/xmnpu/dev_verify_gemm_conv/`（不入库），源提交 `57c4170`；本轮未复跑/未触设备，**不得写 device proven**。
- **测试（主机/离线，mlvenv + TMPDIR=$PWD/.tmp on /vol1）**：`test_xmnpu_dev_verify_gemm_conv.py` **15/15 PASS**（4.238s，OK）。`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 92.79s, FAILS: []**（worktree 缺 `artifacts/`、`tools/fsr4/tests`、`tools/npu/out`，按 R112 方式用只读临时 symlink 指向主仓 + 临时补丁副本 `.tmp/run_qa.py`（WS=worktree、PY=主仓 mlvenv、logs=.tmp/qa/logs）执行；跑后清理 symlink 与 `.tmp`，`git status` 干净）。`git diff --check` 通过。
- **文档/计数（同步后、commit 前实测）**：`tools/xmnpu_doc_counts.py --json`（mlvenv，TMPDIR on /vol1）→ `tools_top_level_py=334`、`notes_md=438`、`notes_top_level_files=441`、`sdk_xmnpu.tracked count=910 file_bytes=22576748`（commit 前 tracked 基线；本批新增 sdk 文件 commit 后将增加）、`sdk_xmnpu.disk count=914 file_bytes=22692239`、`sdk_xmnpu.du du_bytes=22737779`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径；commit/ff 后以 main 实测为准）。根↔SDK 同步：dev-verify 工具/测试/笔记 + R113 同步记录 + README/CHANGELOG/acceptance/status 字节一致；`sdk/xmnpu/README.md` 保留历史头部。
- **限制**：仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不 rebase 源分支；未动其他 `.worktrees/` 或主仓工作区。**不得写 device proven**（dev-verify 真机 PASS 为源 note/源提交既有单窗记录，本轮未复测）。未修改 `AGENTS.md`；`docs/xmnpu-v1.0-release-notes-draft.md` 仅随 Q30 带入，无额外改写（待 Q32 刷新）。不改验收 PASS/PARTIAL 判定/门禁/阈值/AGENTS ULP 口径；**不得把验收 3/4 PARTIAL 改为 PASS，不得宣称 M2/M3 达成**。详见 `notes/xmnpu-p3-sdk-sync-20261228-r113.md`。

## §166 Round 112（2026-12-28）：P2-TMA-Probe-A 候选A + QA 复现预检工具 + Q29 发布就绪清单 批次集成与 SDK/文档同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- **基线/分支**：`ice/batch-r112` 基于 main `6b243c9`。按序 cherry-pick 6 提交（无冲突）→ `8a6fbfc`←`7c22673`←`b47ac07`←`70de2fb`←`e9eaeb8`←`9ad333f`（源 a09b808/a3cb557/ed1b6a5/467217b/82c5ce5/9772c3f）。源分支未改。
- **内容**：P2-TMA-Probe-A 候选 A 离线探针与静态合同（`tools/xmnpu_p2_tma_probe_a.py`/`tools/test_xmnpu_p2_tma_probe_a.py`）、单窗 runner 与离线测试（`tools/xmnpu_p2_tma_probe_a_run.py`/`tools/test_xmnpu_p2_tma_probe_a_run.py`）、guard 登记/测试扩展（`tools/xmnpu_guard.py`/`tools/test_xmnpu_guard.py`）及 `notes/xmnpu-p2-tma-probe-a.md`（含候选 A 真机单窗 PASS 记录，系源提交既有记录；本轮未复跑/未触设备）。Q28 QA 复现夹具预检工具 `tools/xmnpu_qa_repro.py` + `tools/test_xmnpu_qa_repro.py` + `notes/xmnpu-qa-reproducibility.md` §9。Q29 发布就绪检查清单 `notes/xmnpu-v1-release-readiness-checklist.md`（只读审计，不改验收口径/发布结论）。
- **测试（主机/离线，mlvenv=/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python；TMPDIR=$PWD/.tmp 在 /vol1）**：`tools/test_xmnpu_p2_tma_probe_a.py` **17/17 PASS**（0.94s real）；`tools/test_xmnpu_p2_tma_probe_a_run.py` **12/12 PASS**（0.84s）；`tools/test_xmnpu_guard.py` **214/214 PASS, failures=0 errors=0 skipped=0**（11.80s）；`tools/test_xmnpu_p2_gemm_ab2.py` **269/269 PASS**（0.23s）；`tools/test_xmnpu_qa_repro.py --smoke-main-repo --fixtures-root "/vol1/1000/DeepSeek 工作区/小米Pad项目"` **44/44 PASS**（0.49s）；`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 35.6s, FAILS: []**（35.65s real）。QA 运行说明：worktree 无 gitignored 夹具，临时只读 symlink `artifacts -> /vol1/1000/DeepSeek 工作区/小米Pad项目/artifacts`、`tools/fsr4/tests`、`tools/npu/out` 指向主仓；QA 脚本按 `__file__` realpath 解析 WS，故用临时补丁副本 `.tmp/run_qa.py`（WS=cwd，PY=主仓 mlvenv，日志写 `.tmp/qa`）执行；跑后删除全部 symlink 与 `.tmp`。
- **文档/计数（同步后、commit 前实测）**：`tools/xmnpu_doc_counts.py --json`（mlvenv，TMPDIR=$PWD/.tmp）→ `tools_top_level_py=326`、`notes_md=433`、`notes_top_level_files=436`、`sdk_xmnpu.tracked count=899 file_bytes=22306067`、`sdk_xmnpu.disk count=909 file_bytes=22394907`、`sdk_xmnpu.du du_bytes=22440045`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径；commit/ff 后以 main 实测为准）。根↔SDK 同步：probe A/QA repro/guard/3 笔记 + R112 同步记录 + README/CHANGELOG/acceptance/status 字节一致；`sdk/xmnpu/README.md` 保留历史头部。
- **限制**：仅主机/离线，未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**（probe A 真机 PASS 为源 note 既有记录，本轮未复测）。未修改 `AGENTS.md`、`docs/xmnpu-v1.0-release-notes-draft.md`、验收 PASS/PARTIAL 判定、阈值/waiver。Q29 清单已集成但不改变发布结论。详见 `notes/xmnpu-p3-sdk-sync-20261228-r112.md`。

## §165 Round 111（2026-12-28）：P2 GEMM/MatMul 扩形+预算工具 + P2 TMA 设备证据 + v1.0 发布说明草案 + Q26 文档审计 批次集成与 SDK/文档同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- **基线/分支**：`ice/batch-r111` 基于 main `c648143`（Round 110）。按顺序 cherry-pick 4 提交（无冲突）→ `b4c18f0`←`23c6441`←`a83bdf8`←`55f2e3a`（源 6ca16ad/61ad03d/bc06e24/7d76bf3）。
- **内容**：P2 静态 f16 GEMM/MatMul 安全扩形/诊断/预算工具（`tools/xmnpu_convgen.py`：`gemm_f16_limits()`、`_plan_oc_chunks` balanced 策略（默认 greedy 字节不变）、`_gemm_wrap_error` 带 `GEMM [M,K,N]`/`0x80000`/限额提示、`lower_gemm(rows=True)` 物理行布局；`tools/xmnpu_lowering.py`：rank-2 M>1 溢出落 `lower_gemm(rows=True, oc_chunk_policy="balanced")`，M==1 保持旧 flatten；批量 MatMul per-batch 溢出落 convgen rows+balanced；无新 kernel/ELF/guard/preflight/阈值/默认行为改动）。新增 `tools/xmnpu_p2_gemm_budget.py`、`tools/test_xmnpu_gemm_chunking.py`（67）、`notes/xmnpu-p2-gemm-shapes.md`、`notes/xmnpu-p2-gemm-budget-report.md`。P2 TMA 真机调研证据 `notes/xmnpu-p2-tma-device-evidence.md`（`notes/xmnpu-p2-gemm-ab2b.md` 更新，AB2b 仍阻塞）。Q24 发布说明草案 `docs/xmnpu-v1.0-release-notes-draft.md`（未获发布批准）。Q26 文档一致性审计 `notes/xmnpu-v1-docs-consistency-audit.md`（只读审计，8 项问题）。
- **测试（主机/离线，mlvenv + TMPDIR=/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/_tmp；worktree 夹具为主仓只读临时 symlink，跑后清理）**：`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, total 40.0s, FAILS: []**；`tools/test_xmnpu_convgen.py` **43/43 PASS (0.53s)**；`tools/test_xmnpu_gemm_chunking.py` **67/67 PASS**；`tools/test_xmnpu_onnx_gemm_rank2_m.py` **46/46 PASS**；`tools/test_xmnpu_onnx_matmul_rank2_m.py` **24/24 PASS**；`tools/test_xmnpu_onnx_matmul_batch.py` **19/19 PASS**；`tools/test_xmnpu_onnx_gemm_transa.py` **63/63 PASS**；`tools/test_xmnpu_onnx_gemm_transa_dynamic.py` **23/23 PASS**（worst positive max_err=0.006886）；`tools/test_xmnpu_onnx_layernorm_ncl1d.py` **82/82 PASS**；`tools/test_xmnpu_lowering.py` **311 passed, 0 failed**（补只读 symlink `models/prepared`/`models/golden/mnist.npz` 后通过，已清理）。
- **文档/计数校准**：Q26 P5 校准 `notes/xmnpu-v1-acceptance.md` Round109 计数 417/420/880 → 418/421/881（实测 `tools/xmnpu_doc_counts.py --json` 校准来源：notes_md=418、notes_top_level_files=421、sdk_xmnpu.tracked count=881）；本轮同步后实测（worktree）：`tools_top_level_py=325`、`notes_md=431`、`notes_top_level_files=434`、`sdk_xmnpu.tracked count=893 file_bytes=22223629`（同步前/commit 前 tracked 基线；本批新增 sdk 文件 commit 后将增加）、`sdk_xmnpu.disk count=900 file_bytes=22308285`、`sdk_xmnpu.du du_bytes=22353029`（disk/du 含本地未跟踪项，仅 tracked 为 git 口径；commit/ff 后以 main 实测为准）。
- **SDK/文档同步**：根↔SDK 字节一致（cmp）：`tools/xmnpu_convgen.py`、`tools/xmnpu_lowering.py`、`tools/xmnpu_p2_gemm_budget.py`、`tools/test_xmnpu_gemm_chunking.py`、`notes/xmnpu-p2-gemm-shapes.md`、`notes/xmnpu-p2-gemm-budget-report.md`、`notes/xmnpu-p2-tma-device-evidence.md`、`notes/xmnpu-p2-gemm-ab2b.md`、`notes/xmnpu-v1-docs-consistency-audit.md`、`notes/xmnpu-p3-sdk-sync-20261228-r111.md`、`notes/xmnpu-v1-acceptance.md`、`notes/xmnpu-toolchain-status.md`、`README.md`、`sdk/xmnpu/CHANGELOG.md`；`sdk/xmnpu/README.md` 保留 SDK 历史头部（未用根 README 覆盖，cmp 确认差异仅为预期新增段落/历史保留）。**并发 Q27 约束**：未触碰 `docs/final-report.md`、`notes/xmnpu-general-compiler-roadmap.md`、`notes/xmnpu-v1-release-matrix.md`、`notes/xmnpu-p3-sdk-sync-20261228-r109.md`、`notes/xmnpu-qa-reproducibility.md`。
- **限制**：仅主机/离线，未触设备/adb/su/NPU/重启；不 push；**不得写 device proven**。P2 TMA AB2b 仍阻塞。Q24 发布说明草案未获发布批准。验收口径/证据结论不变（Path C：验收 2 PASS、3/4 PARTIAL；Gate M1 PASS、M4 项1 PASS 项2/3/4 PARTIAL；真实模型真机 17 = 15 f16 + 2 int8；5 合成非 CNN 单列；tinyyolov3 非目标）。

## §171 Round 117（2026-12-28）：Q36-Q39/Q37-Q38 笔记集成 + e2e `--runner-*` 透传陈旧表述同步 + R117 SDK/文档同步（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- **基线**：`b107fd2`（R116 本地集成 / `ice/batch-r117`）。按序 cherry-pick 7 笔记提交（无冲突）→ `16d9a09`←`416b47f`（Q36 VoiceAssist 触发链）、`0d0a70b`←`81fc62c`（beam MiMo/Taiyi 运行时）、`5f289b9`←`3de9b61`（beam loader/下载/mimoVlm 深挖）、`a1a27be`←`2c50d7a`（ds MiMo 设备状态只读核查）、`9ccfb17`←`dbbf272`（Q37 P2 TMA 生产化差距审计）、`c4aaac3`←`d3511c3`（Q38 验收 3 性能 A/B 证据审计，源提交消息误标 Q34/内容为 Q38，保留原样）、`0132423`←`302b9fe`（Q39 MiMo 综合报告）。
- **事实边界**：MiMo 分析（Q35/Q36/beam runtime/beam loader/ds device/Q39）为独立研究，**不纳入 xmnpu 编译器验收结论**。Q37 为 P2 TMA 缺口清单，不改变 Gate M2 未达成/验收 3 PARTIAL。Q38 审计确认 mnist/googlenet 两窗为协议验证（非受控 A/B；googlenet tileir off/on 差异在噪声内、未控频），**验收 3 仍 PARTIAL**。
- **陈旧表述修正（Q38 指出）**：`docs/xmnpu-v1.0-release-notes-draft.md` §4 限制 4 与 `tools/xmnpu_perf_ab.py` LIMITATIONS 第 3 条同步为事实（Q25/main `3ad1cb4` 后 e2e 支持 6 个 `--runner-*` 透传；`xmnpu_p4_queue.py` 仍不透传；`xmnpu_perf_ab.py` 仍 host-only）。相关 perf-ab 笔记（`notes/xmnpu-v1-perf-ab-results.md`/`notes/xmnpu-v1-perf-ab-host-prep.md`/`notes/xmnpu-v1-perf-ab-mnist.md`/`notes/xmnpu-v1-perf-ab-protocol.md`/`notes/xmnpu-perf-ab-tool.md`）补充历史/修正说明；根/SDK 镜像同步。
- **测试（主机/离线，mlvenv；worktree 缺 gitignored artifacts 时用主仓只读临时 symlink/副本，跑后清理）**：`test_xmnpu_perf_ab.py` **17/17 PASS**（0.230s）；`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, FAILS: []**（37.08s）；`test_xmnpu_guard.py` **214/214 PASS**（11.533s）；`test_xmnpu_p2_gemm_ab2.py` **269/269 PASS**（2.111s）；`test_xmnpu_p2_tma_probe_ab2b.py` **17/17 PASS**（1.467s）；`test_xmnpu_p2_tma_probe_a_run.py` **12/12 PASS**（1.294s）；`xmnpu_p2_tma_probe_ab2b.py --check` PASS；`git diff --check` 通过。
- **计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`，mlvenv）**：`tools_top_level_py=337`、`notes_md=456`、`notes_top_level_files=459`；`sdk_xmnpu.tracked count=930 file_bytes=23006744`、`sdk_xmnpu.disk count=930 file_bytes=23006744`、`sdk_xmnpu.du du_bytes=23053260`（本 worktree 无 ignored artifacts 膨胀）。
- **限制**：仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不 ff main。未改 `AGENTS.md`；未改 `notes/xmnpu-v1-acceptance.md` 判定/阈值/waiver/Path C；不宣称 M2/M3/验收通过/发布就绪。

## §172 Round 118（2026-12-29）：AB2b M8N/W2 探针 + C8 阻塞记录 + Q43/Q44/Q45 审计 批次集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- **基线/分支**：`ice/batch-r118` 基于 main `cf7dcee`（R117）。按序 cherry-pick 13 个唯一提交（无重复）：`eacce90`（Q42 台账）、`934498a`（Q43 安全审计）、`80d526c`（beam C8 证据）、`b9abade`（ds C8 阻塞记录）、`3e98a02`（beam M8K8 设计）、`ecdb25f`（beam W2 设计）、`b9b4aa5`/`283e60f`/`c734920`（ds M8N 实现/元数据修复/结果）、`8fb3524`（Q44 M8N 复核）、`69af46a`/`f8c9771`（ds W2 实现/结果）、`f0d5719`（Q45 W2 安全审计）。`69af46a` 与 M8N 共有 `tools/xmnpu_guard.py` 合同登记冲突，按“保留双方合同”最小合并（M8N + W2 合同/注册/plan-check/ELF map 均保留；修复一个花括号/逗号与一处条件重复行合并残留）；其余提交无冲突。最终链：`781bed9..e4e763d`（含冲突解决后 69af46a=`b68b2e7`）。
- **M8N（受控单窗 PASS，M2 仍未达成）**：AB2b-M8N（8 节点 × dispatch=1 共享 B box8，全 8 行 C）真机单窗 PASS（2026-12-29 00:39:25–00:39:26，ts `20261229_004200`）。out 16384B 全比较 16384/16384 bit-exact，sha `6a421aa867a253e59a2b82d7ad8e97a5f8501a5304f6d1ab547049703e382b19`，runner attempts=1 无重试/无变体切换；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后一致。**仅单窗受控探针事实，不构成通用 GEMM/M2 闭环。** 证据：主仓 `artifacts/xmnpu/qa/ab2b_m8n_evidence_20261229_004200/`（result.json 内 `evidence_dir` 为执行时 worktree 路径，未改写历史字段）；产物 `artifacts/xmnpu/p2gemm_static/ab2b_m8n/`。
- **W2（受控单窗 compare FAIL，负语义发现，不得写 PASS）**：AB2b-W2（B box8 + dispatch=2，K=1）真机单窗 compare FAIL（2026-12-29 01:06:53–01:06:54，ts `20261229_011000`，exit 2，FROZEN 生成，单次无重试）。row0=`2*B0` 精确（PASS）；row1 实测为 `3*B1`（= `6*B0`）而非预期 `3*B0`；rows2..7 全零（未写入）；无 NaN/无截断/无异常/无挂死。语义：dispatch=2 × B box8 在该几何下**不复用同一 B row0**，row-offset/选择语义未解；**不得写成 PASS，不得外推为通用 GEMM 结论，不得宣称 C box>1 或生产化完成。** 证据：主仓 `artifacts/xmnpu/qa/ab2b_w2_evidence_20261229_011000/`（result.json `evidence_dir` 为执行时 worktree 路径，未改写历史字段）；产物 `artifacts/xmnpu/p2gemm_static/ab2b_w2/`。
- **C8 仍阻塞**：ds/beam C8 记录与只读审计已入库（`notes/xmnpu-p2-ab2b-c8.md`、`notes/xmnpu-p2-ab2b-c8-evidence.md`、`tools/check_xmnpu_p2_ab2b_c8_blocker.py`）；`c8_blocked=true`，无 3-desc C box8 可证明合同/实例。AB2a/Probe-A/AB2b-B8 旧缺失证据已补齐（主仓 qa 证据目录存在）。
- **Q43/Q44/Q45 审计与 G1 runner 确认**：Q43（runner 安全审计）/Q45（W2 安全审计）指出代码级 G1（runner 脚本未校验远端 runner SHA/存在性）仍在；Q44 复核 M8N host-side 通过（非功能性文案/计数问题不阻塞）。lead 2026-12-29 01:06:37 在 `.devlock`（fd0，flock）持锁内只读确认：`uid=0(root)`、boot_id `26dedf3e-...` 同 boot、设备 runner `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` sha256=`6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`（179896B）；旧笔记 `ae37d85a...`（171072B，2026-12-23）已被当前设备版本覆盖。本次单窗 runner 版本已确认，但代码级 G1 缺口仍未修复（见 `notes/xmnpu-ab2b-probe-ledger.md` §5.1）。
- **测试（主机/离线，mlvenv=`tools/mlvenv/bin/python`，TMPDIR=/vol1；worktree 缺 gitignored fixtures 时对主仓 `artifacts/`、`models/prepared`、`models/golden`、`tools/fsr4/tests`、`tools/npu/out` 建只读临时 symlink，跑后删除）**：M8N `test_xmnpu_p2_tma_probe_ab2b_m8n.py` **16/16 PASS**；W2 `test_xmnpu_p2_tma_probe_w2.py` **18/18 PASS**；AB2a/Probe-A `test_xmnpu_p2_tma_probe_a.py` **17/17 PASS**；AB2b-B8 `test_xmnpu_p2_tma_probe_ab2b.py` **17/17 PASS**；`test_xmnpu_guard.py` **214/214 PASS**（实际数 214，与基线一致）。M8N 生成器 `--emit --check` strict PASS（waived=18），`--no-waiver` FAIL 18（预期）；W2 生成器 `--emit --check` strict PASS（waived=11），`--no-waiver` FAIL 11（预期）。runner `--check`：M8N/W2/AB2b 均 `ok=true`（仅检查，不 `--run`）。`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS, FAILS: []**。`git diff --check` 通过。
- **文档/SDK**：更新 `notes/xmnpu-ab2b-probe-ledger.md`（M8N/W2/C8/G1/边界）、`notes/xmnpu-toolchain-status.md`、`docs/final-report.md`、`docs/xmnpu-v1.0-release-notes-draft.md`、`README.md`（仅事实补注）；同步 `sdk/xmnpu/` 对应 tracked note/tool（guard + AB2b probe/M8N/W2/C8 checker/audit/ledger/review/design notes）。
- **限制**：仅主机/离线，未触设备/adb/su/NPU/重启；不 push；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver。**W2 为 compare FAIL 负语义发现，必须保持 FAIL 记录；不得写 device proven / M2 达成 / C box>1 / 生产化完成。** 验收 3 仍 PARTIAL，M2 仍未达成。

## §173 Round 119（2026-12-29）：AB2b-W3 非线性哨兵单窗 PASS + Q46/Q47/Q48/Q49 审计 批次集成（仅主机/离线；不改验收口径/阈值/guard/模型注册表结论）

- **基线/分支**：`ice/batch-r119` 基于 main `7d0ac58`（R118）。按序 cherry-pick 9 提交：`804aef5`（Q46 W2 结果复核）、`34cb63d`（Q47 生产化差距审计）、`645efd1`（Q48 W3 安全审计）、`4cd20e6`（W3 设计）、`fefea21`（W3 实现：generator/runner/test/guard）、`fd9a73b`（W3 单窗结果记录）、`0a6d28f`（Q49 W3 结果复核）、`d617f5b`（Q50 W4a 前置可行性审计）、`8efbfd2`（Q51 W4a 矩阵/分类器审计）。`fefea21` 与基线 M8N+W2 的 `tools/xmnpu_guard.py` 冲突已合并：保留 AB2a/Probe-A/B8/M8N/W2/W3 全部合同/错误码/ELF/plan SHA/waiver 绑定；W3 仅新增独立 `PLAN_AB2B_W3_*`（8 个非豁免）与 W3 plan SHA/marker 精确门（`c0cedf23…` + `P2-AB2b-W3`），ELF 复用 W2（ELF→W2 模板映射唯一，W3 由 plan SHA+marker 选中）。旧 waived 数保持：AB2a plan 11、B8 18、M8N 18、W2 11、W3 11（W3 复用 W2 policy waived=2×d4c/06+9×d60）；`--no-waiver` 下 W3/W2/B8/M8N/AB2a 对应计划均 FAIL（11/11/18/18/11）。
- **W3（受控单窗 PASS，H1 确认；M2 仍未达成）**：AB2b-W3（B box8 + dispatch=2，K=1，非线性哨兵）设备唯一单窗 PASS（2026-12-29 02:05:00，ts `20261229_020500`，exit 0，attempts=1，无重试/无变体切换）。`classification=both_shift_plus1`（H1：A/B/C 均 +1 行）；row0=(2,4)、row1=(4,12)、`(L,R)=(4,3)`；`out` full 16384B sha `a4d6b2c1e237e7554a511c99818bb8f3efc8834557f769f345efd4b41f696d56`，`out[0:4096]` sha `8d77a91b9d90a46700b2a465ce277d100a96a93b91f710abdf6bdbb0d7ef3a8b` == expected；rows2..7 未判定。boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后一致；health/root 正常；远端目录清理 ok。runner sha `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`（179896B）仅记录（Q45/Q48 G1 代码级缺口仍在）。证据 `artifacts/xmnpu/qa/ab2b_w3_evidence_20261229_020500/`，产物 `artifacts/xmnpu/p2gemm_static/ab2b_w3/`。**W3 PASS ≠ 生产可用 ≠ Gate M2；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）。**
- **边界（Q47/Q48/Q49）**：W3 仅消解 W2 线性碰撞，不外推 rows2..7/其它几何/dispatch/f00-f10 真语义/通用 GEMM；C8 仍阻塞（`c8_blocked=true`）；f00/f10/C box>1 仍阻塞。低危备注：(4,5) 标签差一、health 未含型号/版本、plan 删 marker 可被 W2 合同放行（SHA 门仍在）、`oob_hang` 仅 dry-run。
- **测试（主机/离线，mlvenv=`/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python`；worktree 缺 gitignored fixtures 用主仓只读临时 symlink，跑后删除）**：`test_xmnpu_p2_tma_probe_w3.py` 30/30 PASS；`test_xmnpu_p2_tma_probe_w2.py` 18/18 PASS；`test_xmnpu_p2_tma_probe_m8n.py` 16/16 PASS；`test_xmnpu_guard.py` 214/214 PASS；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（35.2s）。W3/W2 generator `--check` strict PASS（waived=11），`--no-waiver` FAIL 11；W3/W2 `--emit/--check`（临时目录）PASS；W3/W2 runner `--check` PASS。未触设备/未 `--run`；`git diff --check` 通过。
- **限制**：仅主机/离线，不 push；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver；**不得写 device proven / M2 达成 / C box>1 / 生产化完成**；W2 仍为 compare FAIL 负语义发现。

## §174 Round 120（2026-12-29）：AB2b-W4a（dispatch=8、K=1、B box8）实现 + 设备唯一单窗 PASS + Q53 审计 批次集成（仅本地；不改验收口径/阈值/waiver）

- **基线/分支**：`ice/batch-r120` 基于 main `b280dff`（R119）。按序 cherry-pick 4 提交（无冲突）：`5965ffb`（W4a 主机实现 5 文件 `tools/xmnpu_p2_tma_probe_w4a.py`/`tools/xmnpu_p2_tma_probe_w4a_run.py`/`tools/test_xmnpu_p2_tma_probe_w4a.py`/`tools/xmnpu_guard.py` + 测试/合同 + `notes/xmnpu-p2-ab2b-w4a.md`）、`8cfcbb0`（Q53 单窗前独立安全审计 `notes/xmnpu-p2-ab2b-w4a-safety-audit.md`）、`e8d6391`（`notes/xmnpu-p2-ab2b-w4a.md` §10 设备结果）、`fe37512`（Q54 设备结果与证据独立复核 `notes/xmnpu-p2-ab2b-w4a-result-audit.md`）。
- **W4a（受控单窗 PASS，M2 仍未达成）**：AB2b-W4a（dispatch=8、K=1、B box8，复用 W2 128 词 ELF `1b34824c…`，plan `tma_ab2b_w4a_d8k1n512.xkg` sha `c1a98975…`）设备唯一单窗 PASS（2026-12-29 03:10，ts `20261229_031000`，exit 0，attempts=1，无重试/无变体切换）。`classification=h1_exact`，H1 全 8 行 16384B 逐字节 == expected（`out_full_sha256=66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2`；d=0..7 行偏移单位步长 L=2^(d+1)、1 lane=L*(d+2)）；cleanup ok、无 FROZEN；boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后一致；runner SHA 门在 `.devlock` 锁内 `sha256sum` 比对（`remote_runner_sha_ok=true`/`recorded_only=false`；缺失 exit 94/不符 exit 95；pin `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`/179896B；单一 pin，升级须同步更新）。证据 `artifacts/xmnpu/qa/ab2b_w4a_evidence_20261229_031000/`（8 文件）/产物 `artifacts/xmnpu/p2gemm_static/ab2b_w4a/`（6 文件，gitignored，本轮未提交/未改写）。
- **Q53 审计**：有条件批准、无 P0 阻断；P1 残余（d=7 14336B OOB 读—timeout/flock/FROZEN/无重试/boot_id 钉扎下可接受；`device_health` 无型号/版本检查）；P2 三项非阻断待修：① runner 脚本 exit 91/92/93（锁打开/flock/cd 失败）未回显 `RUNNER_RC` → `runner_rc=None` → 分类标 `oob_hang`/`failed_at=remote_runner_sha`（fail-closed 但标签误导）；② `classify_output` 的 `short_ok` 死参数、`VALID_OUTPUT_BYTES` 未用；③ W4a 单测仅 mock 健康路径，健康/boot_id/transition/SHA 负例未落 `test_xmnpu_p2_tma_probe_w4a.py`（审计独立探针 41/41 已证 fail-closed）。
- **Q54 复核（设备结果与证据独立复核，主机离线只读）**：无 P0/P1；证据 8 文件（`sha256sums.txt` sha `ac1f0a5b…`）+ 静态产物 6 文件 SHA/大小全部核对一致；`out.bin` 16384B 与 expected 逐字节一致，独立主机参考（MUL→ADD、两次 f32 舍入、无 FMA）逐位复算相符（16 个非零 float32，行距 2048B，d=0..7 lane0/1 全对）；`input.bin` 解析与合同一致；W4a 单测 34/34、guard 214/214 重跑通过；`runner.txt` `LOCK_ACQUIRED=1`/`RUNNER_SHA_VERIFIED=1`/`RUNNER_RC=0`、`remote_runner_sha_verified=true`/`recorded_only=false`、boot_id/cleanup/FROZEN 均核对；无标签/SHA 不一致。低-1：W4a 笔记 §10 证据目录原为 ds 工作树原始生成路径，已在 §10 补注主仓归档 `artifacts/xmnpu/qa/ab2b_w4a_evidence_20261229_031000/`（两处 8 文件逐字节一致）。低-2：静态产物 `meta.json` `device_verified=false` 与 plan 头 "device NOT RUN" 为跑前生成态（非矛盾，设备 PASS 以 result.json/§10 为准）。Q53 P2 三项沿用待修；f00/f10 钉扎本设备/驱动、C box>1/C_SETUP、W4b K=8、性能/多窗、health 型号/版本断言、单一 runner pin 为后续风险。
- **状态汇总（W4a PASS 不改变生产化阻塞）**：M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；W3 单窗 PASS（受控探针），W2 仍为 compare FAIL 负语义发现；C8 仍阻塞（`c8_blocked=true`）；f00/f10 真语义、C box>1、K=8（W4b）未解；W4a 仅证明单节点 dispatch=8/K=1/B box8 的 H1 全 8 行结构正确性（d=0..7 单位步长行偏移），不外推通用 GEMM/生产路径/性能；P2 生产化阻塞（B box8 描述符/窗口 0x8000 无生产 lowerer、8 节点共享 B 布局无 lowerer、tilegen 硬限 box_rows=1、oracle/interpret 缺口）未变（`notes/xmnpu-p2-ab2b-compiler-production-gaps.md` Q47 + §6 R120 补记）。Gate M2 未达成，验收 3/4 仍 PARTIAL。
- **测试（主机/离线，mlvenv；worktree 缺 gitignored 夹具用主仓只读临时 symlink `artifacts` 整体 /`tools/mlvenv`/`tools/fsr4/tests`/`tools/npu/out`/`models/onnx`/`models/prepared`，跑后删除）**：`test_xmnpu_p2_tma_probe_w4a.py` **34/34 PASS**；`test_xmnpu_p2_tma_probe_w3.py` **30/30 PASS**；`test_xmnpu_p2_tma_probe_w2.py` **18/18 PASS**；`test_xmnpu_guard.py` **214/214 PASS**；`test_xmnpu_p2_gemm_ab2.py` **269/269 PASS**；`artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS（total 49.1s，FAILS: []）**；W4a 生成器 `--check` strict PASS waived=11 / 内部 `--no-waiver` FAIL 11；runner `--check` PRECHECK PASS；旧合同 guard strict PASS（AB2a waived=11、B8 18、M8N 18、W2 11、W3 11、W4a 11）；`git diff --check` 通过。
- **文档/SDK/计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）**：`tools_top_level_py=350`、`notes_md=479`、`notes_top_level_files=482`；`sdk_xmnpu.tracked count=976 file_bytes=24053942`、`sdk_xmnpu.disk count=976 file_bytes=24053942`、`du_bytes=24103118`（commit 前实测 `tools/xmnpu_doc_counts.py --json`；共 4 cherry-pick 提交 + 文档/SDK/计数同步；仅主机/离线）
- **限制**：本轮集成仅主机/离线，不 push；未触设备/adb/su/NPU/重启（W4a 单窗为源分支/lead 既有执行记录，本轮未复跑/未 `--run`）；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver；**不得写 device proven / M2 达成 / 生产化完成**；W4b（K=8）未做；P2 三项待后续修复。

## §175 Round 121（2026-12-29）：AB2b-W4a Q53-P2 修复 + W4b 设计结论 + Q55 字段假设 集成（worktree 本地，host-only）

- **基线/分支**：main `c45838b`（R120）；工作树 `ice/batch-r121`。按序 cherry-pick 3 提交（无冲突）：`ffb068f`→`444b187`（W4a Q53 P2 三项修复，3 文件 + `notes/xmnpu-p2-ab2b-w4a-p2fix.md`）、`117de46`→`f94d561`（W4b 离线设计 `notes/xmnpu-p2-ab2b-w4b-design.md`）、`4be3a1f`→`e85869f`（Q55 字段假设 `notes/xmnpu-p2-tma-field-hypotheses.md`）。
- **内容**：
  - **W4a Q53-P2 三项修复**（不改冻结合同/SHA/waiver）：runner exit 91/92/93 前置失败回显 `RUNNER_RC` 并区分标签（91→`failed_at=lock`、93→`precheck`、无 RUNNER_RC 且无 LOCK_ACQUIRED→lock；94/95 仍 `remote_runner_sha`；124 超时仍 `runner`/`oob_hang`）；删 `VALID_OUTPUT_BYTES` 与 `classify_output(short_ok)` 死参数（生成器 `W4A_VALID_OUTPUT_BYTES=16384` 保留）；W4a 单测 34→46（+12 健康/boot_id/transition/SHA/锁负例）。
  - **W4b 设计结论（离线，未上机）**：**不建议 W4b-full**（单节点 dispatch=8+K=8；H1 下 block d 消费 B 行 d..d+7，d≥1 越 8 行 tensor，d=7 读 14336B 超，无安全 oracle）；M8N（8 节点×dispatch=1×K=8，16384/16384 bit-exact）为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111），后续可泛化 K-loop+C box1；W4b-lite（dispatch=2+K=2）仅可选机制探针（需新 K=2 ELF/合同、lead 单独批准、不阻塞生产）。
  - **Q55 字段结论**：B box8 f00=0x10 已被设备验证（与 box1 相同），f00/f10 低字段非 box 行数编码（行数由 plan P3[1] 承载）；f00/f10 语义未解码；C box>1/C_SETUP 零样本（2-desc C_SETUP 不可照搬）；dispatch 行偏移=box 起点行=blockIdx（单位步长，c29 先验+W3+W4a 支持，泛化未证）；H0 已否证，H1/H3 待证；M8N 为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）。
- **测试（主机/离线，全部实跑）**：`test_xmnpu_p2_tma_probe_w4a.py` **46/46**；`test_xmnpu_p2_tma_probe_w3.py` 30/30；`test_xmnpu_p2_tma_probe_w2.py` 18/18；`test_xmnpu_p2_gemm_ab2_m8n.py` 16/16；`test_xmnpu_guard.py` 214/214；`test_xmnpu_p2_gemm_ab2.py` 269/269；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS。W4a 生成器 `--check` → `AB2bW4a GUARD: PASS (strict precheck; --no-waiver negative=11 FAIL; contract=tma_probe_ab2b_w4a_f32_plan)`；`xmnpu_p2_tma_probe_w4a_run.py --check` → `TMA PROBE-AB2b-W4a RUN PRECHECK: PASS` strict waived=11；旧合同 waiver 未回归（AB2a 11/B8 18/M8N 18/W2 11/W3 11/W4a 11）；W4a 冻结 6 SHA 未变（ELF 1b34824c…/plan c1a98975…/input 379fd698…/expected 66878cb4…/meta 3d7a8973…/SHA256SUMS f462add7…）；`git diff --check` 通过。临时只读夹具链接已清理。
- **文档/SDK/计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）**：`tools_top_level_py=350`、`notes_md=483`、`notes_top_level_files=486`；`sdk_xmnpu.tracked count=980 file_bytes=24108121`、`disk` count=980 file_bytes=24108121、`du_bytes=24157535`。镜像 `sdk/xmnpu/tools/xmnpu_p2_tma_probe_w4a_run.py`、`sdk/xmnpu/tools/test_xmnpu_p2_tma_probe_w4a.py` 与 3 篇新笔记；同步根/SDK README、CHANGELOG、`docs/final-report.md`、`docs/xmnpu-v1.0-release-notes-draft.md`、本 §175、`notes/xmnpu-ab2b-probe-ledger.md` §7、`notes/xmnpu-p2-ab2b-compiler-production-gaps.md` §7、`notes/xmnpu-p3-sdk-sync-20261229-r121.md`。**`sdk/xmnpu/README.md` 在 1561 行历史版上最小 hunk 追加 R121 段（现 1571 行），未整文件覆盖/未丢历史**。
- **限制**：本轮仅主机/离线集成，不 push；未触设备/adb/su/NPU/重启；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver；**不得写 device proven / M2 达成 / 生产化完成**；W4b-full 不建议；W4b-lite 需 lead 单独批准；W4a 的 Q53 P1 残余（d=7 14336B OOB 读可接受、`device_health` 无型号/版本检查）未变；C8/G1/G4/G2/G3/G7 仍阻塞。

## §176 Round 122（2026-12-29）：Q56/Q57 审计笔记集成 + Route A 文档说明同步（worktree 本地，host-only）

- **基线/分支**：main `f0ad84a`（R121）；工作树 `ice/batch-r122`。按序 cherry-pick 2 个 Qwen 只读审计笔记提交（无冲突）：`f6cbe45`→`36f2815`（Q56 `notes/xmnpu-p2-ab2b-production-gap-refresh.md`，AB2b 生产化差距刷新；新增 1 文件 51 行）+ `c0ef6a0`→`4ba0cfe`（Q57 `notes/xmnpu-p2-gemm-route-a-host-audit.md`，Route A f16 conv GEMM 主机覆盖/差距审计；新增 1 文件 74 行）。
- **内容**：
  - **Q56（AB2b 生产化差距刷新，基于 c45838b）**：R118–R120 已集成 M8N/W2/W3/W4a guard/生成器/runner/测试/文档（Q47 G-P0-5/G-P2-2 闭合、G-P1-3 部分闭合）；生产化核心差距未变（无 GEMM f32 IR 节点、tileir box_rows=1/row_tiles>1 拒绝、B 窗口 0x2000 硬编码、无 8 节点共享 B lowerer、oracle/interpret 无 AB2b f32、guard 不校验 p3[1]/f00/f10）。推荐 Route A（现有 f16 conv GEMM 路线，dev-verify PASS）作第一增量；Route B（M8N f32 IR）暂不建议。阻塞：f00/f10 未解码、C box>1 零样本、B 窗口 0x8000 未解码、dispatch 行偏移泛化未证；W4b-full 禁止（OOB）。
  - **Q57（Route A 主机覆盖/差距审计，基于 c45838b）**：Route A（ONNX MatMul/Gemm rank-2/3 → `xmnpu_lowering._lower_gemm` → `xmnpu_convgen.lower_gemm` → 1×1 stock conv f16）主机 E2E 可用；9 个专用测试脚本 316 项 PASS；dev_verify 主机 PASS（M=4,K=64,N=32，plan 1076B/elf 5168B，guard PASS waived=31）。P1-1：CLI `--precision auto` 默认不把 f32 MatMul 路由到 P1（`tools/xmnpu_compile.py:483` gate）→ lowering_unsupported exit 3（诊断清晰）；P1-2：Route A 数值契约 ATOL/RTOL=2e-2（Path C，`notes/xmnpu-p2-gemm-shapes.md` §5）与 roadmap §0 “浮点 ≤1–2 ULP”口径不一致，需验收文档显式声明 GEMM 适用 Path C。P2：f32 API 直调静默 f16、K>=8177 无 split-K、rank-1 诊断非专属、QLinearMatMul 未审计。未触设备。
- **Q57 P1-1/P1-2 文档说明（本轮唯一代码外变更；不改代码/CLI 默认值/合同/waiver/阈值/验收判定）**：在 README、`sdk/xmnpu/README.md`、`docs/xmnpu-v1.0-release-notes-draft.md`（+sdk 镜像）、`sdk/xmnpu/CHANGELOG.md`、`docs/final-report.md`（+sdk 镜像）、本 §176 明确：当前 Route A f32 MatMul 走 CLI 需显式 `--precision f16`（默认 auto/f32 会 exit 3 且诊断清晰）；f16 GEMM route 数值契约采用 Path C 声明的 `atol/rtol=2e-2`（与既有无冲突，不改写旧历史事实/验收判定）。ULP/验收口径仍以 `notes/xmnpu-v1-acceptance.md` 与 `notes/xmnpu-general-compiler-roadmap.md` §0 为准。
- **测试（主机/离线，实跑）**：`tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（FAILS: []）。`git diff --check` 通过。
- **文档/SDK/计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）**：`tools_top_level_py=350`、`notes_md=486`（+Q56/Q57 共 2 篇新 notes）、`notes_top_level_files=489`；`sdk_xmnpu.tracked count=983 file_bytes=24139175`、`disk` count=983 file_bytes=24139175、`du_bytes=24188805`（SDK 镜像新增 Q56/Q57 + R122 sync note 共 3 篇）。同步根/SDK README、`sdk/xmnpu/CHANGELOG.md`、`docs/final-report.md`（+sdk）、`docs/xmnpu-v1.0-release-notes-draft.md`（+sdk）、`notes/xmnpu-toolchain-status.md`（+sdk，本 §176）、`notes/xmnpu-p3-sdk-sync-20261229-r122.md`（+sdk）。
- **限制**：本轮仅主机/离线集成，不 push；未触设备/adb/su/NPU/重启；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver/ULP 口径（`notes/xmnpu-v1-acceptance.md`、`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` §0 未改）；不改代码/CLI 默认值；**不得写 device proven / M2 达成 / 生产化完成**；Q56/Q57 为审计记录，不纳入发布就绪结论；Q58 `notes/xmnpu-p2-qlinearmatmul-int8-audit.md` 未触碰。
## §177 Round 123（2026-12-29）：Q58/Q59 集成（int8 QLinearMatMul 审计 + per-row a_scale/a_zp fail-closed）+ 文档/SDK/计数同步（worktree 本地，host-only）

- **基线/分支**：main `d09e8f1`（R122）；工作树 `.worktrees/ice_batch_r123` / 分支 `ice/batch-r123`。按序 cherry-pick 2 个提交（均基于 f0ad84a，无冲突）：`658aa4e`→`69f0b28`（Q58 `notes/xmnpu-p2-qlinearmatmul-int8-audit.md`，QLinearMatMul/int8 MatMul 路由与覆盖审计，64 行）+ `2f70170`→`c3f2085`（Q59：`tools/xmnpu_int8_ops.py` `_build_qmm` 标量 a_scale/a_zp 校验 + `tools/test_xmnpu_int8_qmm.py` +4 用例共 9/9 + `notes/xmnpu-int8-qmm-ascale-failclosed.md`）。
- **内容**：
  - **Q58（审计，笔记入库）**：覆盖 QLinearMatMul/int8 MatMul 的 importer/IR/lowering/runner/semantic 路由与限制；标注 P1 为 per-row/per-tensor-vector `a_scale/a_zp` 在 plan 生成阶段被静默按标量近似的风险（与 b_scale per-channel 不同语义），以及 importer/语义/runner 的现有边界。
  - **Q59（修复）**：`_build_qmm` 在 plan 生成前对 per-row/non-scalar `a_scale/a_zp` fail-closed（`E_INT8_OP_UNSUPPORTED`）；标量 `[]`/`[1]`/`[1,1]`/等价标量继续放行；`b_scale` per-channel 路径、importer 语义路由、数值语义均未变。
  - **Q58 P1 与 Q59 关系（事实声明）**：Q58 审计识别的 P1（per-row a_scale 编译静默近似）已在同批由 Q59 以 fail-closed 方式修复（非实现 per-row 编译）；当前仓内已 prepared 的两条 int8 模型均为标量 a_scale，验收 1 不受影响；importer/semantic 路由与 b_scale per-channel 行为未变；per-row a_scale/a_zp 的编译路径仍未实现，如需支持需后续单独立项。**不得据此宣称已支持 per-row a_scale。**
- **测试（主机/离线，实跑；worktree 缺 gitignored 夹具时使用临时只读 symlink 指向 main，结束后清理，worktree 保持 clean）**：`tools/test_xmnpu_int8_qmm.py` 9/9 OK；`tools/test_xmnpu_int8_graph_compile.py` 16/16 OK；`tools/test_xmnpu_onnx_int8.py` 3/3 PASS；`tools/test_xmnpu_int8_qdq.py` 6/6 OK；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（total 35.4s，FAILS: []）。`git diff --check` 通过。Q59 行为由新增/既有单测覆盖：`test_scalar_ascale_compiles`、`test_perrow_ascale_failclosed`、`test_perrow_azp_failclosed`、`test_importer_rejects_mismatched_ascale_azp`。
- **文档/SDK/计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）**：见 `notes/xmnpu-p3-sdk-sync-20261229-r123.md`（根+SDK 镜像）。同步根/SDK README、`sdk/xmnpu/CHANGELOG.md`、`docs/final-report.md`（+sdk）、`docs/xmnpu-v1.0-release-notes-draft.md`（+sdk）、`notes/xmnpu-toolchain-status.md`（+sdk，本 §177）、`notes/xmnpu-p3-sdk-sync-20261229-r123.md`（+sdk）；Q58/Q59 两篇笔记镜像至 `sdk/xmnpu/notes/`；SDK 同步 `tools/xmnpu_int8_ops.py` 与 `tools/test_xmnpu_int8_qmm.py`（与根一致）。
- **限制**：本轮仅主机/离线集成，不 push；未触设备/adb/su/NPU/重启；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）；不改其他代码；Q58/Q59 为审计+fail-closed 收口，不代表 per-row a_scale 已支持/已真机验证；不得写 device proven / M2 达成 / 生产化完成。

## §178 Round 124（2026-12-29）：Q60/Q61 Route A GEMM 形状矩阵审计 + stock OC>64 bundle 守卫修复 集成 + 文档/SDK/计数同步（worktree 本地，host-only）

- **基线/分支**：main `eb99c4d`（R123）；工作树 `.worktrees/ice_batch_r124` / 分支 `ice/batch-r124`。按序 cherry-pick 2 个提交（均基于 d09e8f1，无冲突）：`d787e71`→`e297978`（Q60 `notes/xmnpu-p2-gemm-route-a-shape-matrix.md`，Route A f16 conv GEMM 主机形状覆盖矩阵与边界审计，66 行）+ `591c43c`→`b57bb37`（Q61：`tools/xmnpu_lowering.py` 新增 `_emit_gemm_stock_conv` 并统一 3 个 stock GEMM 调用点；`tools/test_xmnpu_gemm_oc_bundle.py` 23/23；`notes/xmnpu-p2-gemm-route-a-oc-guard-fix.md`）。
- **内容**：
  - **Q60（审计，笔记入库）**：24 点形状矩阵实测（M/K/N、rank-2/3、batch、transB、Gemm α/β/C）24/24 expect-met，数值全 PASS（max_abs≤0.002135≪2e-2）；K=8176 接受（任意 N 经 OC chunking）、K>=8177 拒绝（E_LOWERING，split-K 未做）。新发现：bundle guard 缺口——stock 路径（W=1）且 `OC=align16(N)>64` 触发 E_CONV_GEOMETRY（export E_BUNDLE），数值仍 PASS；convgen（W=16 填充）与 OC≤64 全 PASS。CLI 退出码：auto/f32→3、f16→0、guard 失败 bundle→2；P2-1 `lower_graph(precision=f32)` 静默 f16（与 Q57 一致，本批不改）。仅主机，不改代码/测试/CLI，不触设备。
  - **Q61（修复）**：`_emit_gemm_stock_conv` 在 OC>64 且 `OW%16!=0` 时对输入右侧零填充至 align16(OW)、stock conv 跑物理宽后 `copy2d` 切回逻辑列（同 `_emit_conv_image` 宽填充 workaround）；OC≤64 保持 W=1 字节不变（stock 安全类，task-54）；填充后超 smem/非方核回落 convgen。**不改守卫阈值/几何约束/waiver。**
- **边界（必须保持）**：**仅主机仿真**；W=1→16 的 stock 路径尚无真机具体 GEMM 形状验证，**不得宣称 device proven / 生产化完成 / M2 达成**。K>=8177 仍拒绝（split-K 未实现）。Route A P1-1/P1-2（f32 CLI 默认需显式 `--precision f16`、f16 数值契约 Path C `atol/rtol=2e-2`）口径仍待用户/lead 决策，本批不改验收/`AGENTS.md`/roadmap；不得夸大。
- **测试（主机/离线，实跑；worktree 缺 gitignored 夹具时使用临时只读 symlink 指向 main，结束后清理，worktree 保持 clean）**：`tools/test_xmnpu_gemm_oc_bundle.py` 23/23 PASS；`tools/test_xmnpu_gemm_chunking.py` 67/67 PASS；`tools/test_xmnpu_onnx_matmul_rank2_m.py` 24/24 PASS；`tools/test_xmnpu_guard.py` 214/214 OK（32.936s）；`tools/xmnpu_conv_ops.py --check-tpl` 17/17；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（total 35.4s，FAILS: []）。可选附加（实跑）：`test_xmnpu_onnx_matmul_batch.py` 19/19、`test_xmnpu_onnx_matmul_b3.py` 30/30、`test_xmnpu_onnx_matmul_bcast.py` 37/37、`test_xmnpu_onnx_gemm_rank2_m.py` 46/46 PASS。`git diff --check` 通过。
- **文档/SDK/计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）**：见 `notes/xmnpu-p3-sdk-sync-20261229-r124.md`（根+SDK 镜像）。同步根/SDK README、`sdk/xmnpu/CHANGELOG.md`、`docs/final-report.md`（+sdk）、`docs/xmnpu-v1.0-release-notes-draft.md`（+sdk）、`notes/xmnpu-toolchain-status.md`（+sdk，本 §178）、`notes/xmnpu-p3-sdk-sync-20261229-r124.md`（+sdk）；Q60/Q61 两篇笔记镜像至 `sdk/xmnpu/notes/`；SDK 同步 `tools/xmnpu_lowering.py` 与 `tools/test_xmnpu_gemm_oc_bundle.py`（与根一致）。
- **限制**：本轮仅主机/离线集成，不 push；未触设备/adb/su/NPU/重启；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）；不改其他代码；Q61 为 host lowering 修复（非设备验证）；不得写 device proven / M2 达成 / 生产化完成。

## §179 Round 125（2026-12-29）：Route A stock GEMM OC>64 真机单窗复核链集成 + 文档/SDK/计数同步（worktree 本地，本轮未触设备）

- **基线/分支**：main `6a338cd`（R124）；工作树 `.worktrees/ice_batch_r125` / 分支 `ice/batch-r125`。按序 cherry-pick 4 个提交（无冲突）：`36e5c5d`→`60ff8b1`（Q62 复核笔记 `notes/xmnpu-p2-gemm-route-a-oc-guard-review.md`，53 行）+ `3d7294c`→`17014e0`（ds 工具/测试/说明：`tools/xmnpu_dev_verify_gemm_oc.py`、`tools/test_xmnpu_dev_verify_gemm_oc.py`、`notes/xmnpu-p2-gemm-route-a-oc-dev-verify.md`）+ `ae516fe`→`fbf8b35`（单窗结果 `notes/xmnpu-p2-gemm-route-a-oc-dev-verify-result.md`）+ `87197cd`→`297ecd0`（Q63 复核笔记 `notes/xmnpu-p2-gemm-route-a-oc-dev-verify-review.md`，39 行）。
- **内容**：
  - **Q62（独立复核，PASS）**：对 Q61（`591c43c`）主机只读复核；守卫未削弱、helper 逻辑正确、三调用点（flatten/rank-2/batch）均覆盖、OC≤64 字节不变；无 P0/P1；P2 为 flatten/batch 数值用例缺口（非正确性风险，后续可补）。
  - **ds 工具/单窗结果**：新增 `tools/xmnpu_dev_verify_gemm_oc.py`（固定 seed 20261229，ONNX MatMul `M=4,K=256,N=128` f16，compile/interpret/guard 主机预检 + 单窗设备执行协议：持锁/timeout 30/runner sha 门/单次执行/FROZEN/BLOCKED/清理与健康前后）与 18 项主机/fake-adb 测试；结果笔记记录 20261229_070000 唯一单窗 PASS。
  - **Q63（独立复核，PASS）**：对单窗证据独立复算/复现性/协议与安全边界复核通过；无 P0/P1；P2 观察项为严格 ULP 与 attempts 字段缺失。
- **当前状态（R125 新增事实；不重写 R124 历史“仅主机”表述）**：20261229_070000 唯一单窗 PASS：`M=4,K=256,N=128` f16 Route A stock conv 路径（Q61 OC>64 宽填充 W=16）真机单次执行；runner `lock_acquired/sha_verified=true`（runner pin `6cccfb7a…` / 179896B）、boot_id 前后一致（`26dedf3e-08ea-45fa-84f7-a615a0c1101a`）、cleanup ok、无 FROZEN/BLOCKED；`y.bin` 4096B sha `cb417440…`、payload `f36e645d…`；Path C limit `0.086696`，设备 vs f32 逻辑参考 `max_abs=0.001363754`，vs f16 操作数参考 `max_abs=0.000816106`；严格 ULP 诊断 `max=64`、`>1=97`、`>2=57`（不达 ≤1–2 ULP，仅诊断口径，不得当验收通过）。证据归档主仓 `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/`。
- **边界（必须保持）**：仅单形状真机证明；flatten/batch 的 OC>64 数值/真机验证待 Q64/后续；K≥8177 split-K 未实现；Route A P1-1（CLI 默认需显式 `--precision f16`）/P1-2（f16 GEMM 2e-2 Path C 与 roadmap §0 严格 ULP 差异）仍待用户/lead 裁决，本批只写文档，不改代码/默认值/验收。不得宣称 Gate M2 达成、通用 GEMM 或生产化完成。未触 Q64 的 `tools/test_xmnpu_gemm_oc_bundle.py` 改动与 `notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md`。
- **测试（主机/离线，实跑；worktree 缺 gitignored 夹具时使用临时只读 symlink 指向 main，结束后清理，worktree 保持 clean）**：`tools/test_xmnpu_dev_verify_gemm_oc.py` 18/18 PASS；`tools/test_xmnpu_gemm_oc_bundle.py` 23/23 PASS；`tools/test_xmnpu_guard.py` 214/214 OK（32.740s）；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（total 35.5s，FAILS: []）。离线 host precheck：`tools/xmnpu_dev_verify_gemm_oc.py --out-dir /tmp/ice_r125_gemm_oc_host`（默认 host/offline 模式，无 `--run-device --confirm-window`）PASS；`conv_width_pad=1`、W=16/OC=128>64、interpret `max_abs=0.0013637542724609375`（limit 0.0866961669921875）、guard plan/elf_conv/elf_demo/host 全 PASS（waived 42/31/11/None）；未触设备。`git diff --check` 通过。
- **文档/SDK/计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）**：见 `notes/xmnpu-p3-sdk-sync-20261229-r125.md`（根+SDK 镜像）。同步根/SDK README、`sdk/xmnpu/CHANGELOG.md`、`docs/final-report.md`（+sdk）、`docs/xmnpu-v1.0-release-notes-draft.md`（+sdk）、`notes/xmnpu-toolchain-status.md`（+sdk，本 §179）、`notes/xmnpu-p3-sdk-sync-20261229-r125.md`（+sdk）；Q62/Q63/ds 说明/result 4 篇笔记镜像至 `sdk/xmnpu/notes/`；ds 工具/测试同步至 `sdk/xmnpu/tools/`（与根一致）。
- **限制**：本轮仅主机/离线集成，不 push；未触设备/adb/su/NPU/重启；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）；不改其他代码；证据来自既有单窗归档与 Q62/Q63/ds 提交记录，本轮未复跑设备；不得写 device proven（超出该单形状单窗）/M2 达成/生产化完成。

## §180 Round 126（2026-12-29）：Q64/Q65 Route A stock GEMM OC>64 flatten/batch 主机数值测试+独立复核集成 + 文档/SDK/计数同步（worktree 本地，host-only）

- **基线/分支**：main `a3abcc0`（R125）；工作树 `.worktrees/ice_batch_r126` / 分支 `ice/batch-r126`。按序 cherry-pick 2 个提交（无冲突）：`d236f44`→`b41fcc5`（Q64：`tools/test_xmnpu_gemm_oc_flatten_batch.py` 459 行 + `notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md` 31 行）+ `c8c8229`→`7d5bc45`（Q65 独立复核 `notes/xmnpu-p2-gemm-oc-flatten-batch-review.md` 25 行）。
- **内容**：
  - **Q64（主机 interpret/bundle/guard 测试，不改生产代码/guard/合同）**：`test_xmnpu_gemm_oc_flatten_batch.py`（34 断言全 PASS）。flatten（rank-4 NCHW `[1,C,H,W]`→Reshape→MatMul→`[1,N]`，N=128，OC=64/32，K=1024/512）宽填充物理 W=19/pad=1（align16(OW)=16，方窗），max_abs 0.000361/0.000274；OC≤64 对照 W=4 max_abs 0.000245。batch 3D OC>64（`W=16/pad=B`，4 变体：shared B K=64/256、rank-3 B 逐 batch 权重、rank-2 A 广播）max_abs 0.000114–0.000246；OC≤64 对照 W=1 max_abs 0.000109。guard 未削弱（仍拒绝 OC>64/OW%16!=0，接受宽填充 align16(OW) 与 OC<=64 OW=1）。容差 Path C atol/rtol=2e-2（fp64 独立参考，f16 interpret）。
  - **Q65（独立复核，PASS）**：无生产代码改动；测试真实驱动 import_onnx→lower_graph(f16)→compile_graph→interpret→XC.compile_model bundle；无跳过/伪通过；容差/算术/行号核实通过。无 P0/P1；P2-1 未显式声明累加顺序（AGENTS.md §5 要求；实证 2e-2 容差下顺序无关）；P2-2 flatten N>1 的 E_LOWERING 诊断无负例测试（`:7579-7581` 限制仅文档化）。
- **边界（必须保持）**：**flatten/batch 真机执行尚未验证，不宣称 device proven**；R125 已有一条 rank-2 `M=4,K=256,N=128` 单窗 PASS（不扩展为 flatten/batch 真机证明）。flatten 全窗 stock 需方窗（KH==KW）；非方窗回退 convgen（数值仍正确）；flatten 融合当前要求 N=1（`:7579-7581`）。不写 Gate M2/验收达成；不改旧历史事实；不改生产代码/guard/合同/waiver/阈值/验收判定。
- **测试（主机/离线，实跑；worktree 缺 gitignored 夹具时使用临时只读 symlink 指向 main，结束后清理，worktree 保持 clean）**：`tools/test_xmnpu_gemm_oc_flatten_batch.py` 34/34 PASS；`tools/test_xmnpu_gemm_oc_bundle.py` 23/23 PASS；`tools/test_xmnpu_gemm_chunking.py` 67/67 PASS；`tools/test_xmnpu_guard.py` 214/214 OK（33.060s）；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（total 35.7s，FAILS: []）。`git diff --check` 通过。
- **文档/SDK/计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）**：见 `notes/xmnpu-p3-sdk-sync-20261229-r126.md`（根+SDK 镜像）。同步根/SDK README、`sdk/xmnpu/CHANGELOG.md`、`docs/final-report.md`（+sdk）、`docs/xmnpu-v1.0-release-notes-draft.md`（+sdk）、`notes/xmnpu-toolchain-status.md`（+sdk，本 §180）、`notes/xmnpu-p3-sdk-sync-20261229-r126.md`（+sdk）；Q64 测试 + Q64/Q65 两篇笔记镜像至 `sdk/xmnpu/`。
- **限制**：本轮仅主机/离线集成，不 push；未触设备/adb/su/NPU/重启；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）；不改生产代码/测试逻辑/guard/合同；Q64/Q65 为主机测试+审计记录，不得写 device proven（超出 R125 单形状单窗）/M2 达成/生产化完成。

## §181 Round 127（2026-12-29）：Q66/Q67/Q68/M8N 方案/ds flatten+batch 工具/Q69 集成 + 文档/SDK/计数同步（worktree 本地，host-only）

- **基线/分支**：main `6a118e5`（R126）；工作树 `.worktrees/ice_batch_r127` / 分支 `ice/batch-r127`。按序 cherry-pick 6 个提交（无冲突）：`49472da`→`1765a73`（Q66：Route A stock GEMM OC>64 flatten/batch 真机验证主机预审与最小方案，`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-prep.md`）+ `884505b`→`5ea961c`（Q67：R113 twin-table 只读审计，`notes/xmnpu-r113-docs-twin-table-audit.md`）+ `1cc4385`→`2b7a54c`（Q68：按 Q67 实施 release-notes §7 最小清理；根/SDK `docs/xmnpu-v1.0-release-notes-draft.md` 镜像 `cmp` 逐字节一致；`notes/xmnpu-r113-docs-cleanup-applied.md`）+ `fc4c8dd`→`cee067a`（beam：AB2b-M8N 生产化接入方案设计，`notes/xmnpu-p2-m8n-production-plan.md`；推荐固定几何 opt-in M=8,K=8,N=512；Route A 仍默认；仅设计/待 lead 用户决策，不实施）+ `e7e0cb9`→`b47161f`（ds：flatten/batch 真机验证工具+离线自测+说明，`tools/xmnpu_dev_verify_gemm_flatten_batch.py`、`tools/test_xmnpu_dev_verify_gemm_flatten_batch.py`、`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify.md`）+ `c59f13a`→`fc95534`（Q69：flatten/batch 真机验证工具单窗前安全审计，`notes/xmnpu-p2-gemm-route-a-flatten-batch-safety-audit.md`，主机侧只读离线）。
- **内容**：
  - **Q66（预审）**：flatten/batch 真机验证主机预审与最小方案（单窗/持锁/runner pin/默认不触设备口径）；仅笔记。
  - **Q67/Q68（文档/草稿清理）**：Q67 审计 R113 twin-table；Q68 按审计实施 release-notes §7 最小清理（标题/引言/R113 段/R115 skip 行去重/R116-R117 状态更新），根/SDK 镜像同步并 `cmp` 一致；**仅文档/草稿清理，未改验收判定/历史事实**。
  - **beam M8N 方案（设计-only）**：固定几何 opt-in M=8,K=8,N=512 生产化接入建议；未实现、未验证；Route A 仍默认；Gate M2 未达成；不得宣称生产化完成。
  - **ds flatten/batch 工具 + Q69 安全审计**：新增 `xmnpu_dev_verify_gemm_flatten_batch.py`（host/offline precheck 默认；`--run-device --confirm-window` 才触设备单窗）与 36 项主机自测；Q69 为单窗前主机侧只读安全审计记录。**设备窗结果不写入本批（另行 R128），不得声称任何新设备 PASS/FAIL**；Q69 非设备执行授权。
- **边界（必须保持）**：本轮不纳入 M1（另一任务）、Q70（运行中）、ds 设备结果。f00/f10、C box>1、B 窗口仍阻塞。Q67/Q68 未改验收判定/历史事实。M8N 方案未实现/未验证。ds 工具仅主机自测/precheck 通过，不得写 device proven（超出 R125 单形状单窗）/M2 达成/生产化完成。
- **测试（主机/离线，实跑；worktree 缺 gitignored 夹具时使用临时只读 symlink 指向 main，结束后清理，worktree 保持 clean）**：`tools/test_xmnpu_dev_verify_gemm_flatten_batch.py` 36/36 PASS（10.896s）；`tools/test_xmnpu_gemm_oc_bundle.py` 23/23 PASS；`tools/test_xmnpu_guard.py` 214/214 OK（5.863s）；`artifacts/xmnpu/qa/run_local_tests.py` PASS（FAILS: []，total 38.1s；按当前 QA 清单全绿通过）。ds 工具默认 host/offline precheck（不触设备，不传 `--run-device`）：`--shape batch` PASS（W=16/OC=128>64、interpret max_abs=0.0013804435729980469）；`--shape flatten` PASS（W=19/OC=128>64、interpret max_abs=0.000881195068359375）；无未跟踪产物。`git diff --check` 通过；根/SDK `docs/xmnpu-v1.0-release-notes-draft.md` `cmp` 一致。
- **文档/SDK/计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）**：见 `notes/xmnpu-p3-sdk-sync-20261229-r127.md`（根+SDK 镜像）。同步根/SDK README、`sdk/xmnpu/CHANGELOG.md`、`docs/final-report.md`（+sdk）、`docs/xmnpu-v1.0-release-notes-draft.md`（+sdk，cmp 一致）、`notes/xmnpu-toolchain-status.md`（+sdk，本 §181）、`notes/xmnpu-p3-sdk-sync-20261229-r127.md`（+sdk）；Q66/Q67/Q68/M8N/ds-dev-verify/Q69 6 篇笔记 + ds 工具/测试镜像至 `sdk/xmnpu/`。
- **限制**：本轮仅主机/离线集成，不 push；未触设备/adb/su/NPU/重启；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）；不改编译器/guard/合同/waiver/阈值/验收判定；不得写 device proven（超出 R125 单形状单窗）/M2 达成/生产化完成。



## §186 Round 132（2026-12-29）：Q88/Q89 静态解码 + P0-B/W4b-lite 离线实现/评审集成（worktree 本地，host-only；Q90 暂缓）

- **基线/分支**：main `b79b873`（R131）；工作树 `.worktrees/ice_batch_r132` / 分支 `ice/batch-r132`。本批待 ff-only 入 main，R132 hash 待本批提交后确定。
- **cherry-pick（按序；commit 5 guard 冲突已解）**：`505f8d7`→`593bc3e`（Q88 `notes/xmnpu-p2-tma-vendor-decode.md`）+ `ea5fb7c`→`a68c882`（Q89 `notes/xmnpu-p2-tma-vendor-function-decode.md`）+ `e6aa867`→`da970ab`（P0-B C box2 plan-only 离线实现：`tools/xmnpu_p2_tma_probe_p0b.py`/`_run.py`/`test_...`+guard 合同 `tma_probe_ab2b_p0b_cbox2_f32[_plan]`+8 PLAN_AB2B_P0B_*+note）+ `a3bae01`→`8da8ff8`（P0-B beam 安全评审 note）+ `97b3b39`→`36685f1`（W4b-lite dispatch=2,K=2,B box2 离线实现：`tools/xmnpu_p2_tma_probe_w4b_lite.py`/`_run.py`/`test_...`+guard 合同 `tma_probe_ab2b_w4b_lite_f32[_plan]`+8 PLAN_AB2B_W4B_*+note）+ `0566b9d`→`692eab2`（W4b-lite beam 安全/语义评审 note）。
- **guard 冲突处理**：仅 `tools/xmnpu_guard.py`（同基线插入）；按 hunk 合并保留 P0-B + W4b-lite 两套合同/常量/登记与 template 分发（P0-B 复用 B8 checker；W4b-lite 自身 checker）；**未删除/放宽任何旧合同/旧 waiver/旧 SHA**。
- **Q90 暂缓注记（不改历史评审原文）**：Q90（`2be7ad2`，`qwen/p2-tma-vendor-decode-review`，未入本批）将 Q89“窗口字低32=基址”由[强推断]降为[待证/推断]，并指出若低32=基址且窗 size 固定（C box1 `[0x4000,0x4800)` size=0x800）则 P0-B C box2 `0x1000>0x800` 存在溢出风险、W4b-lite B 窗 `[0x8000,0x9000)` 亦需同语义重审。**P0-B/W4b-lite：离线实现/beam 评审批复完成，但设备窗暂缓、未批准；未触设备、不宣称 PASS/设备验证；离线 plan/工件不作生产/验收依据**（a3bae01/0566b9d 原文不改）。顺序 P0-B 先于 P0-D；任一单窗需 Q90 结论落地后 lead 批准。C box>1、f00/f10 精确语义仍未解；D1–D9 待决。
- **验证（主机/离线；临时只读 symlink 指向主仓 artifacts/tools/mlvenv/fsr4 tests，跑后仅删 symlink，git status 干净）**：P0-B 38/38；W4b-lite 39/39；guard 214/214（0 fail/0 err）；P0-B emit/check strict PASS waived=18、`--no-waiver` FAIL18；W4b-lite strict PASS waived=12、`--no-waiver` FAIL12；runner --check PASS（P0-B/W4b-lite）；runner --dry-run 仅打印计划（无 adb/su）；QA 30/30 PASS（FAILS=[]，real 38.4s）；`git diff --check` 通过。
- **文档/SDK**：根+SDK README/CHANGELOG/final-report/release-notes/acceptance/status 同步 R132+Q90 暂缓注记；镜像 6 篇新笔记 + P0-B/W4b-lite 工具/测试/guard；新增 `notes/xmnpu-p3-sdk-sync-20261229-r132.md`（根+SDK）。未改 AGENTS/roadmap/.gitignore/验收判定/阈值/默认行为。未触设备/未 push。

## §189 Round 135（2026-12-29）：Q95 窗口语义 + P0-D-safe 单窗 PASS / P0-A V1 单窗 FAIL 设备结果 + Q96/Q97 台账修正 集成（worktree 本地，host-only）

- **基线/分支**：main `ad18c98`（R134）；工作树 `.worktrees/beam_batch_r135` / 分支 `beam/batch-r135`。本批待 ff-only 入 main，R135 hash 待本批提交后确定。
- **cherry-pick（按序，无冲突）**：`54bfb28`→`d2d5034`（Q95 窗口语义静态逆向 `notes/xmnpu-p2-window-parser-decode.md`，53 行）+ `2e83137`→`08cfd8d`（P0-D-safe 单窗 PASS 结果 `notes/xmnpu-p2-ab2b-p0d-b8-device-result.md`，34 行）+ `bf3818d`→`0fbdd4c`（P0-A runner 清理 REMOTE_GONE/FROZEN，runner 清理改动）+ `40d7849`→`81ec1c4`（P0-A V1 单窗 FAIL 结果 `notes/xmnpu-p2-ab2b-p0a-v1-device-result.md`，36 行）+ `670ff62`→`a5262f2`（beam 安全评审更新）+ `2fad531`→`ae06ddb`（V1 FAIL 分析）+ `bc9ab5e`→`d9baecb`（f00/f10 深解码）+ `b354e49`→`222ff82`（窗语义暂缓重评）+ `10ba5d3`→`293cd53`（Q96 台账更新）+ `fb87471`→`6eb6b15`（Q97 复核）+ `5abe363`→`4428cd9` + `1514414`→`a68c909`（Q97 修正）。
- **内容/边界**：P0-D-safe 单窗 **PASS**（h1_exact、rows2..7 零、Path C max_abs 0；证据 `ab2b_p0d_evidence_20261229_120000/`）；P0-A V1 单窗 **FAIL**（fail-closed FROZEN、row0 garbage/nan；证据 `ab2b_p0a_v1_evidence_20261229_120500/`）。V3 **暂不批准**；V2 deferred/不可排窗；P0-B C box2 暂缓；W4b-lite 不运行（已被 P0-D-safe 取代）。Q95 窗口语义部分采信：lo32 基址/size 由 box 推导仍 **[推断]**；f00/f10 未完全解码。Route A 参考不入 AB2b 验收；D1–D9 待用户；Q93/Q94/beam/Q95 已 lead 复核。**不宣称 M2/验收变化/发布就绪**；不改 AGENTS/roadmap/.gitignore/验收判定/阈值/默认行为；未触设备/不 push。
- **验证（主机/离线）**：`run_local_tests.py` 30/30 PASS（real 42.6s，FAILS: []）；`test_xmnpu_p2_tma_probe_p0a.py` 34/34 PASS（23.967s）；`test_xmnpu_p2_tma_probe_p0d_b8.py` 31/31 PASS（11.757s）；`test_xmnpu_guard.py` 214/214 PASS（57.991s）；`git diff --check` 通过。
- **文档/SDK**：镜像 9 篇 notes 到 `sdk/xmnpu/notes/`；根+SDK README/CHANGELOG/final-report/release-notes/acceptance/toolchain-status 同步 R135 事实；新增 `notes/xmnpu-p3-sdk-sync-20261229-r135.md`（根+SDK）。未改 AGENTS/roadmap/.gitignore/验收判定/阈值/默认行为。

## §188 Round 134（2026-12-29）：Q93/beam 安全评审/Q94 窗前审计 + ds P0-A/P0-D-safe 离线实现/修复 集成（worktree 本地，host-only）

- **基线/分支**：main `82d8120`（R133）；工作树 `.worktrees/ice_batch_r134` / 分支 `ice/batch-r134`。本批待 ff-only 入 main，R134 hash 待本批提交后确定。
- **cherry-pick（按序，无冲突）**：`3ade897`→`04e950a`（Q93 设计复核 `notes/xmnpu-p2-ab2b-p0a-p0d-design-review.md`，39 行）+ `5c5d4cc`→`cee4b7f`（beam 安全评审 `notes/xmnpu-p2-ab2b-p0a-p0d-safety-review.md`，34 行）+ `a883185`→`9528dae`（Q94 窗前审计 `notes/xmnpu-p2-ab2b-p0d-window-audit.md`，39 行）+ `cdb404b`→`acfe9b7`（ds P0-A V1/V3/V2 + P0-D-safe B box8 离线实现：生成器/runner/测试/guard/note）+ `891500d`→`5099619`（ds P0-A plan 绑定修复：V1/V3 新 plan/SHA/新合同，不复用 B8 plan；V2 `--run` REFUSED/DEFERRED）。
- **内容/边界**：P0-A V1/V3 离线实现已修（不复用 B8 plan；V2 deferred 且 runner 拒绝）；P0-D-safe 离线实现已修且 Q94 判定可有条件单窗候选，但**设备结果不在本批（结果另行 R135；若过程中到达也忽略，仅记“结果另行 R135”）**。**不得把离线 PASS 写成真机 PASS；不得声称任何新设备 PASS/FAIL/窗口结果。** P0-B/原 W4b-lite 设备窗仍暂缓；未解决 f00/f10/C box>1/窗语义；M2 未达；验收 1/2 PASS、3/4 PARTIAL 不变；D1–D9 待用户决定。不纳入 Q95（进行中）与 ds P0-D-safe 设备窗口结果（R135）。不改代码逻辑/guard 合同语义外的历史事实（仅集成 ds 已有提交）；不改 AGENTS/roadmap/.gitignore/验收判定/阈值/默认行为；未触设备/未 push。
- **验证（主机/离线）**：`test_xmnpu_p2_tma_probe_p0a.py` 33/33 PASS（24.098s）；`test_xmnpu_p2_tma_probe_p0d_b8.py` 31/31 PASS（12.154s）；`test_xmnpu_guard.py` 214/214 PASS（64.261s，failures=0 errors=0 skipped=0）；旧套件 B8 17/17、AB2a 17/17、M8N 16/16、P0-B 38/38、W4b-lite 39/39、W4a 46/46、W2 18/18、W3 30/30 PASS；`run_local_tests.py` 30/30 PASS（real 38.3s，user 159.72s，sys 7.33s，FAILS: []；临时只读 symlink 指向 main gitignored 夹具，跑后清理）；`git diff --check` 通过。
- **文档/SDK**：镜像 Q93/beam 安全评审/Q94/ds P0-A/P0-D note 到 `sdk/xmnpu/notes/`；根+SDK README/CHANGELOG/final-report/release-notes/acceptance/toolchain-status 同步 R134 事实；新增 `notes/xmnpu-p3-sdk-sync-20261229-r134.md`（根+SDK）。未改 AGENTS/roadmap/.gitignore/验收判定/阈值/默认行为。

## §187 Round 133（2026-12-29）：Q90 独立复核 + beam Q90 重排设计/实现规格 + Q91/Q92 台账修正 集成（worktree 本地，host-only）

- **基线/分支**：main `480846c`（R132）；工作树 `.worktrees/ice_batch_r133` / 分支 `ice/batch-r133`。本批待 ff-only 入 main，R133 hash 待本批提交后确定。
- **cherry-pick（按序，无冲突）**：`2be7ad2`→`ad7fb28`（Q90 独立复核 `notes/xmnpu-p2-tma-vendor-decode-review.md`，29 行；将窗口低32=基址降为[待证/推断]，P0-B 风险重述，f10 bits3:1 推断，不支持当前 P0-B 单窗）+ `e6723d7`→`69b2d25`（beam Q90 重排设计包 `notes/xmnpu-p2-ab2b-p0-design-pack.md`，+104 行；P0-B/原 P0-D 暂缓，P0-A V1→V3→V2，P0-D-safe B box8 窗 `[0x8000,0xC000)`）+ `43c3cb8`→`48864b5`（同一设计包 +17 行实现级规格，总 121 行）+ `ef51f29`→`be5ebc2`（Q91 台账更新 `notes/xmnpu-ab2b-probe-ledger.md`：校正 4 处 size/5 处过期记录、新增 M8N/W2 SHA、§8 核对补记）+ `8c57dc2`→`e4a79e9`（Q92 独立复核 `notes/xmnpu-p2-ab2b-ledger-update-review.md`，32 行，PASS 但 2 P1）+ `fd2910e`→`b217d6f`（Q92 P1 修正落地同台账 +7/-6：Probe-A 证据路径、§8.5 顺序改 Q90 重排、可选项；须在 ef51f29 之后应用）。
- **内容/边界**：R133 仅集成 Q90/Q91/Q92 与 beam 重排设计；**不改代码/guard/合同/waiver/阈值/验收/AGENTS/roadmap/.gitignore，不触设备、不 push**。Q90 否定了“窗口低32=基址已证”的说法（改为[待证/推断]）并指出若窗 size 固定，P0-B C box2 有溢出风险；**P0-B 与原 W4b-lite 设备窗暂缓、未经批准不得 `--run`**；下一步为 P0-A V1/V3/V2 + P0-D-safe（B box8）离线实现（不在本批）；窗口语义未定前不做 P0-B/P0-C/原 W4b-lite。**不纳入** ds 的 P0-A/P0-D-safe 实现（另一工作树，R134）与 Q93 设计独立复核（进行中）；不得写入任何新的设备 PASS/FAIL 结论或设备窗批准。不宣称任何 M2/验收变化；Q91/Q92/e6723d7 行数事实据实测（e6723d7 +104/43c3cb8 +17=121；Q91 +67/-10；Q92 修正 +7/-6）。D1–D9 仍未决。
- **验证（主机/离线）**：`run_local_tests.py` 30/30 PASS（临时只读 symlink 指向 main 跑后清理）；`git diff --check` 通过；根/SDK 同名文档 cmp 通过；`tools/xmnpu_doc_counts.py --json` 计数写入 R133 同步记录。未触设备/未 push。
- **文档/SDK**：根+SDK README/CHANGELOG/final-report/release-notes/acceptance/status 同步 R133 事实；镜像 Q90 复核笔记、beam 设计包（121 行）、Q92 复核笔记、修正后的 `notes/xmnpu-ab2b-probe-ledger.md`（root/SDK 一致）；新增 `notes/xmnpu-p3-sdk-sync-20261229-r133.md`（根+SDK）。未改 AGENTS/roadmap/.gitignore/验收判定/阈值/默认行为。

## §185 Round 131（2026-12-29）：Q82–Q87 发布卫生/手册/SDK 镜像审计集成 + 2 篇 notes 漂移修复（worktree 本地，host-only）

- **基线/分支**：main `96e31f1`（R130）；工作树 `.worktrees/ice_batch_r131` / 分支 `ice/batch-r131`。本批待 ff-only 入 main，R131 hash 待本批提交后确定。
- **cherry-pick（按序，无冲突）**：`bd4e749`→`a5f929e`（Q82 `notes/xmnpu-v1-release-hygiene-audit.md`）+ `24e5a9f`→`f876a80`（Q83 掩码 `sdk/docs/onfix_1063667.html` 两处会话级 CSRF token 为 `[REDACTED]`；同步 4 篇 SDK notes：`xmnpu-general-compiler-roadmap.md`、`xmnpu-mimo-xiaoai-assets-inventory.md`、`xmnpu-p3-sdk-sync-20261228-r109.md`、`xmnpu-v1-release-matrix.md`；新增 `notes/xmnpu-v1-release-hygiene-fixes.md`）+ `ff2e648`→`87d341a`（Q84 `notes/xmnpu-v1-release-runbook.md`）+ `a2846f7`→`dfe7d33`（Q85 `notes/xmnpu-v1-sdk-tools-mirror-audit.md`）+ `9d32588`→`1a05e21`（Q86 `notes/xmnpu-v1-release-runbook-validation.md`）+ `ae0cb8d`→`c95c340`（Q87 更新 `notes/xmnpu-v1-release-runbook.md`）。
- **额外独立提交**：`2aaadae`（`docs/notes: R131 同步 2 篇 notes 漂移`）修复 root↔SDK 同名不一致（以 root `notes/` 为源，逐字节同步）：`notes/xmnpu-p1-sdk-sync-20261225-layernorm.md`、`notes/xmnpu-p1-sdk-sync-20261225-negabs-layouts.md`（SDK 侧多余历史头部已对齐 root）。其余同名 notes 经 cmp 已一致（DIFF_COUNT 0，排除 README）。
- **Q83 安全核查**：仅 `sdk/docs/onfix_1063667.html` 存在且两处 token 已 `[REDACTED]`（meta csrf-token + JS `_token`）；root 无 `docs/onfix_1063667.html`；仓内敏感串检查命中均为 `[REDACTED]`/禁令文本/审计记录，无真实 token。
- **B/C 决策标注（未纳入）**：B 类 `test_xmnpu_reduce_anyd_optin.py` 与 C 类 `tools/npu`/`tools/fsr412` **仍待用户/lead 决策**；本批不新增到 SDK、不改 guard/合同/waiver/CLI/验收/阈值；同步记录见 `notes/xmnpu-p3-sdk-sync-20261229-r131.md`。
- **文档/SDK 同步**：根+SDK README/CHANGELOG/final-report/release-notes-draft/acceptance/toolchain-status 更新 R131 事实（R130 hash=96e31f1 补实；R131 hash 待定）；镜像 Q82–Q87 六篇笔记与 R131 同步记录到 `sdk/xmnpu/notes/`；root/SDK 同名 docs/notes（排除 README）cmp SAME。
- **验证（主机/离线）**：`run_local_tests.py` 30/30 PASS（worktree 缺 gitignored 夹具时使用临时只读 symlink 指向 main，跑后清理）；`git diff --check` 通过；`git diff --name-only 96e31f1..HEAD` 无保护文件/代码改动（仅 docs/notes/sdk docs/notes/CHANGELOG/README/onfix 掩码）；`xmnpu_doc_counts.py --json` 计数写入同步记录。未触设备/未 push/未改 AGENTS/roadmap/.gitignore/代码/阈值/验收判定/默认行为。验收 3/4 仍 PARTIAL，M2 未达成，D1–D9 待决，不宣称发布就绪/已归档。
## §184 Round 130（2026-12-29）：Q76–Q81 文档/SDK/证据声明同步（worktree 本地，host-only）

- **基线/分支**：main `6568c9f`（R129）；工作树 `.worktrees/ice_batch_r130` / 分支 `ice/batch-r130`。本批待 ff-only 入 main，R130 hash 待定（不写死）。
- **内容**：按序集成 Q76–Q81 笔记（`b71bb42`/`8dad804`/`a761d0f`/`983fcaa`/`37b5f84`/`0c1c930`，仅 notes）并应用 Q81 `[可立即应用]` 文档替换/同步：根+SDK README/CHANGELOG/final-report/release-notes/acceptance/toolchain-status 当前事实与镜像对齐；新增 `notes/xmnpu-p3-sdk-sync-20261229-r130.md`（根+SDK）；镜像 Q76–Q81 笔记到 `sdk/xmnpu/notes/`。
- **边界**：不改 AGENTS/roadmap/.gitignore/验收判定/阈值/guard/代码/CLI/默认行为。QA runner gitignored（Q73 待裁决，本批不实施）。证据 manifest 方案 A（Q80），D7 批准前不宣称“已归档/随仓分发”。P1-1/P1-2/D1–D9 待用户/lead 决策（见 `notes/xmnpu-v1-release-decision-brief.md`）。未触设备/未 push。

## §183 Round 129（2026-12-29）：P2-1 lower_graph(f32) fail-closed + Q74/beam 评审 + Q75 性能证据审计 批次集成（worktree 本地，host-only）

- **基线/分支**：main `434805e`（R128）；工作树 `.worktrees/ice_batch_r129` / 分支 `ice/batch-r129`。按序 cherry-pick 4 个提交（无冲突）：`f37a0d0`→`71cf162`（P2-1：`tools/xmnpu_lowering.py` `_lower_gemm` 对 `precision='f32'` 非量化 MatMul/Gemm fail-closed（E_DTYPE），与 `compile_model/CLI` 同口径；新增 `tools/test_xmnpu_lower_graph_f32_failclosed.py` 6 项 + `notes/xmnpu-p2-gemm-lower-graph-f32-fail-closed.md`）+ `17cc6dd`→`4858e3d`（Q74：独立复核 Q70 Route A 精度/CLI 契约备忘，`notes/xmnpu-p2-gemm-route-a-precision-memo-review.md`）+ `711043d`→`b3637b9`（beam：P2-1 独立代码/测试评审 PASS，`notes/xmnpu-p2-gemm-lower-graph-f32-failclosed-review.md`）+ `078f186`→`1245fef`（Q75：验收 3“同精度设备性能 A/B”证据最终审计，`notes/xmnpu-v1-perf-evidence-final-audit.md`）。
- **内容**：
  - **P2-1（f37a0d0/71cf162）**：仅使直接 API `lower_graph(precision='f32')` 对非量化 MatMul/Gemm fail-closed（E_DTYPE），与 `compile_model/CLI` f32 不可用口径一致；**不新增 f32 计算路径**；既有 f16/量化/conv/Route A/AB2b 路径不变；quant f32 路由（`needs_int8_lowering` / int8 lowering）不变（测试覆盖）。
  - **Q74（17cc6dd/4858e3d）**：独立复核 Q70，P1-1/P1-2/P2-1 实测复现核对通过；无 P0/P1；P2-1 已由本批 fail-closed 收口；P1-1/P1-2 仍待用户/lead 裁决（本批不改 AGENTS/CLI 默认/验收口径）。
  - **beam 评审（711043d/b3637b9）**：PASS；无 P0/P1；确认 P2-1 仅 fail-closed、不改合同/数值路径/quant 路由。
  - **Q75（078f186/1245fef）**：验收 3 仍为 **PARTIAL（不得写 PASS）**；无同精度设备 A/B / 无手写同图基线 / 无 ORT GPU-xnnl 对比；M2 不能由此项单独关闭；不构成 Gate M2/M3/验收 3 达成。
- **边界（必须保持）**：本轮不并入 Q76–Q80/Q78 决策（R130）。不改 `AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`（+SDK 镜像）、`.gitignore`、CLI 默认、guard/阈值/合同/waiver/验收判定。P1-1（auto/f32 MatMul 产品口径）/P1-2（AGENTS ULP 旧措辞 vs roadmap §0 Path C）仍待用户/lead 决策；Q73 runner 版本化/`xmnpu_qa_repro.py` 26→30 同步仍待裁决。不得宣称 Gate M2/M3/验收 3 达成。
- **测试（主机/离线，实跑；worktree 缺 gitignored 夹具时使用临时只读 symlink 指向 main，结束后清理并 restore 误删 tracked `tools/fsr4`/`tools/npu` 文件，worktree 保持 clean）**：`tools/test_xmnpu_lower_graph_f32_failclosed.py` 6/6 PASS；`tools/test_xmnpu_gemm_chunking.py` 67/67 PASS；`tools/test_xmnpu_onnx_matmul_rank2_m.py` 24/24 PASS；`tools/test_xmnpu_guard.py` 214/214 PASS（32.698s）；`tools/test_xmnpu_p3_compat.py` 6/6 PASS（66.956s）；`artifacts/xmnpu/qa/run_local_tests.py` 30/30 PASS（37.7s，FAILS: []；首跑因 worktree 缺 fsr4 测试夹具/runner 环境问题失败项，补齐只读 symlink 后重跑全绿）。`git diff --check` 通过。轻量 API 核验由新增单测覆盖（direct lower_graph f32 MatMul/Gemm fail-closed + f16 正常）；未触设备。
- **文档/SDK/计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）**：见 `notes/xmnpu-p3-sdk-sync-20261229-r129.md`（根+SDK 镜像）。同步根/SDK README、`sdk/xmnpu/CHANGELOG.md`、`docs/final-report.md`（+sdk）、`docs/xmnpu-v1.0-release-notes-draft.md`（+sdk，cmp 一致）、`notes/xmnpu-toolchain-status.md`（+sdk，本 §183）、`notes/xmnpu-p3-sdk-sync-20261229-r129.md`（+sdk）；4 篇新笔记 + `sdk/xmnpu/tools/{xmnpu_lowering.py,test_xmnpu_lower_graph_f32_failclosed.py}` 镜像同步。
- **待决（未改）**：`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`（+SDK 镜像）、`.gitignore`、`tools/xmnpu_qa_repro.py`（+SDK 镜像）、CLI 默认、guard/阈值/合同/waiver/验收判定；P1-1/P1-2；Q73 runner/计数版本化；Q76–Q80/Q78（R130）。
- **限制**：本轮仅主机/离线集成，不 push；未触设备/adb/su/NPU/重启；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）；不改编译器行为/guard 逻辑/合同/waiver/阈值/验收判定（P2-1 为已复核的 fail-closed 收口，不新增 f32 计算路径）；不得写 device proven / M2/M3/验收 3 达成 / 生产化完成。
## §182 Round 128（2026-12-29）：M1 + ds flatten/batch 结果 + Q70/Q71/Q72/Q73 集成 + 文档/SDK/计数同步（worktree 本地，host-only）

- **基线/分支**：main `f0c8ac2`（R127）；工作树 `.worktrees/ice_batch_r128` / 分支 `ice/batch-r128`。按序 cherry-pick 6 个提交（无冲突）：`1bef634`→`38cdf1e`（ice/M1：`tools/xmnpu_guard.py` registry 文案（B8/M8N/W2/W3/W4a 实际设备状态）+ `tools/test_xmnpu_p2_tma_probe_m8n.py` 2 个 p3[1] 负例 + `notes/xmnpu-m8n-guard-qa-hardening.md`）+ `a74e462`→`6c5b403`（ds：`notes/xmnpu-p2-gemm-route-a-flatten-batch-dev-verify-result.md`，batch 20261229_063500 + flatten C32 20261229_063600 单窗结果）+ `afa7914`→`7776172`（Q70：`notes/xmnpu-p2-gemm-route-a-precision-contract-memo.md`）+ `200e707`→`dfd2056`（Q71：`notes/xmnpu-p2-gemm-route-a-flatten-batch-result-review.md`）+ `8e7fe2c`→`e1e702f`（Q72：`notes/xmnpu-p2-m8n-m1-review.md`）+ `d717da5`→`4079952`（Q73：`notes/xmnpu-v1-local-qa-versioning-proposal.md`）。
- **内容**：
  - **M1（1bef634/38cdf1e）**：仅 guard 文案/测试硬化与 QA 入册；不改合同名/SHA/waiver 结构/`--no-waiver` 行为/阈值/验收口径；p3[1] 精确 P3 等值校验已存在，本次仅补 M8N A/C p3[1] 负例；不解码 f00/f10；不宣称 M8N/W2/W3/W4a 生产化或新设备证据（设备结果引用既有 notes：M8N PASS 20261229_004200、W2 FAIL 20261229_011000、W3 PASS 20261229_020500、W4a PASS 20261229_031000、B8 PASS 20261228_225426）。
  - **ds flatten/batch 单窗结果（a74e462/6c5b403，20261229_063500 / 20261229_063600）**：两窗均 exit 0、`SINGLE-WINDOW DEV VERIFY: PASS`；runner `lock_acquired/sha_verified=true`（runner pin `6cccfb7a…` / 179896B），`boot_id 26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后一致，cleanup ok（远端目录已删、REMOTE_GONE），无 FROZEN/BLOCKED，无重试/无变体切换/无单窗双执行。batch：B=2,M=4,K=64,N=128，Path C max_abs `0.0013804435729980469` / limit `0.08001679420471192`，raw 4096B / payload 2048B，`y.bin` sha256 `bf2fe9682bcd18aeb56ac64e505a9a4b56e9e332e5dbcae80ef56895fa6aaa2c`，payload sha256 `2643998130dce401b24261ade18e29383b1b029bb7adc8ac7c23182a9a29803b`。flatten C32：C=32,H=4,W=4,K=512,N=128，Path C max_abs `0.000881195068359375` / limit `0.082644624710083`，raw 4096B / payload 256B，`y.bin` sha256 `fad93e8723aecfd28a3f1601779c1c10901d7e1dab0ef669a8ea88d0f32b1008`，payload sha256 `1a3ac572936d0ee75457a3c7adc3bf194873b43c430337d7df3e51bf00ec9171`。**C64 未执行**。
  - **Q71（200e707/dfd2056）**：独立复核 PASS（P2：attempts 字段缺失、REMOTE_GONE 为 cleanup 断言）；证据完整性/独立数值复算（两窗 max_abs/sha256/ULP 逐位一致）/可复现性/协议与安全边界通过。
  - **Q72（8e7fe2c/e1e702f）**：独立复核 M1 PASS；QA 30/30（37.2s）；P1 跟进（QA runner ignored 不可从 git 复现、AGENTS/docs 计数 26→30 未同步）留后续/R128 记录为待决。
  - **Q70（afa7914/7776172）**：仅决策备忘（不改代码/测试/验收/AGENTS/roadmap）；P1-1（auto/f32 需显式 `--precision f16`）/P1-2（AGENTS 旧 ULP 措辞与 roadmap §0 Path C 不一致）/P2-1（`lower_graph(precision=f32)` 非量化 MatMul 静默 f16，CLI 已 fail-closed）**仍待用户/lead 裁决**；本批不改 AGENTS/CLI 默认；P2-1 修复不在本批（另行）。
  - **Q73（d717da5/4079952）**：只出方案未实施；runner 仍 ignored、不提交 runner、不改 `.gitignore`；`tools/xmnpu_qa_repro.py` 26→30 同步与 runner 入库留 lead/用户决策（本批不改）。
- **边界（必须保持）**：本轮不并入 R129 P2-1 修复（`f37a0d0`）/Q74（`17cc6dd`）/beam 评审/Q75。不得夸大：单窗/非多窗统计/非性能 A/B/非生产化/未达 Gate M2/验收 3 仍 PARTIAL；P1-1/P1-2 未决；C64/K≥8177/M2 等限制保留；flatten/batch 证据仅限本轮两窗，不宣称生产化/M2/通用 GEMM。
- **测试（主机/离线，实跑；worktree 缺 gitignored 夹具时使用临时只读 symlink 指向 main，结束后清理，worktree 保持 clean）**：`tools/test_xmnpu_guard.py` 214/214 PASS（32.863s）；`tools/test_xmnpu_p2_tma_probe_m8n.py` 16/16 PASS；`tools/test_xmnpu_p2_tma_probe_w2.py` 18/18 PASS；`tools/test_xmnpu_p2_tma_probe_w3.py` 30/30 PASS；`tools/test_xmnpu_p2_tma_probe_w4a.py` 46/46 PASS；`tools/test_xmnpu_p2_gemm_ab2.py` 269/269 PASS；`artifacts/xmnpu/qa/run_local_tests.py` 30/30 PASS（38.5s，FAILS: []；首跑因 worktree 缺 `tools/npu/out` symlink 环境问题 29/30，补齐只读 symlink 后重跑全绿）。`git diff --check` 通过。
- **文档/SDK/计数（commit 前实测，`tools/xmnpu_doc_counts.py --json`）**：见 `notes/xmnpu-p3-sdk-sync-20261229-r128.md`（根+SDK 镜像）。同步根/SDK README、`sdk/xmnpu/CHANGELOG.md`、`docs/final-report.md`（+sdk）、`docs/xmnpu-v1.0-release-notes-draft.md`（+sdk）、`notes/xmnpu-toolchain-status.md`（+sdk，本 §182）、`notes/xmnpu-p3-sdk-sync-20261229-r128.md`（+sdk）；M1 note、ds result、Q70/Q71/Q72/Q73 六篇笔记 + `sdk/xmnpu/tools/{xmnpu_guard.py,test_xmnpu_p2_tma_probe_m8n.py}` 镜像同步。计数仅同步当前命令/当前状态（QA 26→30），历史记录保留原值。
- **待决（未改）**：`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md`（+SDK 镜像）、`.gitignore`、`tools/xmnpu_qa_repro.py`（+SDK 镜像）；Q70 P1-1/P1-2/P2-1；R129 `f37a0d0`/`17cc6dd`/beam 评审/Q75。
- **限制**：本轮仅主机/离线集成，不 push；未触设备/adb/su/NPU/重启；不改验收 PASS/PARTIAL 判定/门禁/阈值/waiver/ULP 口径（`AGENTS.md`、`notes/xmnpu-general-compiler-roadmap.md` 未改）；不改编译器行为/guard 逻辑/合同/waiver/阈值/验收判定；不得写 device proven（超出既有单窗证据）/M2 达成/生产化完成。


## §R136 Round 136（2026-12-29）：Q98/Q99 静态扫描零命中 + 台账/文档/SDK 同步（worktree 本地，host-only）

- **基线/分支**：main `d939d0d`（R135）；工作树 `.worktrees/beam_batch_r136` / 分支 `beam/batch-r136`。本批待 ff-only 入 main，R136 hash 待本批提交后确定。
- **cherry-pick（按序，无冲突）**：`fda382c`→（Q98 全仓/可读工作区盲区扫描，`notes/xmnpu-p2-tma-cbox-gt1-repo-scan.md` 60 行）+ `ab1f6e6`→（Q99 .bell/APK/截断 mida 主机只读静态扫描，`notes/xmnpu-p2-ab2b-bell-apk-npu-scan.md` 47 行）。
- **追加 cherry-pick（lead Q100 通知，R136 未 ff 前）**：`67f1a61`（Q100 有界独立复核，`notes/xmnpu-p2-ab2b-bell-apk-review.md` 40 行）：抽样 2 主 .bell + 2 APK + 8 截断 mida，8B LE 全 0，支持 Q99 零命中；offset 仅近似值差异（0x5c18/0x5da8 vs ~0x5c14；0xb0700 vs 0xb0800）；P0-B/P0-C 维持暂缓无反证。
- **更新**：`notes/xmnpu-ab2b-probe-ledger.md` §10（Q98/Q99 核对补记）；新增 `notes/xmnpu-p3-sdk-sync-20261229-r136.md`（根+SDK）。
- **主机静态扫描零命中**：Q98 扫描 262,477 文本文件（22,919 含 TMA 标记、5,549,696 node 行）+ 厂商库/ELF：3-desc C box>1 非探针 0 例（仅 P0-B 探针 2 例）；3-desc C_SETUP f10 bits3:1≠3 变体 0 例（厂商库 libxnnl f10 仅 `0x1006`×3/`0x100c`×67/`0x1a00e`×12）。Q99：18 .bell OMDL、2 APK、8 截断 mida、3 完整 mida、>20MB 代表样本有界扫描；精确描述符计数全 0，零命中。
- **不能据此称"不存在"**（设备端样本、部分大文件、缺失 `.tmp_device_queue/run/work/efficientnet_lite4/plan.xkg` 仍为盲区）；**主机静态侧已穷尽，无更多可挖**。
- **Q100 复核**：引脚 `67f1a61`，抽样 PASS，offset 近似值差异，支持 P0-B/C 暂缓；不夸大"绝对不存在"。
- **状态不变**：P0-B C box2 维持暂缓；P0-C 维持原状态；V3 暂不批准；V2 deferred/禁排窗；W4b-lite 不运行；P0-D-safe PASS 完成（ts `20261229_120000`）；P0-A V1 FAIL（fail-closed FROZEN，ts `20261229_120500`）；M2 未达成；验收 3/4 PARTIAL 不变；D1–D9 待决。若解阻 P0-B 需设备端探针/厂商 AINR 样本，须按 AGENTS §5 交 ds 子代理并经 lead/用户批准。**本注不改变任何验收 PASS/PARTIAL 判定/门禁/阈值/ULP 口径。**
- **验证（主机/离线）**：待跑 `run_local_tests.py` 30/30、`tools/xmnpu_guard.py` 214/214、`git diff --check`、`tools/xmnpu_doc_counts.py --json`；worktree 缺夹具时使用临时只读 symlink 指向 main，跑后清理，worktree 保持 clean。
- **文档/SDK**：镜像 Q98/Q99 两笔记 + §10 台账更新 + `xmnpu-p3-sdk-sync-20261229-r136.md` 到 `sdk/xmnpu/notes/`；根+SDK README/CHANGELOG/final-report/release-notes/acceptance/toolchain-status 同步 R136 事实。未改 AGENTS/roadmap/.gitignore/验收判定/阈值/默认行为；不触设备/不 push。

## §R147 Round 147（2026-12-29）：探针1 设备单窗 PASS + M8N 输入闭合集成（host-only 集成 + ds 设备单窗）

- **基线/分支**：main `ca87331`（R146）；worktree `.worktrees/ice_batch_r147` / `ice/batch-r147`。本批待 ff-only 入 main，hash 待提交后确定。
- **探针1 单窗设备结果（ds `5556838`）**：**PASS `dispatch_rows_ok`**（唯一 PASS）；rows0..3 = H1 外推逐字节（rows0..1 `a3521e7e…`，rows2..3 `4470f7ce…`），rows4..7 全 0x55；全缓冲 NaN/Inf=0；out 16384B sha `2dff356e…`，expected `7dc64e4a…`；RUNNER_RC=0、attempts=1、FROZEN=false、boot_id/root/runner SHA 正常、远端清理完成；证据 `artifacts/xmnpu/qa/ab2b_dispatch4_evidence_20261229_191956/`。限制：单窗/单形状/单 ELF n=1；C 声明窗超 0x1800 本窗未 fault 但不证 G2/上限；不证 C box2/f10/M8N 8 行/生产就绪；dispatch=8/多轮未做且禁止。
- **M8N 输入闭合（`a96daae` + Q132 `b4484c4`）**：真实 A/B 打包 32768B `ab`、`m8n_input` 元数据、真实 `run_reference`（`hex:` init）、无输入 fail-closed `E_M8N_INPUT_REQUIRED`、显式 `allow_synthetic`；冻结 plan `4293a675…`/ELF `fa430f55…`/expected `6a421aa8…`/input `b762a11c…` 不变；`test_xmnpu_m8n_production.py` 49/49、probe 16/16。缺口：CLI 无真实 A/B 参数（API-only）、不写 `input.bin`、`m8n_inputs`/`m8n_allow_synthetic` 覆盖不足、非有限值未检查、Q132 建议（`notes/xmnpu-p2-ab2b-m8n-input-review.md`）；不宣称设备生产闭环。
- **Q133（`cd96551`）复核**：M8N 8 行 bit-exact 路线已证；探针1 仅证 4 行/G3、非 8 行目标；探针2 前置不具备、暂缓不重试；探针3 价值低；下一步 M8N CLI/input.bin/非有限值/测试闭合。固定 M8N 核心+生产（8 行）达成，通用部署路径/异常诊断未闭环；v1.0 仍暂停。
- **测试（本批实跑）**：`test_xmnpu_m8n_production.py` 49/49；`test_xmnpu_p2_tma_probe_m8n.py` 16/16；`test_xmnpu_p2_tma_probe_dispatch4.py` 12/12；`test_xmnpu_p2_tma_probe_p0b2.py` 44/44；`run_local_tests.py` 30/30。未触设备（除 ds 既有单窗）/未 push；不改阈值/合同/验收判定；M2 未达、验收 3/4 PARTIAL 不变；v1.0 按 m04387 暂停。

## §R149 Round 149（2026-12-29）：M8N 生产闭环（CLI 真实 A/B + input.bin + 非有限值 + B 不一致；host-only）

- **基线/分支**：main `4d1ce87`（R148）；worktree `.worktrees/ice_batch_r149` / `ice/batch-r149`；集成 `fa5f081`（Q134 设计）、`c783456`（Q135 复核）、`375edfb`（等效 `9ef208a`，实现）。
- **实现**：CLI `--m8n-ab/--m8n-a/--m8n-b/--m8n-allow-synthetic`（`--out`）；真实非合成输入原子写 `out_dir/input.bin`（32768B，合成/无输入不写，可覆盖，report `artifacts.m8n_input`）；真实 A/B 下 `--reference` 真算；probe/compile 双层拒绝 NaN/Inf（`E_M8N_INPUT_NONFINITE`，allow_synthetic 仍拒）；`--m8n-b` 与 initializer B 不一致 `E_M8N_B_MISMATCH`；conv 守卫 `E_GEMM_M8N_BACKEND_REQUIRED`；CLI 互斥拒绝（API 层互斥未单列，按固定优先级 ab>inputs>a/b；低风险非阻断，Q136）；CLI 错误统一退 2（Q135 裁决；Q134 稿“退1”不采用）；冻结 plan `4293a675…`/ELF `fa430f55…`/expected `6a421aa8…` 不变。
- **测试（本批实跑）**：`test_xmnpu_m8n_production.py` 57/57；`test_xmnpu_p2_tma_probe_m8n.py` 16/16；`run_local_tests.py` 30/30。Q135 复核支持、无硬阻塞，4 项 must-fix 已由实现覆盖；未触设备、未 push、未合 main（本批待 ff）；仍不证 C box2/f10/窗口上限/通用 GEMM，设备 production runner 实跑未做；v1.0 仍暂停。
- **Q136 完成度审计（`0a902b2`，20 行）**：按 Q133 四维+固定 M8N 口径，①核心语义②固定 M8N 生产③通用部署（限 M8N）④异常诊断均达成，AB2b 可宣称“完成”，限制=仅固定几何 M=8/K=8/N=512 f32 非任意 GEMM；C box2/f10/窗口上限/通用 GEMM 未证且非固定 M8N 所需，保留未证非阻断；设备证据经 SHA 匹配迁移（CLI 产物与设备已验产物 SHA 全同，免新窗；生产 runner 经 CLI out_dir 未实跑，仅操作性文件名适配缺口）；API 层互斥未拒为低风险非阻断项。**v1.0 恢复（m04387）**：条件性恢复，需用户接受固定 M8N 口径并明确 C box2/通用 GEMM 延后非阻断；待办=Q101 文档审计、D1–D9 用户决策、v1-perf、发布收尾、M2 未达/验收 3/4 PARTIAL 口径。不触设备/不 push。

## §v1.x 更新计划（2026-12-29，用户 m06044）

- 用户 m06044 要求将广义 AB2 纳入后续 1.x 更新计划；已新增 `notes/xmnpu-v1x-ab2b-plan.md` 并在路线图追加“§5 v1.x 更新计划（后续，不阻断 v1.0）”。
- 范围：C box2/C box>1、f10/C_SETUP、窗口 word size/base/上限（G2）、dispatch×box 写行映射（G3）、V3/高风险变体，及解除固定 M=8/K=8/N=512/f32 的通用 GEMM/MatMul、通用 lowering/生产/性能/诊断；Path A 通用 f32 累加 conv 一并列为 v1.x backlog。
- 状态：**仅立项/未排期/未开始新探针/未排设备窗**；X0 需权威模板/oracle/新 ELF 设计，X1 合同/guard，X2 离线验证+单窗（仅批准后），X3 通用 lowering，X4 生产/性能/诊断。入口条件与安全红线见计划；不阻断 v1.0，不重走 C box2 盲探。

## §R152 文档批（2026-12-29，Q137 恢复就绪审计与 R137–R152 收口；docs/SDK-only）

- **Q137 `aeee739`（18 行）**：固定 M8N 口径与 C box2/通用 GEMM 延后已由用户 m06037 接受，v1.0 可恢复收尾；D1–D9 仍待用户（D3 v1-perf 设备窗、D7 归档、D8 更新、D9 Z 支持等）、push 需新授权；本轮已修 release-notes QA26→30、README 快速自检与 notes 计数 606/609、acceptance/README 头、final-report 历史标注/R137–R152 事实节、ledger 尾、SDK 同步。
- **验收口径不变**：1/2 PASS、3/4 PARTIAL、Gate M2 未达/M3/M4 部分；AB2b 未证项（C box2/f10/窗口上限/通用 GEMM）入 v1.x（R151，不阻断 v1.0）；探针1 只证 4 行/G3；不触设备/不 push。

## §R153 用户发布决策落地（m06165，2026-12-29）

- **用户裁定**：D1 浮点验收统一 Path C（严格 ≤2 ULP 仅诊断）；D2 QA 26→30（runner 保持 ignored+命令文档化）；D3 批准 v1-perf 同设备同精度单窗 A/B（Q139 runbook→ds；结果未出前不写 PASS）；D4 接受 v1.0 草案+明确限制（验收 3/4 PARTIAL、M2 未达、M3/M4 部分）；D5 M2 延后 v1.x；D6 R1c 保持 opt-in/默认 R2；D7 小体积报告 JSON 入 `models/reports/`；D8 固定 M8N 入 v1.0；D9 Z 支持=清晰诊断/错误处理，并入验收 4 不单列。
- **落地**：AGENTS.md:14/:78 统一 Path C，:47/:48/:114 与 roadmap:63 QA 30/30；新增 `notes/xmnpu-v1-decisions-20261229.md`；Q138 当前决策简报 `79bc11e` 入本批；release-notes 增用户决策节；SDK 同步。验收判定/阈值不变；发布仍为草案，最终发布/push 需另行授权。

## §R154 D7 归档/Q139 runbook/Q141 发布前复核（2026-12-29，host-only）

- **Q139 `375eaf7`（32 行）**：`notes/xmnpu-v1-perf-d3-window-runbook.md`；最小窗 googlenet f16 tileir off/on（2 warmup+3 timed 对=6 run、交替、ambient 记频点、显式 R1c runner e3fd69a2），验收3不能仅靠本窗改判 PASS；ds 正在按 runbook 执行单窗（D3 用户 m06165 已批准）。
- **Q140/D7 `d557d22`**：9 个 AB2b 小 `result.json`（67,860B）+ `manifest.json` + 笔记入 `models/reports/evidence_archive_20261229/`；SHA/bytes/cmp 三方一致；大二进制/非 JSON 保持 ignored；A/B 小结果待 ds 后补入 manifest。
- **Q141 `168a14b`（26 行）**：发布前复核通过：D7 9 JSON/manifest 无伪造 PASS/FAIL；R153 AGENTS/roadmap/决策记录与用户 m06165 一致、无过度宣称、SDK 同步；无 P0 硬阻塞；剩余=D3 A/B 结果+最终发布/push 授权；本批已修 release-notes:74 过时 ULP 注、acceptance 头、决策记录行号、README notes 计数（611/614）；Q139/Q140/Q141 笔记入 SDK。
- 不改变验收判定/阈值/AGENTS/角色；不触设备/不 push（ds 单窗另计）；最终发布仍为草案。

## §R155 D3 同精度设备 A/B 单窗结果与 D7 补档（2026-12-29，host+1 device window）

- **ds `9b67a7f`（29 行）**：googlenet f16 tileir off/on 单窗 PASS（2 warmup+6 timed=n=3/臂，交替、ambient 440MHz 不控频、R1c runner `e3fd69a2…`）；8 run 输出 sha 全 `0ee0d6f4…`、max_abs 4.986e-4/6ULP/fail0；median total 4592.996→4732.074 ms（+3.03%，pair 符号不一致/组内极差≥中位差→噪声级）；tileir 57 ops/fallback0（1.08% 节点）；健康/root/boot_id/清理全过；单窗 n=3/ambient 不控频/无手写/ORT GPU/xnnl 基线；**验收 3 仍 PARTIAL**（D3/D5）。
- **D7 补档**：`models/reports/evidence_archive_20261229/perf_ab_d3/` 5 JSON（133,015B）；manifest 14 项共 200,875B；大二进制/日志仍 ignored；无伪造 PASS/FAIL。
- **文档**：acceptance R155 注（不改 PARTIAL）、release-notes 验收3 行+D3 节、D7 笔记、Q139 runbook 执行状态、README notes 612/615、SDK 同步；Q139 runbook 入 main。
- 不改变验收判定/阈值/AGENTS；不触设备（除 ds 单窗）/不 push；最终发布仍需用户授权。

## §R156 最终发布审计（2026-12-29，host-only）

- **Q142 `9371d83`（20 行）**：最终只读审计全部 PASS，无文档需修、无 blocker；D3 笔记/归档 JSON 数字一致（8 run、+3.03% 噪声级、输出 sha `0ee0d6f4…`、max_abs 4.986e-4/6ULP、tileir 57 ops/1.08%、验收3 仍 PARTIAL）；D7 manifest 14 项/200,875B（AB2b 9=67,860 + A/B 5=133,015）SHA/bytes 全过、无伪造 PASS/FAIL；最终文档与用户 m06165 一致、无过度宣称；R1c opt-in/默认 R2 不变；README notes 613/616；QA 30/30。
- **剩余**：仅剩最终发布/push 的用户明确授权；发布仍为草案。不触设备/不 push/不改判定。

## §R157 最终发布（2026-12-29，用户 m06383 授权；host + push）

- 用户 m06383 批准 push 并完成发布；发布说明转最终发布口径（受限：验收 1/2 PASS、3/4 PARTIAL、M2 延后 v1.x，C box2/通用 GEMM 未证非阻断）；D3 单窗 n=3 噪声级、验收3 仍 PARTIAL；D7 14 JSON/200,875B；QA 30/30。
- 发布动作：推送 main 与 tag `xmnpu-v1.0`；测试/BOM/环境限制按原文保留；不改变验收判定/阈值/guard/默认行为。
