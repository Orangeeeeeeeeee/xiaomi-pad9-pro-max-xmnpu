# xmnpu 通用 f16 Conv/GEMM 辅助（kc-conv / task-40，P1）

日期：2026-12-21；范围：`tools/xmnpu_convgen.py`、`tools/test_xmnpu_convgen.py`、本 note。
**状态：本地 interpret 39/39 通过；未新增真机运行**（沿用既有已验证原语，扩展后的几何/group/dilation/7x7 形状仅本地验证；
真机最小探针清单见 §7）。

## 1. 产物与 API

`tools/xmnpu_convgen.py` 是 legacy `xmnpu_graph_compiler.compile_graph(ir)` 的**纯 IR 片段生成器**，
不需要改图编译器、不引入新 ELF、不依赖设备。它只发出三种既有内核/op：

| IR op | 内核 | 用途 |
|---|---|---|
| `conv` | `convSplitHW.elf`（stock f16） | 512-lane 全分辨率 stride-1 卷积（pad=0），行分块内每块 `p5+p6+p7<0x80000`（p7 见 2026-12-21 修正） |
| `copy2d` | `demo_add_f16_copy.elf`（自研 tile） | 通道 pad、空间 pad、halo 行切片、chunk 输出拼回、stride 降采样+输出 OC 切片 |
| `tile_add_f16` | `demo_add_f16_add.elf`（自研 tile） | bias Add（f16 加法，无零-stride TMA） |

公开入口：

```python
from xmnpu_convgen import (
    ConvGenError, align, align16, oc_pad, normalize_pads,
    estimate_conv_f16, conv_f16, estimate_gemm_f16, gemm_f16,
    gap_classifier_params, gap_classifier_weights, gap_classifier_f16,
    lower_conv, lower_gemm, lower_gap_classifier,
    MAX_WEIGHT_BYTES, MAX_EXEC_MACS, MAX_SCRATCH_BYTES, CONV_MEM_LIMIT,
)

frag = conv_f16(x, out, H, W, C, OC, weight, *, KH=None, KW=None, bias=None,
                stride=1, dilation=1, pads=0, group=1, dtype="f16",
                C_pad=None, OC_pad=None, weight_layout="oihw",
                emit_bias=True, allow_large=False,
                max_weight_bytes=256 MiB, max_exec_macs=100e9,
                max_scratch_bytes=512 MiB, max_plan_nodes=None) -> dict
```

返回片段（legacy xkg IR 可直接 `compile_graph`）：

```python
{"input": x_name, "output": out_name,
 "inputs": [{"name": ..., "bytes": ..., "init": "hex:..."} ...],  # 新建常量（权重/重复 bias）
 "nodes":  [{"op": "conv"/"copy2d"/"tile_add_f16", ...} ...],
 "outputs": [out_name],
 "stats": {...}}  # C_pad/OC_pad/out_phys_c/input_phys_c/padded_output/
                  # needs_channel_copy/K/OH/OW/weight_bytes/exec_macs/n_chunks/
                  # chunks/p5/p6/nodes_emitted/constants_emitted/...
```

`inputs` 只声明 helper 新建常量（权重 `out+"__w"`，bias `out+"__bias"`）；激活输入 `x` 由调用方提供。
**`out` 必须在图内唯一**（内部命名都由 out 派生）。

其它入口：

- `estimate_conv_f16(...)->dict`：几何/权重字节/实际 MAC/scratch/guard 估算（不生成 IR）。
- `gemm_f16(x, out, M, K, N, weight, ..., trans_b=False)` / `estimate_gemm_f16`：
  1x1 conv 等价 [M,K] x [K,N]；`K` 非 16 倍数内部 pad 通道；`N` 可为任意值（OC pad + copy2d 切片）。
- `gap_classifier_params(H,W,C,N)` / `gap_classifier_weights(w_cn,H,W)` / `gap_classifier_f16`：
  把 GAP(H,W,C) + 分类 MatMul [C,N] 折叠成**全窗 conv**：输入 `x` 是 GAP 之前的 NHWC 特征 `[H,W,C]`，
  权重为 `[N,C,H,W]` 且每个空间 tap 为 `w_cn[c,n]/(H*W)`，输出 `[1,1,N]`；bias 仍由 `tile_add_f16` 加。
  等价关系 `y[n] = (1/(H*W)) * sum_{h,w,c} x[h,w,c]*Wmat[c,n] + bias[n]`。
  注意全窗权重 = `Npad*Cpad*H*W*2` 字节：MobileNetV2 7x7 1280→1000 约 **126.4 MB（hex 252.9 MB）**；
  默认 `MAX_WEIGHT_BYTES=256 MiB` 不会拒绝 126 MB（只有显式传更小 `max_weight_bytes` 才抛），
  但 126 MB 权重/253 MB hex 不实用，7x7 头请走 kc-ir 的 GAP pool + 物化 1x1（~2.58 MB），`gap_classifier_f16` 适合小空间尺寸
  （pooled 1x1/2x2/4x4）或 TensorFlow 式 `[1,1,C]` 输入。
- `lower_conv` / `lower_gemm` / `lower_gap_classifier`：kc-ir Lowerer 适配（见 §2）。

### 1.1 canonical 流水线（conv_f16）

1. **通道 pad**：`C→C_pad=align16(C)` 零通道（`copy2d`；若调用方传 `C_pad`，认为 `x` 已是物理 NHWC
   `[H,W,C_pad]` 且零通道已就绪，跳过此步）。
2. **权重 densify**：`group/depthwise` 展开为零块对角 dense `[OC_pad, KH_eff, KW_eff, C_pad]`；
   dilation 零插值成 `[OC_pad, (KH-1)*dh+1, (KW-1)*dw+1, C_pad]`；非方核 pad 成方核 `K=max(KH_eff,KW_eff)`，
   权重左上对齐；`OC→oc_pad(OC)`（`{1,2,4,8}` 本身合法，否则 align16）。权重按 stock f16 物理布局
   `[C_pad/16][K][K][OC_pad][16]` 打包成 hex。
3. **空间 pad + 全分辨率 stride-1 conv**：`x` 补零到 `[H+pt+pb+(K-KH_eff), W+pl+pr+(K-KW_eff), C_pad]`，
   `pad=0` 调 stock conv 得 `[OH*sh, OW*sw, OC_pad]` 的全分辨率结果 `F`（行维度即 Hf）。
   行分块：每块 `oh` 行满足 `p5+p6+p7<0x80000`；块输入从 X_pad 用 copy2d 切 halo 行（`src_off/dst_off` 元素单位），
   块输出用 copy2d 拼回 F；最后一块必要时取 `<oh` 行。
4. **降采样 + OC 切片**：`copy2d` 按输出列/行从 F 采 `(sh,sw)` 网格到 `out`。
   - 默认 compact 输出：`out` 逻辑形状 NHWC `[OH,OW,OC]`；stride=1 且 OC_pad==OC 时通常合并为少量/0 个 copy2d。
   - **kc-ir 物理模式**（传 `OC_pad`）：`out` 物理形状 `[OH,OW,OC_pad]`，**不做 OC 切片**，只写满 padded 输出；
     `stats['padded_output']=True, out_phys_c=OC_pad`。
5. **bias**：`tile_add_f16`，bias 常数按 `OH*OW` 重复后相加（`emit_bias=False` 返回 `bias_buffer`，
   由 kc-ir 外部 `_bias_broadcast` 添加）。

### 1.2 物理模式（kc-ir Lowerer 接口）

Lowerer 传来的激活/输出是**物理 padded 布局**（NHWC 每像素 `C_pad=align16(逻辑C)` 个 f16 槽，padding 槽为 0）：

```
lower_conv(ctx, *, out, x, w_np, bias_f16, H, W, C, OC, KH, KW,
           strides=(1,1), dilations=(1,1), pads=(0,0,0,0), group=1,
           dtype="f16", C_pad=None, OC_pad=None, emit_bias=False, **kw) -> dict
```

- `C_pad`（必为 16 倍数且 ≥C）：`x` 已是 `[H,W,C_pad]`，跳过通道 copy；`stats['needs_channel_copy']=False`。
- `OC_pad`：输出写 `[OH,OW,OC_pad]`，不切片；bias 向量长度 `out_phys_c=OC_pad`；`out` 之后由 kc-ir 继续用。
- **默认 `emit_bias=False`**：不生成 tile_add；若 `bias_f16 is not None` 返回 `bias_buffer`（广播到 `OH*OW*out_phys_c`
  的 descriptor），由 kc-ir `_bias_broadcast` 负责 Add（避免双加 bias）。
- `lower_gemm(ctx, *, out, x, w_np, bias_f16, M, K, N, dtype="f16", H=None, W=None,
  C_pad=None, emit_bias=None, **kw)`：
  - 无 `C_pad`：compact `gemm_f16`（x 连续 `[M,K]`），`emit_bias` 默认 True（有 bias 时）。
  - 有 `C_pad`：把 `x` 视为 `[1,H,W,C_pad]` flatten 视图，权重 `[K,N]`→`[N,K]`→`[N,H,W,C]` 的 full-window conv，
    输出物理 `[OH=1,OW=1,N_pad]`；`emit_bias` 默认 `bias_f16 is not None`。
    **必须同时给 `H,W`**（kc-ir 已在 `_lower_gemm` 传 `H=pH,W=pW,C_pad=pCp`）；且必须满足单输出行 `p5+p6+p7<0x80000`
    （目前无列分块/部分和累加；如 flatten K=128x128xC 会抛 `ConvGenError` / Lowerer 包成 `E_LOWERING`）。
- `ctx` 适配（按优先级）：`add_input(dict)`/`add_node(dict)`；kc-ir Lowerer 的
  `_add_input(name, bytes, init)` / `_emit(op, in_list, out, **kw)`；否则 `.inputs`（或 `.ir_inputs`）+ `.nodes` 追加。
- `bias_buffer` 返回：`{"name","bytes","rows","inner"}`（f16 广播完整 buffer，供外部 Add 用）。

### 1.3 API 给 kc-ir 的使用示例

```python
frag = cg.lower_conv(ctx, out=conv_out, x=xr["buf"], w_np=w, bias_f16=bp.astype(np.float16),
                     H=H, W=W, C=Cin, OC=OC, KH=KH, KW=KW,
                     strides=(SH,SW), dilations=(DH,DW), pads=(pt,pl,pb,pr), group=G,
                     dtype="f16", C_pad=Cp, OC_pad=OCp)
# frag["bias_buffer"] -> 交给 Lowerer._bias_broadcast 做 f16 Add
frag = cg.lower_gemm(ctx, out=out_buf, x=pr["buf"], w_np=W_mat.T, bias_f16=bp, M=M, K=K,
                     N=N, dtype="f16", H=pH, W=pW, C_pad=pCp, emit_bias=False)
```

## 2. Lowerer 集成验证（本地，ONNX→Lowerer→GC→interpret）

测试 `case_lowering_integration` 在运行期用 onnx helper 生成 3 个模型，走真实 `import_onnx`→`lower_graph`→
`compile_graph`→`interpret`，输出解包为 NCHW f16 与参考对比；参考按实现语义（conv f32 累加→cast f16→f16 bias
add→Relu）。结果**全部 0 ULP / maxabs=0**：

| 模型（随机权重 f16） | 特征 | IR 节点 | conv_convgen | 结果 |
|---|---|---|---|---|
| mnist_s2_5x5 | C=1→pad16，5x5，stride2，非对称 16x16→7x7，bias+Relu | 18 | 1 | maxabs=0 ulp=0 |
| asym_stride2 | C=3→pad16，OC=5→pad16+slice，17x19，pads(1,0,2,1)，s2 | 12 | 1 | maxabs=0 ulp=0 |
| depthwise_s2_c3 | C=3 g=3 st2，12x12→5x5 | 9 | 1 | maxabs=0 ulp=0 |

更早的合成 `eval_lower` 扫描（8 成功 / 1 预期限制）：
- convgen 路径：mnist_s2_5x5、dw_c3_g3_s2、dw_c8_g4_s2、relu_conv；
- stock 路径：mnist_conv、group_conv、depthwise3_c3、pdepthwise_c8；
- flatten_gemm_128（x [1,1,128,128]，K=16384）：`ConvGenError: conv row chunking cannot satisfy p5+p6<0x80000 ...;
  column chunking is not implemented in convgen v1`。**结论：小 flatten GEMM 走 stock，大 flatten 必须改 GAP pool→
  物化 rank2 1x1 或待列分块**。

Preflight（`tools/xmnpu_preflight.py --allow-waiver --elf-root <dir>`）：

- 直接 `conv_f16` stride2 asym+bias 片段：plan 5865 B / 13 nodes；PASS，`unwaived_errors=0`，waived=53
  （全是既有 ELF 的 baseline ISA findings；plan 0 errors）。
- Lowerer 生成的 stride_asym 模型 plan（12 nodes，5945 B，含 convSplitHW + demo_add_f16_copy + demo_add_f16_add）：
  PASS，`unwaived_errors=0`，waived=53。此前唯一的 `PLAN_TMA_ZERO_DIM x2`（kc-ir `_materialize_vec_rows` 的
  `copy2d src_row=0`）已由 kc-ir 修复后复验通过。

## 3. 形状/算子能力与限制

- **支持**：f16 计算；任意 `H,W,C,OC`（C>0, OC>0）；`KH,KW>=1` 含非方核；`stride>=1`（sh,sw 独立）；
  `dilation>=1`（dh,dw 独立）；非对称 `pads=(pt,pl,pb,pr)`；`group` 含 depthwise（g=C=OC 或 g 整除 C,OC）；
  bias；`weight_layout="oihw"`（ONNX [OC,IC/g,KH,KW]）或 `"ohwi"`。
- **不支持/需注意**：
  - 仅 f16（f32/i8 helper 不含；i8 走 stock conv SDP/现有 qconv 路径）。
  - 需 `C_pad`/`OC_pad` 几何有界：stock `convSplitHW` 要求 `C_pad%16==0`、`OC_pad∈{1,2,4,8} 或 %16==0`、方核 `K`。
  - **W/列分块未实现**：row chunk 与 16 对齐 OC 分块均不能降 W/width 相关显存；连单输出行 + 16 通道 OC 块都不满足
    `p5+p6+p7<0x80000` 时抛 `ConvGenError`（无部分和列分块）。
  - **性能代价**：stock conv stride-1 only → stride s 实际计算 `(sh*sw)` 倍 MAC；group/depthwise 展开成 dense 零权重
    → 权重/计算量放大（`stats['exec_macs']` 为真实执行量，另给 dense ratio）。bias 重复 buffer 大小 `OH*OW*out_phys_c*2`。
  - **精度语义**：bias 在卷积结果 cast f16 后用 f16 tile_add 加上（与 ONNX f32 融合参考可差 ~1 ULP；本地集成参考按
    该语义匹配为 0 ULP）。
  - **K>5（如 7x7）**、非方/dilation/group 的扩展几何在旧探针里没有真机记录，仅本地 interpret/预检验证；
    contract 上 stock kernel 按其 TMA 布局数学上可用，待 §7 最小真机确认。
  - 输出 layout 是通道最后（NHWC / 物理 padded NHWC）；NCHW 变换由 kc-ir 边界处理。

## 4. 显存/计算量守卫（默认）

`MAX_WEIGHT_BYTES=256 MiB`，`MAX_EXEC_MACS=100e9`，`MAX_SCRATCH_BYTES=512 MiB`；
`allow_large=True` 或显式传 `max_*` 可放宽/收紧（`estimate_conv_f16` 返回同样指标）。
`max_plan_nodes` 可选节点数守卫（默认 None；`estimate_conv_f16` 给出 `n_chunks`、`nodes_emitted` 估算）。

典型 MobileNetV2 估算（本地估算函数；用于规划，不是真机实测）：

| 项 | 值 |
|---|---|
| depthwise 3x3 C=32 s1（dense 展开后） | 权重 `Cpad*K*K*OCpad*2` 约 18 KB 级；实际 MAC 约 32x9=288/像素×dense 倍数；`estimate_conv_f16` 给出精确值 |
| 1x1 32→16 | Cpad=32,OCpad=16,K=1，权重 1024 B，执行 MAC = H*W*16*16（pad 到 16 后实际 32*16） |
| GAP 7x7 1280→1000 full-window | **126.4 MB** 权重，hex 252.9 MB（默认 256MiB guard 会放行；实际应避免，显式 1MiB guard 才拒绝） |
| GAP pool 后 1x1 1280→1000（推荐） | 权重 2,580,480 B（OCpad=1008, Cpad=1280） |
| `gap_classifier_f16` 小图 H=2,W=3,C=5,N=3 | 通过（0 ULP；weight_bytes=1152，Cpad=16，OCpad=4） |

测试里已验证 `gap_classifier_params(7,7,1280,1000)`：weight_bytes=126,443,520，hex=252,887,040，
OC_pad=1008，C_pad=1280，exec_macs=63,221,760；`gap_classifier_f16(... max_weight_bytes=1 MiB)` 抛
`ConvGenError`（消息含 `weight_bytes=126443520` 与 `max_weight_bytes=1048576`）。

## 5. 测试与复现

工具：`tools/test_xmnpu_convgen.py`（43 tests，纯本地；自动读取 repo 根下既有 `convSplitHW.elf`/tile ELF 做 preflight）。

```bash
tools/mlvenv/bin/python tools/test_xmnpu_convgen.py            # 43/43 PASS, ~0.8s（含 Lowerer 集成）
```

测试覆盖：`estimate_conv_f16` 几何/guard；conv_f16 输出对 numpy f16 参考（≤1 ULP，除近零外；bias 语义见 §3）；
stride 1/2、非对称 pad、dilation 2、非方 3x5、group=4/depthwise、OC 非 16 尾部+slice、7x7 K、C 非 16 通道 pad；
`gemm_f16` N 维尾部、`trans_b` 转置/非转置；物理模式 `C_pad/OC_pad`（包括 group 物理、pre-padded x）；
`lower_*` 在 mock ctx 与真实 Lowerer 上；`estimate_gemm` 小/大；GAP 头参数/权重/守卫/小 GAP；
MobileNetV2 形状估计（1x1 32→16、3x3 depthwise C=32 等）；preflight 直接片段 PASS。

本地验证的语义边界：
- `conv_f16` 直接比较参考使用 ONNX 语义（f32 累加+bias 再 cast f16），测试容差 maxabs ≤ 1e-2（bias 存在时）；
  无 bias 直接 conv 与参考多为 0 ULP，stride/dilation/group 均 ≤2 ULP。
- `case_lowering_integration` 的参考使用实现语义（f16 输出后再加 f16 bias），三项均 **0 ULP**。

## 6. 关键文件/落盘

- `tools/xmnpu_convgen.py`（~1150 行，含完整 docstring/API 约定）。
- `tools/test_xmnpu_convgen.py`（43 tests）。
- 本 note。无图编译器改动；无新 ELF；无真机运行。
- 关键内线：`xmnpu_graph_compiler.compile_graph` 接受 `{"inputs":[{"name","bytes","init"}],"nodes":[...],
  "outputs":[...]}`；`conv` node 字段：`in`(缺省 `[x,w]` 或 `w_hex`), `out`, `H,W,C,OC,KH,KW,pad=0,
  w_hex`（逻辑 `[OC,KH,KW,C]` f16 raw，GC 内部 `_conv_pack_weights` 打包），`padval`；GC 的 `_conv_shape_check`
  要求 f16 `C%16==0`、`OC∈{1,2,4,8}` 或 `%16==0`、方核、`stride=dilation=group=1`、对称 pad；`_conv_mem_check`
  拒绝 `p5+p6+p7>=0x80000`（f16；p7=OC*K'*2，2026-12-21 修正）；`copy2d` 字段：`in=[src], out, src_off/dst_off`（元素）、`rows, copy, src_row, dst_row`
  （行元素/步长），`copy>512` 自动分段；`tile_add_f16` 即 `demo_add_f16_add.elf`（`tile_add_f16` op）。
- kc-ir Lowerer 已按本模块 API 调用；重新验证的 Lowerer 测试命令：
  `tools/mlvenv/bin/python tools/test_xmnpu_convgen.py`（43/43 PASS）。

## 7. 真机未测 / 后续探针清单

本任务仅本地（按写范围与设备红线：新图先本地通过，真机另排期持锁）。
既有真机已覆盖的原语：stock f16 conv（对齐 dense 小图、convSplitHW 参数 ABI）、demo_add_f16_copy 2D strided、
demo_add_f16_add、copy2d/subbuf（FSR4 链）。**未在真机覆盖**的是本轮扩展几何：

1. **f16 conv C=1→pad16, 5x5, stride1（mnist_conv / mnist_s2_5x5 的 stride1 部分）+ bias tile_add**：
   最小 H=W=8，OC=8，检查 vs host 逐元素 0–1 ULP、超时 60s、持 `.devlock`。
2. **非对称 pad / stride2 降采样 copy2d 路径**：小图 17x19, C=16, OC=16, pads(1,0,2,1), s2（graph 节点 ~12）。
3. **depthwise group=4 / dense 零块对角**：C=OC=16, g=4, 3x3, 8x8；验证零权重不引入 NaN/越界。
4. **dilation=2**（K=3, d=2）与**非方 3x5→方核 5 左上加零**：仅在与前 3 项同批、逐项单独的本地已知小图。
5. **K=7（7x7）**若模型必须（当前 MobileNetV2 头建议不走全窗，跳过 7x7 大权重）。

真机执行约定：沿用 `tools/xmnpu_kgraph_run` + `artifacts/xmnpu/qa`/现有持锁脚本；推送到
`/data/local/tmp/fsr4_npu/...`，`su -c "{ flock -x 0; ... } 0< /data/local/tmp/fsr4_npu/.devlock"`，
`timeout 120`；首次先 1 个模型单次执行，结果写回 host 比对；不要并发占用 NPU。

## 8. 已知风险与未决

- **性能**：dense group/depthwise + full-res stride-1 只适合 P1 正确性优先；大模型（MobileNetV2 depthwise 大通道、
  large flatten）会有明显放大，后续 P2 生成式内核/自研通用 conv 再优化。
- **MobileNetV2 分类头**：`gap_classifier_params` 会给出 126.4MB 权重（默认 256MiB guard 不拒绝，需显式限制）；
  kc-ir 已走 GAP pool + 物化 1x1（权重 ~2.58MB），见 `notes/xmnpu-mbv2-head-prestudy.md`。
- **大幅 flatten GEMM**（如 128x128xC）：row chunking 不足，需列分块+部分和或改 pool→1x1/rank2 物化；
  当前 `E_LOWERING` 会清晰报错（符合“缺算子/形状时清晰诊断”）。
- **kc-model MobileNetV2 本地 2/1000 超容差**（max_abs 0.044）：与本 helper 精度语义（f16 bias 后加）及整网 f16
  累积/残差/GAP 归约顺序有关；已向 kc-model 提供排查建议（逐层对比、bias 加序、GAP mean、残差/逐点 f16 舍入），
  待其分层定位；不排除 ORT f32 golden 与 f16 实现间的正常累积差异。
- **设备未测新形状**（§7）：notes 与测试只用本地 interpret + 预检证据；契约上 stock conv 布局支持这些形状，
  但不能宣称真机通过。
- **Lowerer 物理 GEMM**：需 kc-ir 传 `H=pH,W=pW`（已传）；若将来只传 `C_pad` 而不给 H/W，`lower_gemm` 会抛清晰
  `ConvGenError`。

## 9. 2026-12-21 更新：通用 OC/权重分块（手机模型大权重）与 p7 约束

### 9.1 背景与 p7 修正

- super_resolution 14:37 真机失败（本地 interpret PASS）定位为 `convSplitHW` 实际 smem 约束是
  **`p5+p6+p7 < 0x80000`**（p7 = 打包 dense 权重 `OC_pad*K*K*C_pad*2`，对 f16）；最小真机探针
  H=13 OC=64 C16 K5 pad2 sum3=554,496>524,288 FAIL（输出前 4 行损坏），H=13 OC=32（sum3=342,528）与
  H=12 OC=64（sum3=518,144）PASS。详见 `notes/xmnpu-sr-fault-diag.md`。
- `tools/xmnpu_convgen.py` 的 `_conv_mem_ok` 早已按 `p5+p6+p7<0x80000`；本次将同一约束落入
  `tools/xmnpu_lowering.py::_stock_conv_fits` 与 `tools/xmnpu_graph_compiler.py::_conv_mem_check`。
- 约束使三类大权重层无法单 conv 下行分块（p7 本身超限）：MobileNetV2 depthwise C=OC=192
  （p7=663,552）、ResNet18 stage3 256×128 3x3（p7=589,824）、SqueezeNet conv25 1008×512 3x3
  （p7=1,032,192）、以及 GAP 后 1x1 1280→1000（p7=2,580,480）。

### 9.2 convgen 内置 OC/权重分块（API 不变）

`conv_f16` / `lower_conv` / `lower_gemm` 接收**完整逻辑 OC/N**，内部按如下策略透明分块：

1. 先尝试 full-OC 的行分块（`_plan_row_chunks(g, oc_pad)`）；若可行，保持原 v1 节点序列不变。
2. 否则若 `OC_pad%16==0`，`_plan_oc_chunks` 从 `OC_pad` 起按 16 递减搜索最大可行 OC 块宽 `ocw`
   （判定 `p5(1)+p6(ocw)+p7(ocw)<0x80000`，其中 `p6=align512(ocw*Wf*2)`、`p7=ocw*K*K*Cpad*2`），
   按 `[ocw, ..., 尾]` 切成 `oc_chunks`（每块 16 倍数；dense group 权重仅切输出通道，保持块对角）。
   每块再独立做行分块 `_plan_row_chunks(g, ocw)`；若 16 通道最小块单行也不可行则抛含
   `p5/p6/p7` 数值的 `ConvGenError`。
3. 发射：每个 OC 块独立打包权重 buffer（`out__w_c<c0>`，内部仍 `[oc_pad/16][K][K][Cpad][16]`），
   conv 输出唯一临时 buffer `out__oc<c0>_r<r0>_out`（`[oh,Wf,ocw]`）；输入 halo slice `cin_<r0>_<hin>`
   按 (r0,hin) 跨 OC 块共享；再逐像素用 `copy2d` 交织写回 `out__full[oh,Wf,OCpad]`
   （`src_off=p0*ocw, dst_off=(r0*Wf+p0)*OCpad+c0, rows=nr≤60000, copy=ocw, src_row=ocw, dst_row=OCpad`）。
4. 之后 stride/downsample、OC 切片（若 compact 模式）与 bias `tile_add_f16` 路径不变。
5. 返回 fragment：多 OC 时 `weight_hex=None`、`weight_buffer=None`，`weight_hexes`/`weight_buffers`
   每 OC 块一个；`stats` 增加 `n_oc_chunks`、`oc_chunks`（c0/oc_pad/n_row_chunks/weight_bytes）、
   `max_weight_chunk_bytes`、`n_chunks`（conv 节点总数）；`stats` 不塞入 hex 字符串。

`lower_gemm` 物理路径的 1x1 1280→1000 现在可行（之前被 16 对齐 N 块阻塞）：`estimate_conv_f16(1,1,1280,1000,1,1)`
给出 6 个 OC 块（176×5+128，sum=1008），单块 `max3=492,032<0x80000`，Gemm 通过同一 OC 分块与
copy2d 交织直接生成；不满足 W/列超限的几何仍清晰 `ConvGenError`（无部分和列分块）。

### 9.3 Lowerer/测试/本地 3 模型结果

- kc-ir lowering 已改为直接传完整 OC/N（不再在 lowering 内做 convgen 分块包装），GC 的
  `_conv_mem_check`/`_stock_conv_fits` 与 convgen 三处 `p5+p6+p7<0x80000` 一致。
- 测试：`tools/test_xmnpu_convgen.py` 更新/新增 OC 分块用例（3x3 C16→OC2048 bias、depthwise C=OC=192
  g=192 bias、物理 C_pad=16/OC_pad=2016 stride2 bias、GEMM 1x1280→1000 bias），**43/43 PASS**。
  kc-ir `tools/test_xmnpu_lowering.py` 47/47 PASS；QA `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS。
- 当前 lowering local-only（`tools/xmnpu_e2e_model.py --local-only --no-report`，16:19，`PYTHONHASHSEED` 未固定）：

| 模型 | local max_abs | guard | plan sha256 前缀 | plan bytes | plan nodes |
|---|---|---|---|---|---|
| mobilenetv2 | 0.044276 (tolerance 0.05/0.02) | pass, waived 608 | `7a20f06403062fae` | 4,280,740 | 7516 |
| squeezenet11 | 0.015243 (2e-2) | pass, waived 586 | `34fd892c1e922415` | 1,133,170 | 1813 |
| resnet18_v2 | 0.018734 (2e-2) | pass, waived 608 | `8919ccb5b8f65494` | 1,909,558 | 2806 |

  三者 local 均 PASS（accuracy 与 14:31 旧 lowering 相同）；尚未真机验证；plan 比旧方案大
  （如 squeezenet 1813 nodes vs 旧 291），后续可在不改变约束下优化 OC 块与行的组合（或恢复更小的
  stock 分块封装），当前正确性优先。
