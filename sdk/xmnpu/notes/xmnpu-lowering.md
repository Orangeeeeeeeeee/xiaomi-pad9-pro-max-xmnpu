# P1 通用 lowering 引擎（IR v2 → legacy xkg 图）

> 负责人：kc-ir（task-38 / P1-FRONTEND）。最后更新：2026-12-24 18:59（§19 逐点 Max/Min/Neg/Abs + rank-3 I/O；实现 kc-lower，复核 kc-guard3，lead 收尾）。
> 代码：`tools/xmnpu_lowering.py`（4,176 行）；测试：`tools/test_xmnpu_lowering.py`（135 项）；
> CLI/API 接入：`tools/xmnpu_compile.py`（`compile_model`，最小 hunk）；
> 依赖协作模块：`tools/xmnpu_convgen.py`（kc-conv task-40）、`tools/xmnpu_asm_pool.py`（kc-asm task-39）、
> `tools/xmnpu_layout_ops.py`（kc-elem task-41）、`tools/xmnpu_graph_compiler.py`（等价扩展 `expand_ir`/`interpret`）、
> `tools/xmnpu_kgraph_bundle.py`（kc-model task-42）。
> 设备安全：按 AGENTS.md §2；本文件所有本地结果均未触碰设备。

## 1. 当前状态（2026-12-21 16:26）

| 项 | 状态 |
|---|---|
| `test_xmnpu_lowering.py` | **55 passed, 0 failed**（含内省/probe/analyze_only/报告字段） |
| 回归 `test_xmnpu_compile.py` / `test_xmnpu_ir.py` | 17/17、29/29 PASS |
| 回归 `test_xmnpu_guard.py` / bundle / QA | guard ran=62 failures=0；bundle 53/53 PASS；QA **26/26 PASS**（35.3s） |
| 协作套件 convgen/pool/layout/tileir | 43/43（kc-conv 透明 OC 分块后）、13 local、30/30、offline |
| 5 个 M1 模型本地 `interpret`（f16，ORT CPU golden；单一路径 convgen） | mnist PASS .00583、super_resolution PASS .00194、squeezenet11 PASS .01524、resnet18_v2 PASS .01873、mobilenetv2 PASS .04428（lead 声明容差 atol=.05/rtol=.02） |
| 真机 | mnist **PASS**（max_abs .00583，guard ok）；super_resolution **PASS**（16:04 重测，max_abs .001935，PSNR 72.17 dB，instantiate 1117ms / launch 117ms）；squeezenet/resnet/mobile 待 lead 放行后真机 |
| guard preflight（5 plan，strict allow_waiver=True） | errors=0 warnings=0 missing=0（waived 586/608/608/432/410，全部 pinned 基线 ELF）；zero-stride copy2d 0，TMA zero-dim 0 |

复现：
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py        # SUMMARY 55 passed, 0 failed
tools/mlvenv/bin/python tools/test_xmnpu_compile.py         # SUMMARY 17 passed, 0 failed
tools/mlvenv/bin/python tools/test_xmnpu_ir.py              # 29/29 passed
tools/mlvenv/bin/python tools/test_xmnpu_guard.py           # GUARD TEST: ran=62 failures=0
tools/mlvenv/bin/python tools/test_xmnpu_kgraph_bundle.py   # 53/53 passed
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py # 26/26 PASS
tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models mnist super_resolution squeezenet11 resnet18_v2 mobilenetv2 --local-only --no-report
```

## 2. 公共 API 与函数签名

### 2.1 `tools/xmnpu_lowering.py`

```python
def lower_graph(graph: xmnpu_ir.Graph, *, precision: str = "f16", strict: bool = True) -> LoweringResult
def pack_input(io_entry: Dict[str, Any], arr: np.ndarray) -> np.ndarray      # -> uint8 [phys_shape] f16，零 pad
def unpack_output(io_entry: Dict[str, Any], raw: np.ndarray) -> np.ndarray   # uint8/[phys] -> f32 逻辑 [N,C,H,W]
def probe_lowering(graph: xmnpu_ir.Graph, *, precision: str = "f16") -> Dict[str, Any]  # 干跑可行性报告，不抛 lowering 错误
def lowering_ops() -> Dict[str, Dict[str, str]]      # op -> {"category","strategy"} 覆盖表（副本）
def lowering_supported_ops() -> List[str]            # 排序后的支持 op 列表
LOWERING_OPS: Dict[str, Dict[str, str]]              # 23 个 op（见 §4）
def main(argv: Optional[Sequence[str]] = None) -> int                         # python tools/xmnpu_lowering.py model.onnx ...
```

`LoweringResult` 字段：`legacy_ir`（dict：`inputs` 列表 `[{"name","shape","dtype","quant"}]`、`nodes`、`outputs`、`opset` 等，供 `xmnpu_graph_compiler.compile_graph`）、`io_layout`、`stats`、`notes`、`diagnostics`；`to_dict()` 返回 JSON 可序列化视图：`{io_layout, stats, notes, diagnostics, legacy_ir{inputs, outputs, node_count, op_counts}}`（`op_counts` 为 legacy node op 直方图，和 == `node_count`）。

`probe_lowering(graph)` 报告：`{engine:"p1", precision, supported: bool, ir_ops, ir_op_counts, supported_ops, ...}`；成功附 `legacy_ir{inputs,outputs,node_count,op_counts}`、`legacy_ir_node_count`、`legacy_op_counts`、`stats`、`notes`；失败（E_LOWERING）附扁平 `error{code,message,node,op,hint}`、`diagnostics`（list[dict]）、`unsupported_ops`、`unsupported_nodes`——供 CLI/报告/覆盖缺口审计直接消费，不编译 legacy 图、不触设备。
IR→legacy 的输出名：保持 IR Value 名（`lower_graph` 以 IR 节点拓扑序生成 legacy 名字；value 与 legacy node 名映射见 `_Val.name` / `_lowered_name`），IR 图输出由 legacy `outputs` 列表给出（mnist：`["v_Plus214_Output_0"]`）。

### 2.2 `io_layout` 元数据（与 `xmnpu_compile.CompileResult.report["io_layout"]` 同构）

```json
{
  "precision": "f16",
  "internal_layout": "NHWC",
  "internal_dtype": "f16",
  "channel_align": 16,
  "inputs": {
    "<onnx_input_name>": {
      "buffer": "in_<name>", "dtype": "f16",
      "logical_name": "<name>", "logical_shape": [N, C, H, W],
      "logical_layout": "NCHW", "physical_shape": [N, H, W, Cp],
      "physical_layout": "NHWC", "channel_pad": Cp,
      "channel_logical": C, "direction": "input"
    }
  },
  "outputs": {
    "<onnx_output_name>": {
      "buffer": "<out>", "dtype": "f16",
      "logical_name": "<name>", "logical_shape": [N, Cout, OH, OW],
      "logical_layout": "NCHW", "physical_shape": [N, OH, OW, Cp_out],
      "physical_layout": "NHWC", "channel_pad": Cp_out,
      "channel_logical": Cout, "direction": "output"
    }
  },
  "order": {"inputs": [...], "outputs": [...]}
}
```

- **路径约定**：host/边界负责逻辑 NCHW f32 ↔ 物理 NHWC f16（`pack_input`/`unpack_output` 提供参考实现；`xmnpu_e2e_model.py` 按 `io_layout` 做 staging 边界转换）。图内统一 NHWC、通道 16 对齐（`PAD_ALIGN=16`），卷积/池化带 padding 物理 dims 为 `[N, H+2p, W+2p, Cp]`（常量 buffer 全长 hex）。
- **输入**：`physical_shape [N,H,W,Cp]` 的连续 f16 buffer；`pack_input` 把 NCHW f32 按 `C` 拷贝进 `Cp` 并零填充余通道。
- **输出**：最终图输出通道**不再补零**（`physical_shape [N,OH,OW,Cout]`，故 `channel_pad=Cout` 可 <16；例：`pixel_shuffle` super_resolution 输出 `channel_pad=1, physical_shape [1,6,10,1]`；分类头输出 `Cp` 为 align16(N) 或卷积写 OC 对齐）；`unpack_output` 按 `physical_shape`/`channel_logical` 解回 NCHW f32（N=1 时 rank2 头 `[1,C]` 特殊处理）。
- rank-2 IR 输入/输出（Gemm 分类头）物理形状按 `[N, align16(K或N)]` 处理；`io_layout` 中 `physical_shape`/`logical_shape` 按实际 rank 记录。

### 2.3 `tools/xmnpu_compile.py` 接入（最小 hunk）

- `CompileResult` 新增 `interpret_result: Optional[dict]`（`run_reference=True` 且 P1 成功时：`{"outputs": {name: 逻辑 f16 ndarray}, "outputs_fnv64": {name: fnv64hex}, "precision": "f16"}`）。
- `compile_model(model, *, precision="f16", lowering="auto", out_dir=None, run_reference=False, fold=True, ...)`：`use_p1 = (lowering == "p1") or (lowering == "auto" and precision == "f16")`。因此 `precision="auto"` 仍走 P0 兼容路径（保持既有 CLI 语义）；P1 成功时 `report["lowering"] = {"supported": True, "engine": "p1", "legacy_ops": [...], "plan_bytes": ..., "num_bufs": ..., "stats": ..., "notes": ...}` 并附 `report["io_layout"]`、`report["bundle"]`（若 `bundle_dir`）。
- P1 成功报告新增 `report["lowering"]["ir_ops"]`（IR v2 节点 op 集）。
- `analyze_only=True`：P1 路径不编译图/不生成 plan，附 `report["lowering"] = probe_lowering(graph)`（`supported`/`ir_op_counts`/`legacy_op_counts` 或失败诊断），可在不编译的情况下做可行性/覆盖判断。
- P1 lowering 失败（`XmnpuError`）：`report["lowering"] = {"supported": False, "engine": "p1", "error": <扁平 Diagnostic dict: code/message/op/node/hint>, "unsupported_ops": [...], "unsupported_nodes": [...]}`，`status="lowering_unsupported"`；P0 不支持时 `report["lowering"]` 也含 `"engine": "p0"`，`unsupported_ops/unsupported_nodes/hint`。
- `xmnpu_graph_compiler.compile_graph` 对形状/内存守卫仍保持 legacy `SystemExit` 契约；`compile_model`（P0/P1 共用）捕获 `SystemExit` 并转成结构化 `E_LOWERING`（`"graph compile guard: ..."`）。
- 确定性：`legacy_ir` 节点顺序/名字/常量池（按首次出现排序）与 `PYTHONHASHSEED` 无关；同一 ONNX 两次 `lower_graph` 的 JSON 等价（测试 `bundle_determinism` 覆盖）。
- Bundle：`bundle_dir` 经 `xmnpu_kgraph_bundle.write_bundle` 导出 `plan.xkg`、`consts/`、`manifest.json`；`report["bundle"]["summary"]` 记录 guard 计数/文件数。

CLI（`tools/xmnpu_compile.py`）：
```bash
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mnist.onnx \
  --out /tmp/p1_out --precision f16 --lowering p1 --run-reference
```
（`--precision f16` 默认 `--lowering auto` 即走 P1；`--lowering p0` 强制 P0。）

## 3. 设计

### 3.1 图 lowering 主流程（`lower_graph`）

1. `Graph.verify()`（SSA/常量形状/拓扑）→ 出错抛 `XmnpuError`。
2. 预扫 Map：结构算子链（Reshape/Flatten/Squeeze/Unsqueeze/Identity/Dropout/Constant/Shape → `STRUCTURAL`）、`BatchNormalization`（post-conv 折 scale/shift；pre-conv 折入权重与 bias；standalone 走 tile ops）、常量计算（输出只依赖常量的小算术由 `xmnpu_ir` 折叠后的 const、broadcast 形状展开）。
3. 逐 IR 节点按拓扑序 `_lower_X(idx, node)`；每个节点产出 legacy node 列表 + buffer + 名字表 `_Vals`（`{name: {name, shape, dtype, ...}}`）。
4. 生成 `legacy_ir`（`inputs` 含所有 hex 常量 buffer 及图输入）并 `io_layout`、`stats`、`notes`。每类算子计数（`conv_stock`/`conv_row_split`/`conv_convgen`/`gemm_fused_conv`/`pool_node`/`pool_fallback`/`layout_ops`/`tile_ops`/`copy2d_nodes`/`gather_nodes`/`const_buffers`/`hex_bytes`/`folded_bn`/`emitted_nodes`/`legacy_nodes`/`legacy_inputs`）写入 `stats`；`to_dict()` 另出 `legacy_ir.op_counts`。

### 3.2 常量/广播/元数据

- 常量（权重、bias、索引、零填充）写入 legacy IR `inputs`（`name`/`shape`/`dtype`/`quant`/`hex`），由 `compile_graph` 生成 `buf`/`in` 行。小常量广播（如逐元素 bias/shift）用最小 hex + `copy2d` 行重复；大广播（pool 的 zero pad、全窗卷积偏置）完整零/重复 buffer 物化。**禁止 zero-stride copy2d（`src_row=0`）**：广播 1→N 统一走完整 buffer 或 `src_row=copy`（guard 已强制）。
- 所有 `copy2d`/`gather`/`tile_*` 节点参数与 `xmnpu_graph_compiler.validate_node` 约定一致；gather 索引 buffer 为 `uint32` dtype（`dtype: "i32"`/`quant` 见实现），按 4*K 字节对齐。
- `Memory`：不新增图内权重常驻；只有 weights/索引/零 buffer 以 hex 输入。

### 3.3 Conv（`_lower_conv`，xmnpu_lowering.py:1374）

输入逻辑 `[N,C,H,W]`、权重 ONNX `[OC,C/g,KH,KW]`、bias `[OC]`、`pads=[pt,pl,pb,pr]`、`strides/dilations/group`。

1. **归一化**：group==1、stride==1、dilation==1、对称 pad、N==1 的 f16/f32 卷积（f32 IR 会在进入前 `Cast`/按 f16 执行，weights 转 f16）。通道补齐 `Cp=align16(C)`、`OCp=align16(OC)`；输入通道不足由 `pack_input` 或前驱保证 `[H,W,Cp]`（padding 区零）。输出物理通道 `OCp`（除非全图最终输出可 unpad，见 §3.2）。
2. **三类后端**（优先级从高到低；单一 convgen 路径，lowering 不再自己按 OC 分块）：
   - **stock conv**：`_emit_stock_conv` 直接发 `convSplitHW`（基线 `xmnpu_conv_split_hw` ELF），`_stock_conv_fits(B,W,Cp,OCp,KH,KW,pad)` 要求 `Cp%16==0`、`OCp%16==0`、`i32` 尺寸与 `p5+p6+p7 < 0x80000`（512 KiB 工作区，GC/convgen 同口径）。`conv_stock` 计数。
   - **stock row-split**：stock 整体放不下但按行带可放下时，`_row_split_conv` 对每个行带复制 halo 行到 `cband_%d`、发 `convSplitHW`、有效输出行 `copy2d` 回 out（`conv_row_split` 计数）。super_resolution 的 3× pixel-shuffle 修复后走此路径（110 行带；plan 3.24MB）。
   - **convgen**（`xmnpu_convgen.lower_conv`）：余下情况（`p5+p6+p7` 超限/任意 OC、stride/dilation/group、非对称 pad 等）把**完整 OC/N** 传给一次 `lower_conv` 调用，convgen 内部透明做 OC 16 对齐块、每块独立 packed weight、`copy2d` 拼回 full、超大行/像素分片（kc-conv task-40 16:12 起）；`conv_convgen` 计数；不满足则 `E_LOWERING`（`ConvGenError`/`_NeedConvGen` 传播为清晰诊断）。
   - **full-window conv（GAP 分类头）**：`GlobalAveragePool + Reshape + Gemm/MatMul`（或 GAP 后接 1x1 卷积）检测为 `gemm_fused_conv`：GAP 用 `xmnpu_asm_pool`（`pool_gap_f16`），随后全窗 1×1 卷积（`KH=H,KW=W`、`pads=0`、`H=W=1` 输出）优先 `lower_gemm`（`H=pH,W=pW,C_pad=pCp,trans_b=False`，完整 N，透明分块）；否则回退到 pool node + copy2d + tile 或普通 MatMul/GEMM 路径。
3. **bias**：stock conv 无内置 bias emit（`emit_bias=False`），由 `_bias_broadcast`（`tile_add_f16`）在 conv 后加；convgen 可 `emit_bias=True` 仅当无后续融合；避免重复 bias。
4. **显式 layout**：IR 保持 NCHW 逻辑但 lowering 全程操作 NHWC 物理 buffer；`Conv` 输出 buffer 形态 `[1,OH,OW,OCp]`，下一位 value 的 legacy 记录保存该物理形状（`_Vals` 记 `layout="NHWC"`, `Cpad`），后续节点（pool/relu/tile/copy/gemm 等）按 NHWC 读。
5. 输出写回：图输出若来自 conv，`OCp` 可按 `io_layout.channel_pad` 逻辑通道数记录，host unpack 处理；若后续还有 node 使用该值，则保留 `Cp`/`OCp` 物理长度。

### 3.4 逐点/激活/量化/广播（`_lower_elementwise` :813、`_lower_relu` :888、`_lower_clip` :920、`_lower_leakyrelu` :960）

- `Add`/`Sub`/`Mul`：按 legacy IR 的 canonical NHWC 物理形状广播；支持标量/向量（C 维或 H/W 维）广播，通过 `_emit_tile`（`demo_add_f16_add/sub/mul`、`tile_add`）或 `tile_bcast` 展开（依赖 kc-elem `xmnpu_bcast`/legacy tile ops）；两输入物理形状不一致时先做对齐检查/必要时 copy2d 广播，不可支持时清晰 `E_LOWERING`。
- `Relu`/`Clip`（min/max）/`LeakyRelu`：stock tile ops（`demo_add_f16_relu` / max/min / mul+max）；f16 buffer 直接逐元素。`Clip` 的 min/max 支持任一侧缺省（Relu 等价）；非 f16 先 cast。
- `BatchNormalization`：见 §3.5。
- `Constant`/structural：见 §3.6；`QuantizeLinear`/`DequantizeLinear` 在 IR 层保留、lowering 若遇到需 conv/quant kernel（当前 M1 五模型不含，直接 `E_LOWERING`）。

### 3.5 BatchNormalization 折叠（`_lower_standalone_bn` :985 / 预扫折叠）

- post-conv：`y = conv(x) ; BN(y)`（输入 scale/shift 依赖 conv 输出）→ 把 BN 的 scale/shift 作为 conv 后 `tile_mul + tile_add`（乘 gamma/sqrt(var+eps)、加 beta-mean*scale），f16 常量物化（完整 buffer 或小 hex+copy2d），`folded_bn` 计数。
- pre-conv：`BN(x)` 紧邻卷积前：scale 折入卷积权重（`W'[:,c,:,:] *= s[c]`），bias 折 `b' = b*s + shift`（带原 conv bias），省去独立 BN 节点；`folded_bn` 计数。
- standalone / 不可折：用 `tile_mul` + `tile_add`（scale/shift 广播，完整 buffer）；`stats.folded_bn` 反映折叠数；`resnet18_v2` 批量 BN 折叠后误差由 .135 降至 .0187（见 §6）。
- 权重变换仅在安全（f16 舍入可控、无中间读）时进行；若 BN 输出还被其他节点读取（fan-out > 1），不破坏原值：保留 BN 节点或复制输出（当前实现按 fan-out 检测，fan-out 分支回退 standalone）。

### 3.6 结构算子（:529 `_lower_reshape`、:637 `_lower_transpose` 等）

- `Reshape`/`Flatten`/`Squeeze`/`Unsqueeze`/`Identity`/`Dropout`：legacy 图无独立节点，仅更新 value 的物理形状/秩（`legacy_ir["inputs"]`/节点映射以物理 NHWC 形态记录）；当 reshape 跨通道边界打乱 NHWC 布局时，生成 `copy2d`/`gather` 重排（见 `_lower_reshape` 细节：线性元素顺序一致的 reshape 为纯元数据；否则按物理 NHWC 线性序重排，必要时经逻辑 NCHW 重解释）。
- `Transpose`：若检测为 pixel-shuffle 模式（`Reshape→Transpose→Reshape`，`r×r` upsample 通道→空间；例如 super_resolution 的 2x 或 3x）→ `xmnpu_layout_ops.pixel_shuffle_nhwc`（`K = r*r`；实现为 `gather` 相位搬运，`layout_ops` 计数；super_resolution `r=3` 生成 672 个 gather，本地 PASS）；通用 transpose 目前不在 M1 覆盖（`E_LOWERING` + 指示 kc-elem `layout_transpose`）。
- `Concat`（:1019）：channel 轴 concat 用 `xmnpu_layout_ops.channel_concat`（布局原语），H/W 轴 concat 走 copy2d 行/列拼接（若物理对齐允许）；其他轴 concat 清晰报错。
- `Shape`/`Constant`：常量折叠后常量/元数据。

### 3.7 池化与全局平均池化（:1148 `_lower_pool`、:1180 `_lower_gap`；依赖 `xmnpu_asm_pool.py`）

- `MaxPool`/`AveragePool`（ceil_mode=0、对称 pad、非方核；stride/dilation/group 支持到 kernel 能力）：通过 `POOL.pool_f16(kind="max"/"avg", ...)` 生成原生 `pool_max_f16`/`pool_avg_f16` 节点（`pool_node` 计数），要求通道 16 对齐（`Cp`），输出 NHWC 物理 `[N,OH,OW,Cp]`；不支持时回退 `pool_fallback`（`xmnpu_asm_pool` fallback gather+reduce，或清晰 `E_LOWERING`）。
- `AveragePool` 带 pad 时计数只除有效元素（kc-asm 实现），pool f16 与 ORT 一致（本地误差 0 ULP）。
- `GlobalAveragePool`：`POOL.pool_gap_f16` 或与分类头融合 `gemm_fused_conv`（全窗 conv）路径；同时支持 GAP + Flatten + Gemm/MatMul + (Add/bias)。
- 节点字段约定见 `notes/xmnpu-pooling.md`（kc-asm）。

### 3.8 MatMul / Gemm（:1551 `_lower_gemm`）

- 典型结构：`[flatten 后的 NHWC conv 输出] → MatMul/Gemm`（mnist、squeezenet、resnet、mobilenet 分类头）。
- 权重 `[K,N]`；`transB=True` 时转置为 `[N,K]` 存 f16；`transA` 不支持。N 维对齐 `Np=align16(N)`，K 维视 flatten 后的 `pH*pW*Cp`（conv 特征）确定：
  - 若生产者是 NHWC conv 且 N==1、K==pH*pW*Cp → 检测为“全窗 1×1 卷积”（`gemm_fused_conv`），调用 convgen `lower_gemm`（`H=pH,W=pW,C_pad=pCp,transB=False`），避免显式 im2col/flatten；输出物理 `[1,1,Np]`。
  - 否则：`copy2d`/gather 把 NHWC 重排为 `[1,K_pad]` 连续行（必要时 K 补零），然后 `xmnpu_convgen.gemm_f16`（f16 累加）或 legacy `dense` 节点；`gemm_f16` 要求 K 对齐/长度限制（见 kc-conv 笔记）。
- bias（Gemm 的 C 输入）由 `_bias_broadcast`（`tile_add_f16`）或传入 gemm emitter 处理，避免双重加。
- f16 累加 vs ORT f32 累加：误差在 f16 容差内（mnist .00485、squeezenet .01524、resnet .01873、mobilenet .04428）。

### 3.9 确定性/边界/诊断

- 拓扑序：`xmnpu_ir.Graph.topo_sort()` 确定性；常量池按首次引用顺序排序；所有 dict 迭代按插入顺序且名字确定 → 重复运行 `plan.xkg`/`legacy_ir` SHA 一致（与 `PYTHONHASHSEED` 无关，测试 `bundle_determinism`）。
- 诊断：lowering 内部 `_err(code, message, *, node=None, op=None, hint=None)` 抛 `xmnpu_ir.XmnpuError`（`E_LOWERING` 为主；诊断含 `node`（IR 值/节点名）与 `op`（IR 节点算符，如 `"Transpose"`，由 `_ensure_ready`/`_lower_transpose` 传递避免误归到新生成内部名字））；`compile_model` 捕获后写进 `report["lowering"]["error"]` 并置 `status="lowering_unsupported"`。
- 失败前不产生半成品 plan（写文件在成功后）；`strict=False` 目前仅预留（未改变错误行为）。

## 4. 算子覆盖表（P1 lowering）

| IR op | Lowering 策略 | 状态 |
|---|---|---|
| Conv | stock row-split / convgen / full-window conv | 支持（group=1 stride=1 dilation=1 对称 pad；其余经 convgen 支持范围；不支持则 E_LOWERING） |
| BatchNormalization | 权重折叠（pre-conv）/ post-conv tile mul+add / standalone tile ops | 支持 |
| Add / Sub / Mul | 常量化/广播 + tile_add_f16_* / copy2d | 支持（NHWC 物理广播；复杂广播经 kc-elem tile/gather） |
| Relu / Clip / LeakyRelu | tile_*_f16 | 支持 |
| MatMul / Gemm | flatten 融合 full-window conv / gemm_f16 / dense + bias | 支持（transB；不支持 transA、任意 rank>2 批矩阵） |
| MaxPool / AveragePool / GlobalAveragePool | `xmnpu_asm_pool` 原生 pool（pool_node）或 fallback | 支持（全局池化/常规对称 pad） |
| Reshape / Flatten / Squeeze / Unsqueeze / Identity / Dropout | 元数据重解释 / 必要时 copy2d/gather 重排 | 支持 |
| Transpose | pixel-shuffle 检测（Reshape+Transpose+Reshape）→ layout_ops.pixel_shuffle_nhwc；否则 E_LOWERING | super_resolution 覆盖；通用 transpose 待 kc-elem |
| Concat | channel 轴 layout_concat；H/W 轴 copy2d 拼接 | 支持（channel/H/W 轴） |
| Constant / Shape | 常量/元数据 | 支持 |
| QuantizeLinear / DequantizeLinear / QLinearConv / Gather / Slice / Pad / Split / Cast / Softmax / Reduce* / GlobalAvgPool(非分类) / Resize / InstanceNorm / Min/Max/Neg/Abs | 未在 P1 范围 | E_LOWERING（清晰报错，带 op/node；P2/P1 后续任务补） |

图输入/输出 dtype：f16 目标；f32 输入按 f16 计算（`io_layout` 标注 f16）；i8/u8/fp8 量化路径本 lowering 未接入。

## 5. 五模型本地 interpret 结果（f16，ORT CPU golden；convgen 单一路径）

`PYTHONHASHSEED=0 tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models mnist super_resolution squeezenet11 resnet18_v2 mobilenetv2 --local-only --no-report`（2026-12-21 16:16，47/47 lowering 测试通过后）：

| 模型 | 本地 max_abs | 容差 | 本地 | 真机 | plan sha256 / bytes / legacy nodes | 后端统计 |
|---|---|---|---|---|---|---|
| mnist | 0.005829（ULP 10） | atol=rtol=.02 | PASS | **PASS** max_abs .00583 | `e98a2f86…` / 24,400 B / 10 | conv_stock 3, gemm_fused_conv 1 |
| super_resolution | 0.001935（ULP(nz) 878） | .02/.02 | PASS | **PASS**（16:04 重测 .001935，PSNR 72.17dB） | `baa80427…` / 3,240,726 B / 392 | conv_stock 128, conv_row_split 4, copy2d 256 |
| squeezenet11 | 0.015243（ULP 328 / nz 58） | .02/.02 | PASS | 未上真机（待 lead 放行） | `34fd892c…` / 1,133,170 B / 349 | conv_stock 28, conv_row_split 4, conv_convgen 2, copy2d 32 |
| resnet18_v2 | 0.018734（ULP 12482 / nz 444） | .02/.02 | PASS | 未上真机（待 lead 放行） | `8919ccb5…` / 1,909,558 B / 886 | conv_stock 21, conv_row_split 7, conv_convgen 13, gemm_fused_conv 1, copy2d 42 |
| mobilenetv2 | 0.044276（ULP 15191） | **.05/.02（lead 声明）** | PASS | 未上真机（待 lead 放行） | `7a20f064…` / 4,280,740 B / 2214 | conv_stock 108, conv_row_split 10, conv_convgen 18, gemm_fused_conv 1, copy2d 168 |

guard：5 个 plan strict+allow_waiver=True 全部 `ok=True errors=0 warnings=0 missing=0`（waived 仅 pinned 基线 ELF；zero-stride copy2d 0、TMA zero-dim 0）。mobilenetv2 的 .0443 在 lead 12:41 裁定的声明容差 atol=0.05/rtol=0.02 内（默认 .02 口径会 FAIL 2/1000，属 f16 舍入噪声底，非 lowering bug）。

报告：`models/reports/m1_{mnist,super_resolution,squeezenet11,resnet18_v2,mobilenetv2}.json`（kc-model 的 `xmnpu_e2e_model.py`/`xmnpu_m1_report.py` 生成）。

### 5.1 super_resolution 真机问题（已解决，历史）

- 15:1x 首测真机输出呈每 9 行周期误差（`hh%9==5` 及尾部 212..223 干净），本地 interpret max_abs 0.00194 正常；定位为 `convSplitHW` 在 `p7 = OCp*KH*KW*Cp*2` 使总工作区 `p5+p6+p7` 超 512KiB（旧 guard 只查 p5+p6）——`Conv_0`（C16→OC64 5×5 pad2，p7=51200）在首个 H=13 平铺形状上踩到限制。lead 15:45 裁决保留 GC/convgen 的 p7 守卫、lowering 保留 `_stock_conv_fits` p7；16:04 复测（修复后的 plan 同一 sha `baa80427…`）真机 **PASS**（max_abs .001935，0 fails，无故障），设备侧不再复测该模型。

## 6. 测试覆盖（`tools/test_xmnpu_lowering.py`，55 项）

- IR→legacy lowering 单元：结构算子/reshape/flatten、逐元素/广播、Relu/Clip/LeakyRelu、BN pre/post/standalone 折叠、MaxPool/AvgPool/GAP、pixel-shuffle 2x/3x 与 io_layout（`pixel_shuffle_io` 断言输出 `physical_shape [1,6,10,1]`、`channel_pad=1`）、Concat、Gemm/MatMul、错误诊断（不支持 op / 动态 shape / 诊断 op 归属 Transpose / 嵌套错误扁平化）、result API（legacy_ir/stats/to_dict/legacy_inputs）、`compile_model` 引擎选择（`auto`→P0、`f16`/`lowering=p1`→P1）、bundle 确定性与 guard。
- convgen 透明 OC 分块路径：`stock_p7_limit`（p7 满算/超限判定）、`conv_oc_chunk_*`（3×3 128→256，p7 超限→单次 lower_conv，`conv_convgen==1`、`conv_stock==0`）、`convgen_oc_chunk_*`（stride2 depthwise C=192，`conv_convgen==1`）、`gemm_oc_chunk_*`（GAP 1280→1000 全窗 GEMM 回退 `lower_gemm`，`gemm_fused_conv>=1`、`conv_stock==0`）、`compile_systemexit_wrapped`（GC SystemExit → E_LOWERING）。
- 内省/诊断（16:21 新增 8 项）：`lowering_ops_table`（23 op 表）、`probe_lowering_unsupported`（Softmax → E_LOWERING + 诊断 + op/node）、`probe_lowering_supported`（mnist IR → legacy op_counts 和==node_count）、`result_to_dict_diag_opcounts`、`analyze_only_probe_supported/unsupported`、`lowering_unsupported_report_nodes`、`lowering_supported_report_ops`。
- 端到端（本地 interpret）：mnist 5x5（`mnist_stats`）、pixel-shuffle、池化等小型合成 ONNX；五模型由 `xmnpu_e2e_model.py`/`xmnpu_m1_report.py` 独立跑（不在本文件 55 项内，避免重复耗时）。
- 测试用 `tools/mlvenv/bin/python` 运行；不依赖设备。

## 7. 限制、覆盖缺口与待办（P1 后续）

1. **设备**：mnist、super_resolution 真机已 PASS（读回/结果见 kc-model 报告）；squeezenet11 / resnet18_v2 / mobilenetv2 待 lead 放行后真机；真机前先 strict+allow_waiver guard 与 `.devlock`+timeout。
2. **P1 lowering 覆盖缺口**（importer 已能导入 71 ops，lowering 当前 23 ops；其余导入后在 lowering 报 `E_LOWERING`）：
   - 逐点/激活：`Abs/Ceil/Floor/Round/Sign/Neg/Max/Min/Div/Pow/Exp/Log/Cos/Sin/Reciprocal/Sqrt/Tanh/Sigmoid/HardSigmoid/HardSwish/Elu/Selu/Softplus/Softmax/Gelu(导入无)`；
   - 结构/张量：`Pad`（含常量/反射/边缘模式）、`Slice`、`Split`、`Gather`（含 K>64）、`Expand`、`Tile`、`Where`、`Resize`/`Upsample`、`DepthToSpace`/`SpaceToDepth`、`ConstantOfShape`、通用 `Transpose`（非 pixel-shuffle；依赖 kc-elem layout_transpose）；
   - 归约/归一化：`ReduceSum/ReduceMean/ReduceMax/ReduceMin/ReduceProd`、`GlobalMaxPool`、`LRN`、`InstanceNormalization`（`Candy` 等风格迁移模型需要；`BatchNormalization` 已支持折叠）、`LayerNorm`（IR 如需新增）；
   - 量化/类型：`QuantizeLinear`/`DequantizeLinear`/`QLinearConv`/`Cast`（f16/f32/i8/u8/fp8；当前仅 f16 计算，P0 兼容路径另有 legacy 量化支持）。
3. **通用 Transpose / Resize / 量化**：布局原语与后端配合（kc-elem task-41 的 layout_pad/slice/concat/split/transpose 节点已存在；lowering 尚未接入全部）。
4. **f32 路径**：当前 lowering 以 f16 计算（`io_layout.dtype="f16"`）；纯 f32 精度（CSRNet 等）需 P1.5 双精度/逐层回退，未实现。
5. **性能/内存**：`strict=False`、arena/liveness、共享 buffer 优化未做；大模型（resnet 886 / mobile 2214 legacy nodes）plan 节点数与 copy2d/gather 展开较多，属 P3 优化；squeezenet/mobile/resnet 的 convgen 透明 OC 分块使 plan 比 lowering 内分块增大（squeezenet 1.13MB vs 0.96MB），若 lead 要更小可再议优化。
6. **Bias/语义细节**：AveragePool 带 pad 时 count_include_pad=0（与 ORT 一致）；f16 累加误差底见 §5。

## 8. 示例

```python
import sys; sys.path.insert(0, "tools")
import xmnpu_onnx_importer as OI, xmnpu_lowering as L, xmnpu_compile as XC
from xmnpu_ir import Graph

graph, meta = OI.import_onnx("models/prepared/mnist.onnx", fold_constants=True)
res = L.lower_graph(graph, precision="f16")
print(res.stats["legacy_nodes"], res.io_layout["outputs"])
doc = res.to_dict()                   # 含 diagnostics / legacy_ir.op_counts
probe = L.probe_lowering(graph)       # {"supported": True, "legacy_op_counts": ..., "stats": ...}
print(L.lowering_supported_ops())     # P1 lowering 支持的 23 个 op

# 或经 CLI API：
r = XC.compile_model("models/prepared/mnist.onnx", precision="f16", lowering="p1",
                     out_dir="/tmp/p1_out", run_reference=True, run_plan=False)
assert r.status == "ok"
assert r.report["lowering"]["engine"] == "p1"
assert r.report["lowering"]["ir_ops"] and r.report["lowering"]["legacy_ops"]
# r.interpret_result["outputs"] 为 f16 逻辑输出（f16 gold 参考）

# 不编译/不触设备的可行性分析：
an = XC.compile_model("models/prepared/mnist.onnx", precision="f16", analyze_only=True)
assert an.report["lowering"]["supported"] is True
```

（测试/调试脚本中 `compile_model` 的 P1 输出：`r.plan_path`、`r.legacy_ir`、`r.compiled`（`xmnpu_graph_compiler.compile_graph` 结果：`bufs/nodes/edges/plan`）、`r.io_layout`；`GC.interpret(r.legacy_ir, r.compiled)` 可再跑参考。）

## 9. 2026-12-21 21:30 B0/B1 更新（kc-ir）

- `lowering_supported_ops()` 现为 29 个 op：在原先 23 个基础上新增 `Softmax`、`Exp`、`ReduceMean`、`Split`、`Slice`、`Concat`。
- 新接口/行为：
  - `Softmax`：rank-2 `[N,C]` / rank-3 `[N,L,C]`，仅最后一轴（axis=-1 或等价）；调用 `xops.softmax_f16`（f32 max/exp/sum，f16 输出），rows>60000 报 `E_LOWERING`。
  - `Exp`：rank-2/3/4 全元素，`xops.tile_exp_f16`，按 `Cp` 对齐 copy2d 写回（padded 通道保持 0）。
  - `ReduceMean`：rank-4 输入，axes 仅 `[2,3]`（空间维），keepdims 0/1；`xops.reduce(..., "mean")`（f32 累加）。
  - `Split`：rank-4 axis=1 / rank-3 axis=2 / rank-2 axis=1；opset-13 `split` 输入若为常量会被 importer 折叠成 `attrs["split"]`；copy2d 按通道输出；每输出 `Cp_o=align(part)`。
  - `Slice`：单轴、step=1；rank-2/3/4，支持 axis 0/1/2/3（batch/H/W/channel），负 start/end 归一；多轴或 step≠1 报 `E_LOWERING`。
  - `Concat`：rank-4 axis=1、rank-3 axis=1/2、rank-2 axis=1；输出零初始化，copy2d 写入每个输入通道块。
  - NHWC 输入：图输入 rank-4 若被 `Transpose perm=[0,3,1,2]` 消费，或首 Conv 权重 `shape[1]==输入 D3 且 D3!=D1`，则逻辑布局为 NHWC；`io_layout["inputs"][name]` 的 `logical_layout="NHWC"`、`physical_shape=[N,H,W,Cp]`；`pack_input/unpack_output` 识别 NHWC 直接按 NHWC 打包/解包。
  - channel shuffle：`Reshape` 产生 `[N,g,m,H,W]` 视图后 `Transpose perm=[0,2,1,3,4]`，lowering 无需搬整块即可按输出通道 copy2d（rows=N*H*W, copy=1, src_row=dst_row=Cp, src_off=(co%g)*m+co//g, dst_off=co）；随后 `Reshape` 回 `[N,C,H,W]` 归并为 rank-4。其他 5-D transpose 报 `E_LOWERING`。
  - `_finish` 对每个输出，找到最后写该 buffer 的 copy2d，将 `out_bytes` 提升到完整物理尺寸，修复 rank-3/rank-4 输出短 buffer。
- 本地结果：`shufflenetv2` local PASS（`max_abs=0.035399`，fail_count 0，plan_sha `a70bb25c2d6bf4b7`）；`test_xmnpu_lowering.py` 73/73 PASS、`test_xmnpu_compile.py` 17/17、`test_xmnpu_ir.py` 29/29。
- 限制未变：Pad(reflect)/Resize/InstanceNorm/LRN/非对称 pad AvgPool 仍缺（见 `notes/xmnpu-op-gap-audit.md` §7.3）；5-D 非 shuffle transpose、rank-5/6 通用布局未实现；f16 only。

## 10. 2026-12-21 22:50 Pad/Resize 落地、K=1 width_pad 等价核对（kc-ir，离线）

### 10.1 Pad / Resize handler（`tools/xmnpu_lowering.py`）

- `_lower_pad(idx, node)`：仅 rank-4 NCHW 逻辑输入（`in_shape=(N,C,H,W)`，输入状态不得为 NHWC；physical C=Cp=align(C)）；`pads` 接受 4 值 `[pt,pl,pb,pr]` 或 8 值（8 值时 batch/channel 项必须为 0，否则 `E_LOWERING`）；负 pad 报 `E_LOWERING`；输出 shape 不符/ N,C 改变报 `E_SHAPE_INFER`。
  - `mode=constant`：仅 `constant_value==0`（非零 `E_LOWERING`）；输出 buffer 由 GC zero 初始化，按 batch 逐 N 用 `_copy2d(rows=H, copy=W*Cp, src_row=W*Cp, dst_row=OW*Cp, src_off=n*H*W*Cp, dst_off=((n*OH+pt)*OW+pl)*Cp)` 写入。
  - `mode=reflect`：要求 `xmnpu_ops.pad_reflect(self, in, out, N, H, W, Cp, pt=..., pl=..., pb=..., pr=..., dtype="f16")`（无该函数报 `E_LOWERING`；`SystemExit` 转 `E_LOWERING`）。`edge` 报 `E_LOWERING`（提示 edge pad 无内核）。
  - stats `pad_ops`；notes 记录 `mode/pads/NHWC phys Cp`。
- `_lower_resize(idx, node)`：仅 rank-4 NCHW；要求 `mode=nearest`、`coordinate_transformation_mode=asymmetric`、`nearest_mode∈{floor,nearest}`，否则 `E_LOWERING`（half_pixel/linear/cubic 需专用内核）；`scales` 4 值取 `[2],[3]`，否则 `OH/H, OW/W`；N/C 改变报 `E_SHAPE_INFER`；调用 `xmnpu_ops.resize_nearest(self, in, out, N, H, W, Cp, OH, OW, scale_h=sh, scale_w=sw, dtype="f16")`；stats `resize_ops`。
- `LOWERING_OPS` 上限 31 个（在 §9 的 29 个上加 `Pad`、`Resize`）；`lowering_ops()` 对应返回。单测 `tools/test_xmnpu_lowering.py` → **82 passed, 0 failed**；`tools/test_xmnpu_convgen.py` → **43/43**。
- `Pad` reflect 依赖 `xmnpu_ops.pad_reflect`、`Resize` 依赖 `xmnpu_ops.resize_nearest`、Softmax/ReduceMean/Exp 依赖 `xmnpu_ops.{softmax_f16,reduce,tile_exp_f16}`；缺函数时 lowering 报 `E_LOWERING` 而非静默降级。

### 10.2 K=1 width_pad 与 resnet18_v2 等价核对

- 背景：K=1 的 stock `convSplitHW` 在 `OW>16 & OW%16!=0` 同样损坏（resnet18_v2 `stage2_conv2` K1 s2 C64→OC128 输入 56×56；`stage3_conv2` K1 s2 C128→OC256 输入 28×28）。现 lowering 对所有 square conv（`K>=1`）在 `OW>16 & OW%16!=0` 时右零 pad 到 `align16(OW)` 后 slice（`_conv_width_pad_delta(OW, KH, KW)`）；stride=1 走 stock 节点，stride≠1 或超 smem 走 `convgen.conv_f16`（其 `_plan_conv_geometry` 已去掉 `K>1` 门控）。
- 本地重编 resnet18_v2（`tools/xmnpu_e2e_model.py --models resnet18_v2 --local-only`）：plan sha `11c443dc4faa4e7e68112c2337de96161c19a647b16bb7f03b423046fcd298cf`；stage2_conv2 buffers `__xpad=458752`（56×64×64）、`__cin_0_20/20_20/40_16`、`__c0_out=331776`、`__full=917504`（56×64×128）；**local PASS max_abs=0.0148277, fail_count=0**。
- 等价核对（`/tmp/kc_ir_work/kc_ir_k1_check.py`、`kc_ir_k1_wp_check.py`、`kc_ir_k1_int_equal.py`）：
  - 新旧 convgen 路径（旧=仅 K>1 pad）：整数 f16 输入（±2，和≤128 可精确表示）下两形状 **bitwise 相等（maxdiff=0.0）**；随机输入 old-vs-new max 6.1e-5（stage2）/2.44e-4（stage3），逐列 0..1 ULP，因 `GC._conv_ref` float32 matmul 的 BLAS 累加顺序随矩阵形状变化，非数学错误/非列移位。下采样 copy2d 仅取 full 的偶数行(0,2..54)×偶数列(0,2..54)，pad 列从不采样。
  - 合成 ONNX e2e：K1 s2 56→28 C64 OC128 `max_abs=0.00046`；K1 s2 28→14 C128 OC256 `0.00058`；K1 s1 13 C256 OC48 `0.00075`；K1 s2 10→5 C32 OC24 `0.00023`。
- **Conv+BN 融合**：lowering 把 conv 后接的 BN 融进 conv 输出（bias add 后），因此 `v_stage2_conv0_fwd` 应与 ORT BN1(conv0) 对齐（max 0.00246），`v_stage2_conv3_fwd` 与 BN3(conv3) 对齐（max 0.00357）；与 ORT 原始 conv 输出比差 1.4–1.8 属正常，不是错误。
- **K1 非对齐层扫描**（`models/prepared/*.onnx`，Wf=W_in+pl+pr>16 且 Wf%16!=0 的 K=1 Conv）：10 模型 100 层；resnet18_v2 2 层 s2（convgen），其余 98 层全 s1（stock width_pad）：densenet121 20、efficientnet_lite4 16、googlenet 9、inceptionv1 9、mobilenetv2 10、shufflenetv2 10、squeezenet11 8、tinyyolov3 1、ultraface_rfb320 15；tinyyolov2 0。旧 plan（若在 K1 修复前生成）需重编/重验。
- **注意**：`tools/xmnpu_conv_geometry.py:211` 的 `KH==1 → safe` 规则已过时（kc-guard 负责更新；不在本文件写范围）。lowering 自身不再产生 K1 非对齐 stock 节点。

## 11. 2026-12-22 01:00 AveragePool 非零 pad + count_include_pad=0（inceptionv1，kc-ir）

- 背景：prepared `inceptionv1` ops 覆盖完整（唯一缺口 `AveragePool_138`：`pads=[0,0,1,1]`、`count_include_pad=0`、kernel 7×7、输入 `[1,1024,6,6]` → 输出 `[1,1024,1,1]`；有效窗 6×6=36 vs 49），`xmnpu_kernels_pool.parse_pool` 的 avg 仅接受 pads=0 满窗，原 fallback 直接 `E_LOWERING`。
- 实现（`tools/xmnpu_lowering.py`，2026-12-22 00:58:50；size 177,272，sha256 `62c3409b18981bf399b60ce8078f7259bbc3a6be3daefe133a436e7586d02931`）：
  - `_lower_pool` avg 分支：当 `pads` 非零且 `count_include_pad=0` 时，用 `rows/cols` 计算每输出位置 `(oh,ow)` 的有效核元素数 `valid[oh,ow] ∈ [1, KH*KW]`；若存在 `valid==0` 窗口报 `E_LOWERING`（ONNX count_include_pad=0 语义下该窗口无有效输入）；若所有窗口满窗则沿用标量 `1/(KH*KW)`；否则把 `1/valid` 以 f16 传入 fallback（按 `p0..p0+kb`、通道 `Cp`、batch `N` 重排为 scale buffer）。
  - `_pool_fallback(..., avg_scale_pos: Optional[np.ndarray] = None)`：avg 除数由标量改为 `_pool_avg_scale_buf(...)`：`None` → `_materialize_scalar(1/(KH*KW), n_el)`；否则 `np.repeat(sp16, Cp)`、`np.tile(row, N)` 生成 `[N, kb, Cp]` 的 f16 常数（`("pool_avg_mask", hex)` 缓存）。padded 区域仍为 0（gather+add 的 padbuf 由 GC 零初始化），`count_include_pad=1` 路径保持 dense divisor `1/(KH*KW)`（把 pad 视作 0 参与平均）不变。
  - 该改动不涉及 IR importer/新增算子（`AveragePool` 已在 `LOWERING_OPS`）；`xmnpu_kernels_pool` 未改。
- 离线冒烟（/tmp 合成 ONNX→lowering→GC.interpret，已通过）：inception-like `7×7 pads[0,0,1,1] cip=0`：`max_abs=3.21e-4`；非对称 pad + stride2 `3×3 pads[1,1,1,1] s2`：`6.67e-4`；纯窗补零 `cip=1` 参考需用 1/(KH*KW) divisor。
- **后续（2026-12-22 01:35 已补做）**：`tools/test_xmnpu_lowering.py` 新增 `avgpool_pad_cip0_accuracy` / `avgpool_pad_cip1_accuracy`（6×6、7×7、pads=[0,0,1,1] → 1×1；cip=0 除 36，cip=1 除 49）；本地 e2e `inceptionv1` **PASS**（`--local-only`，plan sha256 `04536e38079d0158`，max_abs `0.00021956861`，max_ulp 5，fail_count 0，guard ok/0 err/0 warn/720 waived，local_interpret_ms 1275.657；报告副本 `/tmp/kc_ir_reports/m1_inceptionv1.json`；主报告由 kc-model 协调刷新）。

## 12. 2026-12-22 01:25 `_POOL_GATHER_K_MAX` 112→64（tinyyolov2 StreamSync=10 根因，kc-ir）

- **现象**：tinyyolov2 prepared 模型 plan `25dc00342b1e…`（9916 nodes / 6782 bufs / split 3000 → 4 段）在真机第一段（nodes 0..2999）`LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 (3807.640ms)`、stderr `graph run failed rc=8`；设备健康无重启、无输出。首段 26 convSplitHW（`n3_s_cchunk_0..n78_s_cchunk_400`）+ 835 `gatherHalfTmaSt`（全部 `block=32,112,1`、args `outer=1, inner=16, K=112, D=173056`）+ 625 `tile_max_f16` 等。
- **根因**：tinyyolov2 的 416×416 首层后 MaxPool（OH=OW=208）`OW>64` 被 `xmnpu_kernels_pool` 的 `MAX_GATHER_K=64` 拒绝，走 `_pool_fallback`；fallback 的分带常量 `_POOL_GATHER_K_MAX=112` 是按 guard ABI 配额（`sreg*warps=32*K≤4096`、`vreg*warps=9*K≤1024` → K≤113）推的，**忽略了 stock `gatherHalfTmaSt` 的功能硬上限 K≤64**（`block={32,K,1}`；notes/xmnpu-fsr402-port.md:23 “gather K 硬上限 64（K=65 FAIL）”、notes/xmnpu-fsr402-ct2d-e2e.md、notes/xmnpu-fsr402-full-chain.md、notes/xmnpu-stride2-ct2d-design.md:169：K=16/32/64 PASS、K=128 rc=8 ~2000ms 超时；`notes/xmnpu-gather-raw.md` 的 `thdblkDim={32,K,1}`）。全图 1984 个 `gatherHalfTmaSt` 中 1928 个 K=112（1544×inner16 + 384×inner32，block=32,112,1 = 3584 线程），K>64 为 tinyyolov2 独有（已 PASS 的 resnet/densenet/squeeze/googlenet/mobile 最大 K=56，block=32,56,1）。
- **修复（2026-12-22 01:25:17，`tools/xmnpu_lowering.py`；size 177,569；sha256 `fd8b183209e885730ea086a113f4dfdb2fe56f4dd23e95adc4e8f876887b39c3`）**：`_POOL_GATHER_K_MAX = 64`（与 `xmnpu_kernels_pool.MAX_GATHER_K=64` 对齐），注释写明 ABI 配额只是必要非充分、功能硬上限 K≤64 及 tinyyolov2 教训。`_pool_fallback` 所有 gather 由该常量按 ≤64 输出位置分带；`_try_emit_pool_node` 原本已用 `MAX_GATHER_K=64` 校验。其它 gather 路径审计：lowering 另两处 `_emit("gather")` 为 pixel_shuffle fallback（K=N*Hr*Wr*c_out，理论可 >64，但当前模型走 `xmnpu_layout_ops.pixel_shuffle_nhwc`；后续若走 fallback 需同样分带/限制）和 GAP fallback（K=1）；`xmnpu_ops` 内 gather 为独立 MAX_K=32 内核路径，不受影响。
- **本地验证**：
  - `tools/test_xmnpu_lowering.py` 新增 `pool_gather_k_const`（`L._POOL_GATHER_K_MAX == PL.MAX_GATHER_K == 64`）、合成 MaxPool 2×2 s2 `[1,16,6,130]→[1,16,3,65]`（OW=65 触发 fallback）的 `pool_fallback_k64_{accuracy,gathers,plan}`：16 gathers、K∈{64,3}、plan 中无 `block=32,112,1` 且有 `block=32,64,1`，输出与 numpy max 参考一致；`avgpool_pad_cip0/cip1` 两项；总计 **97 passed, 0 failed**。
  - tinyyolov2 `--local-only` 重编（workdir `/tmp/kc_ir_tiny_fix`，未写共享报告）：**PASS**，新 plan sha256 `ba3db60e8170eb07`，max_abs `0.01669025421142578`，max_ulp 12256，fail_count 0，local_interpret_ms 3580.3，guard ok/0 errors/0 warnings/476 waived；plan **12,250 nodes / 16,714 edges / 10,753 bufs / 8,373 subbufs / 7,086,632 B**；kernels：DemoAddKernel 7762 + convSplitHW 1060 + gatherHalfTmaSt 3428；gather K 直方图：K=64×3380（block=32,64,1：2704 inner=16 + 676 inner=32）+ 其余 ≤52（4×4,8×4,9×4,13×12,16×4,18×12,26×4,52×4），**K>64 为 0**；split=3000 → 5 段；staging inlist 3,573 行/213,415 B（`--in-list`）。
  - 新旧 plan 对照：第一段（nodes 0..2999）conv 节点不变（仍是 26 个 layer1 行带：H=18, W=416, C=16, OC=16, K=3, pad=1, Hp=20, Wp=418, p5=276480+p6=239616+p7=4608=520704<524288 margin 3584），首段 gather 由 835 变 1020（全 K=64）+ DemoAdd 1954。
- **残余风险**：26 个 convSplitHW `W=416 / Wp=418 / smem=520,704` 仍超出已 PASS 模型验证包络（历史 PASS conv Wp≤230、W 最大约 224；FSR4 探针曾覆盖 320？W≥？未覆盖 416 行带）；若新 plan 真机 segment0 仍 `StreamSync=10`，下步为单节点 conv W=416 probe（不整图重试；先单节点最小规模、经 lead 批准）。设备侧由 kc-model 队列验证新 plan sha `ba3db60e8170eb07`。

## 13. 2026-12-22 02:30 LRN/Softmax 大张量标量 fma → 向量 elem_affine_f32（task-73，kc-ir）

### 13.1 根因（googlenet 首段 StreamSync=10 @3806ms）

- 旧 plan `efade60954c94e47…` 中有 312 个 `asm_param.elf` `fma_f32` 节点（LRN 288 + Softmax 24）+ 1 个 `scale_f32`(len=1024)。LRN 的 `_expand_lrn` 用 fmaF32Kernel 做逐元素 affine，单次 element 循环 ≈218 ns，LRN 共 57.8M 元素（band L=262080×2 + 77952）→ 串行 >3.8s，触发 `LaunchGraphAsync=0 StreamSync=10 DeviceSync=10 (3806.405 ms)`、`graph run failed rc=8`（设备健康，非硬件死锁）。其余旧 fma 最大 len≤1000（Softmax）或 IN 128（candy/mosaic）。

### 13.2 实现（`tools/xmnpu_ops.py`；`_FMA32_PAR_MIN_LEN = 4096`）

- 新增 `_fma32_par(nodes, used, src, scale, bias, length, hint)`：`len <= 4096` 走原 `_fma32`（fma_f32 标量，逐位不变）；`len > 4096` 发 `elem_affine_f32`（`a=src, b=src, ka=f32(scale), kb=0, bias=f32(bias), lo=-inf, hi=inf, len`），即 `((a*ka)+(a*0))+bias`，对有限输入与 `(a*scale)+bias` 逐位相等（源码 `_fma32_par` 注释写明）。
- `_exp_poly_f32`、`_zero_vec_f32`、`_rsqrt_piecewise_f32` 加 `fma=` 参数；`_expand_tile_exp`、`_expand_softmax`、`_expand_instance_norm`、`_expand_lrn` 的所有 `_fma32`/helper 调用点切到 `_fma32_par`（`_fma32` 仅保留定义，无直接调用点）。
- 阈值 4096 选择理由：lead m07189 要求"凡 >4096 计划向量化"；同时使所有目前真机 PASS 模型的 plan sha **不变**（仅 LRN/大 Softmax/大 IN 切 elem；candy/mosaic IN 最大 len=128 保持 fma），降低冻结窗口回归面。代价：googlenet 的 Softmax（len≤1000）仍为 24 个 fma，仅 LRN 288 节点切 elem，plan sha 与 kc-conv2 的全量原型（`427db20d…`）不同，为 `0fd768a73ce0350d…`（见下）。若 lead 要求全长度（含小 len）统一 elem，把 `_FMA32_PAR_MIN_LEN` 设为 0 即可（增量修改，test_xmnpu_ops_kernels 同样需允许 `elem_*.elf`）。

### 13.3 本地验证（2026-12-22 02:26–02:31）

- `tools/test_xmnpu_lowering.py`：**99 passed, 0 failed**。
- 旧/新展开对拍（`/tmp/kc_ir_t73/oldnew.py`，monkeypatch `_FMA32_PAR_MIN_LEN=10**9` 强制旧 fma vs 新）：
  - 大 LRN N=1 C=16 H=32 W=32 Cp=16：old/new nodes 179/179，`elem_in_new=True`，**bitwise_equal=True**（32768 B）
  - 大 Softmax R=8 cols=8192 cp=8192：2096/2096，bitwise_equal=True（131072 B）
  - 大 Exp len=16384：25/25，bitwise_equal=True（32768 B）
  - 大 IN N=1 C=8 H=64 W=32 Cp=16：288/288，bitwise_equal=True（65536 B）
  - 结论：节点数/输出与旧 fma 逐位一致（有限输入；a=±Inf/NaN 时 `a*0` 差异不触发——LRN/IN 输入来自 f16 有限值，Softmax 先 clamp [-18,12]，Exp 同）。
- **googlenet local-only**：plan sha `0fd768a73ce0350d`，`[prob_1] pass=True max_abs=4.9862266e-4 max_ulp=6 fail_count=0 mismatch=0`（1000 有限），local_interpret_ms≈1545–1765；local 数值 PASS；当前 blocker 仅 guard preflight：`E_GUARD_PREFLIGHT errors=4: ISA_CTRL_UNVERIFIED x232, ISA_SYNC_UNVERIFIED x1044`（动态 `elem_*.elf`，预期由 kc-guard task-72 做 builder provenance/豁免，属 policy-only；waived=698）。
- **15 模型 local-only 回归**（`--models mnist super_resolution squeezenet11 resnet18_v2 mobilenetv2 densenet121 tinyyolov2 emotion_ferplus googlenet inceptionv1 candy mosaic shufflenetv2 ultraface_rfb320 efficientnet_lite4`，work 根 `/tmp/kc_ir_t73_all`）：
  - PASS（guard 也 ok）：mnist `5c650c47`、super_resolution `baa80427`、squeezenet11 `8629fa11`、resnet18_v2 `1c7db427`、mobilenetv2 `04a6102f`、densenet121 `1972129a`、tinyyolov2 `ba3db60e`、emotion_ferplus `feb34737`、candy `b17438ef`、mosaic `d47526af`、shufflenetv2 `dca6d03b`、efficientnet_lite4 `38d3cee1`（与改动前 sha **全部一致**；efficientnet local max_abs 3.59e-4/max_ulp22/fail0）。
  - local 数值 PASS、仅 guard 拦（elem ELF，task-72）：googlenet `0fd768a7`（max_abs 4.986e-4）、inceptionv1 `92381185`（max_abs 2.1957e-4/max_ulp5，LRN 切 elem）、ultraface_rfb320 `cfb7fb4f`（Softmax 8840/70720 变 elem，scores max_abs 7.82e-4、boxes 9.738e-4，fail0）。
- **QA 26/26 PASS**（`tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py`，02:30，total 37.7s，FAILS=[]）。

### 13.4 遗留与协调

- ~~`tools/test_xmnpu_ops_kernels.py` allowed 集合缺 `elem_*.elf`~~ **已解决**：kc-asm 于 02:37 将 `elem_*.elf` 加入白名单，kc-conv2 复跑 **8/8 PASS**；lead 已授权。
- **语义要点（kc-conv2 复核，2026-12-22 02:43）**：硬件 `fmaF32Kernel` 本体是 MUL→ADD 两次独立舍入（`_fma_ops` 78–82；interpret 也是 `(a*sc)+bi`），**非单次舍入 FMA**；所以 `elem_affine_f32` 对有限 `a` 逐位等价，仅 signed-zero 边界不同（`a=+0, scale<0, bias=-0` → 旧 `-0`、新 `+0`）；`a=±Inf/NaN` 会因 `a*0` 变 NaN。LRN/exp/softmax/IN 的中间值有界有限（Softmax clamp [-18,12]；LRN/IN 输入 finite f16），故在 op 合约内；docstring 已注明 finite-input 前提。尾块：elem 写满 `N=R*512`（尾 lane 读 0、输出=bias 有限），下游只读逻辑 `L`；已验证 L=262080(R512,tail64)、L=77952(R153,tail384) 输出 payload 与旧 fma 逐位一致，未使用尾 padding 差异不影响数值。`R=512` 仍**未真机直接测**（此前只 R≤8 单测与 i8 R=300），建议单节点 L=262080/77952 探针或由 googlenet 首段真机验证。
- **provenance（kc-conv2，已转 kc-guard）**：`elem_89eb343f.elf` 96,200 B，md5 `6e4c110d7464e9b654b98d40779eb2bd`，sha256 `cb6ca8d0…`，58 kernels/288 nodes；filename hash True；`KE.build_elf_bytes` 重建 byte-identical True（脚本 `/tmp/xmnpu_conv2_work/elem_elf_provenance.py`，map `/tmp/xmnpu_conv2_work/elem_89eb343f_map.json`；原型 c0d985b8 也验过）。
- **其余模型 serial 扫描（kc-conv2）**：googlenet 24 fma（总 9015 iters）+ scale 1024；inceptionv1 288 elem+24 fma；candy/mosaic 975 fma（len≤128，总 104k iters≈23 ms）；densenet 4 scale 总 176,640 iters（max 100352≈22 ms）；efficientnet 24 fma+scale 1280；其余 scale≤1280；均无 >4s 风险（densenet scale 留 task-74）。
- 真机未验证点：elem_affine_f32 R=512（LRN L=262080）、R=153+tail384（L=77952）；解冻后建议先单节点探针或由 kc-model 在 googlenet 首段真机验证（需 lead 排期）。
- densenet121 仍残留 `scale_f32` len=100352（scaleF32U64Kernel，per-channel scale）；不属 task-73（lead 说后续任务）。
- 当前 `tools/xmnpu_ops.py` 状态（2026-12-22 02:27:19）：size 59,591 B，sha256 `6d8de8c918e70bba781d9ee458d3b6a567bd1ee88aff34eb0b084b5571050046`；仅本 hunk 改动（`_FMA32_PAR_MIN_LEN=4096`、`_fma32_par`、`_exp_poly_f32`/`_zero_vec_f32`/`_rsqrt_piecewise_f32` 的 `fma=` 参数与各 expander 调用切换），其他共享文件未动。googlenet 新 plan（`0fd768a7…`）节点 5283 不变：288 个 `elem_89eb343f.elf`（LRN 大 band）+ 25 个 `asm_param.elf`（24 fma 小 Softmax + 1 scale）。
- 回归补充：`tools/test_xmnpu_compile.py` 17/17、`tools/test_xmnpu_ir.py` 29/29 均 PASS（02:32）。

## 14. 2026-12-22 01:32 efficientnet_lite4 depthwise 16ch fallback（kc-conv2 落盘，kc-ir 记录）

- **背景**：efficientnet_lite4 的 depthwise (`group=Cin`, `KH=KW∈{3,5}`, stride 1/2, `C=OC∈{32..1632}`) 层经 convgen 的整层 weight-pack 后 `p7 = OC*Kp*2` 过大（如 `blocks_15` C=672 K5 → `p7≈22.5 MB`，远超 `0x80000`），触发 `ConvGenError` → 此前 `E_LOWERING`（blocked）。
- **修复（`tools/xmnpu_lowering.py`，kc-conv2，mtime 01:32:54，size 181,427 B，sha256 `50796e92…`）**：`_lower_conv` 捕获 `ConvGenError`，仅当 `G==Cin==OC`、`Cin%16==0`、`KH==KW`、`Cp==Cin && OCp==OC` 时进入 `_depthwise_conv_fallback`：把 C 维按 16 通道分块（每块一次 `conv_f16` with 16ch 近似 diagonal dense weight + 逐像素 `copy2d` 拼接），每块经 `CG._ctx_emit` 发节点；不改 stock convgen/row-split 主路径。**触发条件**：仅在 `conv_f16` 抛 `ConvGenError` 时触发（C 较小、smem 装得下的 depthwise 仍走原 dense block-diagonal convgen 正常路径，数值等价但较慢）；非方核 `KH!=KW`、`G!=Cin`、`Cin%16!=0` 仍 `E_LOWERING`；fallback 内 `conv_f16` 再抛 `ConvGenError` 会直接冒泡（不被外层重捕）。**N 限制**：`_lower_conv` 入口先拒绝 `N!=1`（约 L2564），fallback 只可能在 N=1 被调用（非 fallback 显式检查）。
- **验证（kc-conv2，m06948/m07469 修订）**：efficientnet_lite4 `--local-only` PASS，**生产 plan** 30,676,268 B、sha256 `38d3cee17c5f8ba95eb675a513847599924f72d5cdf82571b526442d67559005`（`/tmp/kc_ir_t73_all/efficientnet_lite4/plan.xkg`；01:05 原型 `94781599…` 30,930,143 B 是旧值），`max_abs 3.5898e-4 / max_ulp 22 / fail_count 0`，guard 0 error / 698 waived（01:33 旧 guard 值，task-72 后可能变）；`test_xmnpu_lowering.py` 新增 2 项（`conv_dw_chunk_fallback` 等），合计 99/99 PASS；既有模型 dry-run sha 不变（tiny `ba3db60e`、mobile `04a6102f`、resnet `1c7db427`、squeeze `8629fa11`、densenet `1972129a`、emotion `feb34737`、googlenet `efade609`）。真机未测（待 lead 排期）。
- 注：`tools/xmnpu_e2e_model.py` 的 efficientnet_lite4 报告在冻结期仍为旧 blocked（17:25），解冻后由 kc-model 重跑更新。

## 15. 2026-12-22 03:36 P2 集成接口设计 → 04:15 已实现合入（kc-ir）

> 状态：**已实现并合入共享 tools（2026-12-22 04:15:34，lead 批准；接口名以 §15.5 实现记录为准**；
> 下方 15.1–15.4 保留为原始设计稿，其中 `lower_pointwise/lower_reduce` 等草案名未采用）。
> 默认 `--tile-backend off` 下 14 个模型 plan sha 与冻结基线逐字节一致；tileir 为 opt-in。
> 前置 kc-asm task-74 Phase1 已落盘；`tools/xmnpu_tilegen.py` 沙箱接口与验证见
> `notes/xmnpu-p2-tileir-interface.md` §8。

### 15.1 API / CLI 开关

- `Lowerer(graph, precision="f16", tile_backend=None)`；`tile_backend` ∈ `None`/`"off"`（默认，
  旧节点原样）、`"tileir"`（能由 TileIR 表达的逐点/激活/归约走 `TileProgram`），也接受
  `TileBackend` 实例或工厂 callable（便于 kc-elem 内核内循环后端替换）。
- `lower_graph(graph, *, precision="f16", strict=True, tile_backend=None)`；
  `probe_lowering(graph, *, precision="f16", tile_backend=None)` 在 report 里返回
  `tile_backend` 汇总（候选/命中/回退/生成节点数/ELF 名）。
- `LoweringResult` 增加 `stats["tileir_ops"]`、`stats["tileir_nodes"]`、
  `stats["tileir_fallback"]`；`to_dict()` 含 `tile_backend` 字典（不含大字节）。
- `xmnpu_compile.py`：`compile_model(..., tile_backend=None)`、CLI `--tile-backend tileir`
  （默认 `off`）；关闭时不改任何节点顺序、不写 tile ELF。`LoweringResult.legacy_ir` 节点里
  会包含 `tile_pointwise`/`tile_reduce` 节点（带 `expr`/`p6/p7`），由 GC 既有的
  `TO.node_nodes → plan` 路径与 `--emit-elf` 输出 `tile_<hash>.elf`；`interpret` 同样走
  `GC.interpret` 的 `TO.TILE_OPS` 分支（本地逐位对拍无需设备）。

### 15.2 backend 契约（`tools/xmnpu_tilegen.py` 内，Lowerer 只调稳定接口）

```python
class TileBackend:
    def lower_pointwise(self, op, x_buf, y_buf, n_el, *, out_shape=None,
                        extra=None, params=None):  # -> {"nodes": [...], "elf": ...} | None
    def lower_reduce(self, kind, x_buf, y_buf, n_el, *, rows, cols, cp, extra=None): ...
```

- 返回 `None` 或抛 `TileGenError` → Lowerer 回退到原旧节点路径并累加 `tileir_fallback`
  （绝不静默降级数值语义）；返回节点列表由 Lowerer 用 `_emit` 顺序追加、保持 SSA 生产者顺序。
- `op` 映射（首批，逐位对拍已验）：`Add/Sub/Mul` f16（`tile_add_f16/sub/mul`）→
  `tile_pointwise` dtype=f16 compute=f16，实测与旧 kernel 逐位相等；`Max/Min/Relu`
  （`tile_max_f16/min_f16`）→ f16 除 ±0 tie-break 外逐位相等（`-0.0→+0.0`，与
  `xmnpu-p2-tileir-interface.md` 的 relu 语义一致，需在报告里注明）；f32 的
  `Add/Sub/Mul/Max/Min` 实测逐位相等；`Exp` f16 用 `_expand_tile_exp` 的 14 节点 Horner
  链（寄存器/常量 p6/p7 或 const）与旧 25 节点逐位相等；`ReduceMean` 空间归约（f16）
  待与 `xops.reduce(..., "mean")` 的 dense+reduce 链逐位对拍后再接入（首期只接 f32
  `tile_reduce mean` 的纯 tile 节点路径，f16 mean 走 dense 前后处理仍回退旧路径）。
- 常量/广播：标量常量用 `params p6/p7`（如 affine/relu 0），全量常量缓冲走 TileIR 第二输入
  （b）；非标量广播仍用 Lowerer 现有物化逻辑（`_materialize_scalar/vector`），TileIR 只接收
  ready 的同形 buffer。Cp 填充通道语义沿用旧路径：Add/Sub/Mul/Max/Min 的 0 填充通道输出
  仍为 0；Exp 只把有效 C 列 copy2d 到输出（保持当前 `_lower_exp` 的 valid-only copy）；
  ReduceMean 按当前 `xops.reduce` 的 padded 语义（mean 常量 1/(H*W) 已含）。
- 张量形状：Lowerer 的物理布局是 NHWC/Cp（`_align`=16）的 flat buffer；TileIR pointwise
  `n=rows*width`（width=512 列切分由 TO.node_nodes 负责 subbuf 别名 + 列链），reduce 需
  `stride_a=stride_c=cp*2` 的 2D 布局（A/C 行），具体参数在接入时按 TO 节点格式填。

### 15.3 接入点（最小 hunk，保持旧路径函数不变）

1. `_lower_elementwise`（L1061）：当 `tile_backend` 开启且两个操作数 ready 同形（或常量已
   物化）→ `backend.lower_pointwise(ELEMENTWISE[node.op]…)`，成功则替换 `_emit` 并记 stats；
   否则原 `self._emit("tile_%s_f16"…)`。
2. `_lower_relu`（L1222）、`_lower_clip`（L1255，min/max 两节点可合并为 clamp 表达式）、
   `_lower_relu` 的 0 常量不再物化完整 hex 缓冲（TileIR 表达式中 const 0.0，省 const buf）。
3. `_lower_exp`（L1418）：`_expand_tile_exp` 在 `xmnpu_ops.expand_ir` 阶段展开；开启
   `tile_backend` 时改为 Lowerer 直接发 `TileProgram` 的 14 节点 + valid copy2d（不再生成
   25 节点旧链），ELF 走 `tile_<hash>.elf`。
4. `_lower_reduce_mean`（L1453）：f16 先比对，f32 走纯 `tile_reduce`；`_lower_standalone_bn`
   的标量 affine（仅当可表达为 p6/p7）首批不做（保留 dense f32 + 向量路径，避免 mixed
   dtype 语义风险）。
5. `_emit` 增加 `tileir` 标记/计数；同样节点仍走 `LoweringResult.legacy_ir` 与现有
   `xmnpu_e2e_model.py`/guard/wrapper；`--emit-elf` 由 GC 既有 `TO.write_tile_elf` 写 ELF。

### 15.4 验证与 Gate M2 基准计划

- 本地对拍（默认关闭）：旧/新各跑一次，逐输出 buffer 比较（f16 允许 ±0 语义差异仅在
  已声明的 Relu/Max/Min；其余要求字节相等）；覆盖 mnist 到 efficientnet_lite4 15 模型，
  记录 `plan nodes / segments / ELF 数 / plan sha / max_abs / max_ulp / fail_count`。
- 默认关闭回归：`test_xmnpu_lowering.py` 99/99、`test_xmnpu_compile.py` 17/17、IR 29/29、
  QA 26/26、现有 15 模型 plan sha 全部与 P1 收尾一致。
- Gate M2 基准（`models/reports/` 新增 `m2_bench_<model>.json`）：
  - 手写基线：现有 FSR4 4.0.2/fast/fp8 链与旧 `tile_*` 节点链的真实设备耗时（ms/次，
    §3 持锁+timeout，lead 排期）；旧 tile 链本地 interpret 计时。
  - 生成路径：`--tile-backend tileir` 同图设备耗时；比较（a）plan 节点数/launch 数/ELF 数，
    （b）点式/归约/激活/affine 分组耗时，目标 ≥70–80% 手写 FSR4 链性能；
    （c）本地 interpret 与 golden 误差（f16 ≤1–2 ULP 或既定容差）。
  - 报告字段：`model, backend, nodes, segments, elfs, kernel_launches, ms_device,
    ms_interpret, max_abs, max_ulp, fail_count, plan_sha256, tolerance`；由 kc-model 汇总。
- 风险：TileIR 宽行切 512 + subbuf 别名会增加 plan 节点数（`TO.node_nodes`），短向量
  （n<512）kernel 固定 512 lane 的开销；先以 node/ELFF 计数与 interpret 数据评估，再决定
  是否调宽或引入 kc-elem 的 `alu_kernel` 内核内循环（`loops_mode="expand"` 首期不减少节点）。

### 15.5 实现记录（2026-12-22 04:15 合入；kc-ir）

**改动文件（sha256 前 16 位）**：
- `tools/xmnpu_tilegen.py` d79ab174b629821d…（41,490B）：新增 `TileBackend`（`TILEIR_BACKEND_VERSION="p2-tileir-backend-0.1"`，方法 `lower_binary/lower_relu/lower_clip/lower_exp`）。
- `tools/xmnpu_lowering.py` 33ce4af8d2e879d7…（185,730B）：`LoweringResult.tile_backend`、`Lowerer(..., tile_backend=None)`、`_make_tile_backend/_tile_nodes/_emit_tile_nodes`；接入 `_lower_elementwise`（Add/Sub/Mul/Max/Min）、`_lower_relu`、`_lower_clip`、`_lower_exp`；`lower_graph/probe_lowering` 透传；stats 增 `tileir_ops/tileir_nodes/tileir_fallback`。
- `tools/xmnpu_compile.py` 86edbbd4b9c96b80…（28,039B）：`VALID_TILE_BACKENDS=("off","tileir")`、`compile_model(..., tile_backend="off")`（tileir 仅限 P1/f16，否则 E_LOWERING rc=2）、CLI `--tile-backend {off,tileir}`、report 顶层/`report["lowering"]` 写 `tile_backend`；未加 CompileResult 字段。
- `tools/test_xmnpu_tilegen.py` 66481d8182a51946…（36,360B）：`test_backend_hook`（60 checks）；总计 149 checks PASS。

**实际 backend 语义**：`lower_binary(op,a,b,out,n,dtype="f16",compute=None)`（add/sub/mul/max/min，f16/f32，n<1 返回 None）；`lower_relu(x,out,n,...)`；`lower_clip(x,out,n,lo,hi,...)`（先 max(lo) 后 min(hi)，两 bound 均为 None 时返回 None）；`lower_exp(x,out,n,dtype="f16")`（14 节点：xc=f16 clamp[-18,12]→f32、y32=z*(1/32)、p7=y32*C7+C6、Horner h5..h0=p*Ck (k=5..0) 逐次 add(mul(p,y),Ck)，4 次平方得 z^32，按 ceil(n/512) 行 512 宽展开）。中间缓冲名 out+"__xc/__y32/__p7/__h{k}/__sq{j}"；所有后端节点由 Lowerer 写入 `legacy_ir`，`_tile_nodes` 捕获任何异常 → 记 `tileir_fallback` + notes，回退旧 `tile_*_f16`/`_expand_tile_exp`；**不动** reduce/BN/softmax/IN/LRN/conv。

**契约与边界**（本地逐位对拍）：f16/f32 有限输入下 add/sub/mul/max/min、Relu、Clip、Exp 字节级等价旧路径；已知差异仅出现在非有限/符号零：Relu(-0) 旧 0x8000→新 0x0000（值相等，符合 max(x,+0) 约定）；Exp(±Inf) 旧 fma(0)→NaN、新为 clamp 后 exp 的结果（+Inf→0x7c00(+inf)，-Inf→0x0000(0.0)）；NaN payload 可能不同。tolerance/e2e 只用有限输入。

**回归与数据（合入后仓库实测）**：
- `tools/test_xmnpu_tilegen.py` 149 checks PASS；`test_xmnpu_lowering.py` 99/99；`test_xmnpu_compile.py` 17/17；`test_xmnpu_ir.py` 29/29；`test_xmnpu_convgen.py` 43/43；`artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS。
- 14 模型 `--tile-backend off` plan sha 与冻结基线逐字节一致（mnist 5c650c47、superres baa80427、squeeze 8629fa11、resnet 1c7db427、mobile 04a6102f、densenet 0ab23178、emotion feb34737、shufflenet dca6d03b、efficientnet 38d3cee1、inception 92381185、tinyyolov2 ba3db60e、candy b17438ef、mosaic d47526af、googlenet 0fd768a7）。
- 同 14 模型 tileir 输出（固定 seed=0 输入）与 off **逐位相等**（`bitwise=True`，finite=True；`tileir_fallback=0`）；tileir_ops：mnist 5、superres 3、squeeze 26、resnet 26、mobile 45、densenet 363、emotion 26、shufflenet 37、efficientnet 85、inception 57、tinyyolov2 2、candy/mosaic 15、googlenet 57。googlenet tileir plan b89729e8… 3,071,933B（off 3,070,977B 0fd768a7…），default-pattern reference 下 12/14 模型 outputs_fnv64 相同；candy/mosaic default pattern 输入得到全 NaN 输出（fma 路径 0xfe00 / TileIR 路径 0x7e00），数值相等但 payload 不同（固定有限输入下逐位一致）。
- CLI 路径：`--tile-backend bogus`→argparse rc2；`--tile-backend tileir` 且未启用 P1/f16（默认 precision auto→P0，或 `--precision f32`/`--lowering p0`）→`[E_LOWERING] --tile-backend tileir requires P1 lowering (f16)` rc2。最小示例：
  ```bash
  tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mnist.onnx --precision f16 --out /tmp/p2off --json
  tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mnist.onnx --precision f16 --tile-backend tileir --out /tmp/p2tir --json
  tools/mlvenv/bin/python tools/test_xmnpu_tilegen.py
  ```
- guard 状态（待 kc-guard，先不真机）：新 tileir 输出列出**新生成 ELF** `tile_<12hex>.elf`（googlenet `tile_c28ec5ad19bc.elf` 37,144B、densenet `tile_861b64d7bd92.elf` 235,800B，需 `TO.write_tile_elf` 物化）；preflight 报未豁免 `ISA_SYNC_UNVERIFIED`（d60 b5l=1 变体，G-04）与 `ISA_CTRL_UNVERIFIED`（d4c/06，G-03）→ 等 kc-guard 评审/登记；旧 tileir v1 whitelist ELF 仍 PASS。另注意 e2e/bundle 的 `materialize_elfs` 目前不写 `compiled["tile_funcs"]` 的 tile ELF，接入设备前需补。

## 16. ConvTranspose（stride=1）降级接入（2026-12-24 13:05）

> 本节为最新追加；§1 状态表保留 2026-12-21 快照（当时 lowering 测试 55 项、IR 29 项等）。
> 当前计数：lowering 99/99、IR 34/34、`test_xmnpu_convtranspose.py` 22/22，QA 26/26。
> 实现 kc-lower（Team task-18），独立只读复核 kc-ir（task-19，PASS 建议合并），文档 lead 回填。

- `tools/xmnpu_ir.py`：`IR_OPS` 增 `ConvTranspose`（75→76），`EXTRA_OPS`；
  `OP_CATEGORY["ConvTranspose"]="conv"`；`P0_LOWERABLE_OPS` 保持 15 项不变。
- `tools/xmnpu_lowering.py`：`LOWERING_OPS`/hint 增 `ConvTranspose`；
  `_conv_weights` 接受 ONNX 权重 `[Cin, OC/G, KH, KW]`，按组 reshape
  `[G, ICg, OCg, KH, KW]` → transpose(0,2,1,3,4) → 空间翻转 → `[OC, ICg, KH, KW]`；
  stride=1 等效 pads 为 `effK-1-pad`（`effK=(K-1)*dil+1`，左/右/上/下分别换算），
  任一侧 <0 报错，不静默截断。校验 rank=4、N=1、f16 计算、常量权重/可选 bias、
  权重形状/分组、stride=(1,1)、output_padding=(0,0)、直接 IR `auto_pad="NOTSET"`；
  不满足时给出结构化 `E_LOWERING`/`E_SHAPE_INFER`。`_lower_conv` 分派复用现有
  Conv 路径；`lower_graph` 分派 `("Conv","ConvTranspose")`。BN 折叠只作用于
  Conv，不会被误融到 ConvTranspose。
- ONNX `auto_pad="SAME_UPPER"/"SAME_LOWER"` 由 importer `_op_ConvTranspose` 已有
  逻辑解析为具体 pads；lowering 不接收 auto_pad 语义，直接 IR 只许 NOTSET。
- 支持子集：f16、rank-4 N=1、常量通道；stride=1；group≥1、dilation≥1、
  非对称 pad、1×1/2×2/一般 KH×KW、有/无 bias；pads/auto_pad 解析。
- 限制：stride≠1、output_padding≠0、rank≠4、N≠1、动态权重/偏置、权重形状/分组不符、
  负等效 pad 均明确拒绝；**仅主机 lowering/interpret 语义，未生成真实 ConvTranspose
  内核、无新 ELF/guard 变更、未真机**。
- 测试：`tools/test_xmnpu_convtranspose.py` **22/22**（6 组数值 + 8 诊断；
  含 SAME_UPPER/SAME_LOWER、group/dilation/非对称 pad/1×1 bias）；
  `tools/test_xmnpu_lowering.py` **99/99**；`tools/test_xmnpu_ir.py` **34/34**。
  lead 独立 ORT CPU f32 对照 12 组合（stride=1；max_abs ≤5.99e-4）；
  kc-ir 独立复核 PASS（max_abs 2.45e-4–2.80e-4；8 组 SAME pads 对照 ORT 逐位一致）。
- 非阻断备注（kc-ir 复核）：`tools/xmnpu_onnx_importer.py` 既有
  `w_shape[1] != w_shape[1]` 恒假条件待以后清理；`_conv_weights` 里仅针对 Conv 的
  BN 折叠错误文案对 ConvTranspose 不可达。
- 详情与证据见 `notes/xmnpu-convtranspose.md`；工具链状态见 §71；验收口径已同步
  `notes/xmnpu-v1-acceptance.md` 顶部更新注与 §0；`notes/xmnpu-ir-v2.md` 算子表已改为 76。

## 17. P1 Reduce 扩展（Mean/Sum/Max/Min + 单轴 H/W）（2026-12-24 13:48）

> 本节为 Round 14 追加（其后 §18 续更）；§1 状态表保留 2026-12-21 快照。本节时 lowering 测试 114 项。
> 来源：`notes/xmnpu-p1-reduce.md`；独立复核 `notes/xmnpu-reduce-review.md`。

- `tools/xmnpu_lowering.py`：`_lower_reduce_mean` 泛化为 `_lower_reduce`，支持
  `ReduceMean/ReduceSum/ReduceMax/ReduceMin`；`LOWERING_OPS`/hint 增加 4 个 Reduce 类别。
  rank-4 NCHW f16 输入（物理 NLC `[N,H,W,Cp]`）：axes `{2,3}` keepdims=0/1；
  axes `{2}` keepdims=1（`outer=N,D=H,inner=W*Cp`）；axes `{3}` keepdims=1
  （`outer=N*H,D=W,inner=Cp`）。
- 空 axes + `noop_with_empty_axes=1` 校验输出 shape 后 alias 输入，不建节点；
  `stats["reduce_noop"]` 计数。缺省/全轴、其他 axes 集合、单轴 keepdims=0、
  `ReduceProd`、NHWC view、rank≠4 明确拒绝，不静默降级。
- 后端：`xmnpu_ops.reduce`；sum/mean 用 f32 树形累加并转 f16，mean 乘 `1/D`；
  max/min 用 f16 树形归约。`inner > xops.MAX_DIM (65535)` 预检（`E_LOWERING`）。
- 测试：`tools/test_xmnpu_lowering.py` **114/114**（新增 15 check：spatial Sum keep0、
  Max/Min 全负 keep1、W-mean/ H-sum keep1、noop identity、axes/单轴 keep0/Prod/
  inner 上限诊断）；`test_xmnpu_ir.py` 34/34、`test_xmnpu_compile.py` 28/28、
  `test_xmnpu_guard.py` 209/209、`test_xmnpu_preflight.py` 65/65、QA 26/26（36.1 s）。
  独立复核 PASS（`notes/xmnpu-reduce-review.md`；numpy 84/84、ORT 16/16、边界探针）。
- 边界：**仅主机 lowering/interpret 语义，未真机、无新 ELF/plan、无 guard 变更**；
  未支持任意轴组合、rank≠4、单轴 keepdims=0、ReduceProd、动态 axes、f32/i8。
  文档同步：`notes/xmnpu-toolchain-status.md` §72、`notes/xmnpu-v1-acceptance.md`、
  `notes/xmnpu-p1-reduce.md`、README。

## 18. P1 Softmax rank-4 通道轴（axis=1/-3）主机 lowering（2026-12-24 17:45）

> 本节为最新追加；§1 状态表保留 2026-12-21 快照。当前 lowering 测试 **122 项**。
> 来源：`notes/xmnpu-p1-softmax-rank4.md`；独立复核 `notes/xmnpu-softmax-rank4-review.md`
> （kc-ir，Team task-28/29；含 NHWC-flag MEDIUM 修复与 Delta PASS）。

- `tools/xmnpu_lowering.py::_lower_softmax`：
  - rank-4 NCHW 增加 **axis=1（含归一化 axis=-3）** 通道轴：物理 NLC `[N,H,W,Cp]`，
    `rows=N*H*W`、`cols=C`、`cp=align16(C)`，复用既有 `xmnpu_ops.softmax_f16`
    （f32 max/exp/sum，f16 输出）；无需新内核/ELF。
  - 输出 ready metadata：`rank=4, N, H=out_shape[2], W=out_shape[3], C, Cp,
    logical_shape`；NCHW 逻辑输出，不带 `nhwc`。rank-2/rank-3 最后一轴语义不变。
  - 拒绝（`E_LOWERING`）：rank-4 非通道轴（例如 axis=3/W；默认 axis=-1 归一化为 3 亦拒绝）、
    rank-4 带 NHWC-flag 的输入视图、其他秩、rows>60000。
  - NHWC guard（独立复核 MEDIUM 后修）：`_operand_ready_same` 取得 ready 结果后，
    若 `r.get("nhwc")` 立即 `E_LOWERING`；防止 NHWC 逻辑视图被静默当作 NCHW 按 C 归一化。
  - 限制：仅主机 lowering/interpret；未新增 guard 规则/豁免、无新 ELF、未触设备。
    不覆盖 H/W 等非通道轴的 Softmax、NHWC 逻辑视图、任意 axes/rank-5、f32/i8/fp8 通用
    Softmax；不改变既有物理 padding 通道不参与归一化的事实。
- 测试：`tools/test_xmnpu_lowering.py` **122/122**（原 117；新增 5 checks：`softmax_r4`
  `[2,7,3,4]` axis=1 非对齐 C、`softmax_r4_c1`、`softmax_r4_axis_neg3`、
  `softmax_r4_axis3_rejected`、`softmax_r4_nhwc_flag_rejected`）。
  回归：IR 34/34、compile 30/30、guard 209/209、preflight 65/65、robustness 40/40、
  QA 26/26（35.7 s）；未触设备。
- 独立复核：kc-ir task-28 主功能 PASS（独立 probe 17/17），发现 MEDIUM
  （NHWC-flag 反例 `[1,8,8,8]` + dead Transpose perm=[0,3,1,2] 静默错，max_abs 0.26595）；
  lead 修复并加负例后 task-29 delta PASS（原反例报 `E_LOWERING`，NCHW `[2,7,3,4]`
  max_abs 2.91e-4 正常）。复核笔记 `notes/xmnpu-softmax-rank4-review.md`
  sha256 `ecf4a392…`；详情 `notes/xmnpu-p1-softmax-rank4.md`，工具链 §79。

## 19. P1 逐点 Max/Min/Neg/Abs 与 rank-3 I/O 主机 lowering（2026-12-24 18:59）

> 追加节；§1 状态表仍为 2026-12-21 快照。当前 lowering 测试 **135 项**（122 + 13）。
> 来源：`notes/xmnpu-p1-elementwise-ext.md`；独立复核
> `notes/xmnpu-p1-elementwise-review.md`（kc-guard3，Team task-33）。仅主机/离线。

- `tools/xmnpu_lowering.py`
  - `ELEMENTWISE` 增加 `Max→max`、`Min→min`，复用 `_lower_elementwise`
    （rank-4 NCHW / rank-3 NLC / rank-2 NC；非常量输入必须与输出同形同布局，否则
    `E_LOWERING`；常量输入用 `_full_from_const_array` 物化）；优先
    `_tile_nodes("binary", "max"/"min")`（tilegen），无 tilegen 回退 legacy
    `tile_max_f16/tile_min_f16`。
  - 新增 `_lower_neg_abs`：`Neg = tile_mul_f16(x, -1)`；`Abs = tile_max_f16(x, -x)
    → tile_add_f16(..., +0)`，中间缓冲用 `_scratch`，最终输出 `_out_buf` 并写完整
    ready metadata（rank-3 带 `L`）。`+0` 步骤使主机 `Abs(-0)` 归一为 `+0`。
  - `LOWERING_OPS` 新增 `Max/Min/Neg/Abs`（elementwise）；更新 P1 unsupported hint。
  - `pack_input`/`unpack_output` 增加 rank-3 NLC 支持（逻辑 `[N,L,C]`，物理
    `[N,L,Cp]`，`Cp=align16(C)`，padding 0，host 往返逐位测试）。
- 验证（仅主机 interpret）：`test_xmnpu_lowering.py` **135/135**（基线 122 + 新
  13 项；Max/Min rank4 双输入与常量广播、Neg/Abs 数值与 `±0`、rank3 pack/unpack、
  rank3/rank2 Max/Min/Abs、非常量形状不匹配 `E_LOWERING`）；IR 34/34、compile 30/30、
  guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（34.8 s）。
- 独立复核：kc-guard3 PASS（无阻断；`notes/xmnpu-p1-elementwise-review.md`
  sha256 `894266bbee9613293b65507826f550ba09e2df29124389a04cfde0ba77113c64`）：
  - F1（既有 TileIR/legacy 差异，MEDIUM 说明）：Max/Min `±0` tie-break 两条路径
    分别保留第一/第二操作数；数值相同但符号位可不同，不宣称逐位一致。
  - F2（LOW）：rank3/4 Neg 输出物理 padding 通道为 `-0`（`unpack_output` 丢弃
    padding 后逻辑值正确）；若下游直接消费 padded buffer，需规范化约定。
  - F3（LOW）：新路径的 TileIR 分支、NaN/±0/Inf 与 padding 断言覆盖不足；
    独立 host 探针已覆盖但未入仓。I1：importer 的 3+ 输入 Max/Min 仍 `E_GRAPH` 拒绝。
- 边界：不覆盖非常量广播、3+ 输入变参 Max/Min、任意 rank/其他 dtype；未触设备/ADB，
  未改 guard/preflight、无新 ELF/plan、未 commit；真实 NPU 上 NaN/±0/Inf 与
  `Abs` 三步链行为未验。
