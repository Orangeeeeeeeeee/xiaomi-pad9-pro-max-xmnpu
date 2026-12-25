# xmnpu int8/u8 量化模型 lowering 集成（task-83，kc-ir）

> 状态：进行中（2026-12-22 08:27）。已落盘：e2e/compile 的 `precision=f32` 量化路由、
> `xmnpu_lowering.lower_graph` 的 int8 dispatch、golden/int32 语义核查；
> 阻塞于 `tools/xmnpu_onnx_int8.py`（kc-asm task-79 正在实现，接口已对齐）。
> 本地两 int8 模型 e2e 尚未 PASS（等待 int8 lowering 模块）。

## 1. 目标与约束

- 两个 int8 模型：`mobilenetv2_int8`（224×224 in，1000 类 out）、`shufflenetv2_int8`
  （224×224 in，1000 类 out）。输入/输出均为 **f32**（首节点 QuantizeLinear / 末节点
  DequantizeLinear），计算为 u8 激活 + i8 权重 + i32 偏置。
- 验收：本地 e2e 逐位一致（`tolerance={precision:"exact", gate:"bitwise_exact",
  atol:0, rtol:0, quantized:true}`）；真机后续由 lead 安排。
- golden 用 `xmnpu_model_lib.build_reference_evaluator`（ReferenceEvaluator opset 19 +
  com.microsoft QLinearAdd/QLinearGAP 参考实现），不用 ORT CPU QLinearConv：ORT 1.32
  CPU 的 QLinearConv 对 u8 激活>127 有 int16 成对饱和 bug（kc-asm 发现，例：
  x[:2]=200,w[:2]=100,C=16,H=W=8,K=1,xs=ws=.02,ys=2,yz=128 ⇒ 规范/Reference=136、
  ORT=135；float DQ-Conv-Q 路径=136）。
- dtype 约定（与 ONNX/ReferenceEvaluator 一致）：卷积/MatMul 累加 int32 + int32 bias；
  requant 输出 `clip(rint(acc * (x_scale*w_scale/y_scale) + y_zp), 0, 255)`（u8）或
  `clip(rint(...), -128, 127)`（i8），ratio 取 f64 精确（xs*ws 为 f32 乘积后除 ys）；
  QuantizeLinear `clip(rint(x / scale) + zp, 0, 255)`（**除法**，不是乘倒数）；
  DequantizeLinear `(q - zp) * scale`（f32）；QLinearAdd/QGAP 用 int64 差 + f64
  scale/shift + rint+clip；QLinearMatMul 先 `cd = rint(acc*alpha) + y_zp` 再 clip。
  QuantizeLinear 边界 rounding 用 RNE（np.rint）。
- 模型量化事实（已用脚本核查）：两模型 w_zp 全 0；x_zp/y_zp 均有非零值（mobile:
  x_zp {0,132,136,107,...}、y_zp {0,128,130,160,...}；shuffle: x_zp {0,129,128,130,
  132,138,141,111,...}）；pads 仅 0 或 (1,1,1,1)，strides 1 或 2，kernel 1x1/3x3；
  mobile 52 个 QLinearConv，group {1,32,96,144,192,384,576,960}（depthwise group=C）；
  shuffle 56 个，group {1,24,58,116,232}。
- **int32 wrap 核查**：shuffle 5 个 QConv 的 bias 含 `-2147483648`（fused Conv_118/178/
  197/227/242_quant，均 1x1 group1，x_zp=y_zp=0）：在真实 golden 输入下，
  `acc (int64)` 有 4 层出现下溢（154/1157/33/49 个元素，全部在 bias=-2^31 的通道上），
  但对应 channel 的 `w_scale ≈ 6.6e-15`（dead channel），wrap 与否的量化输出逐位相同
  （5 层全部 match 参考）。实现用 int32 wrap 或 int64 均可与 golden 一致；建议保留
  int32 wrap 以贴合规范。
- shuffle 结构含 **f32 精确子图**：DQ→Concat/Reshape/Transpose([0,2,1,3,4])→Q→Split 等
  （通道 shuffle 的 u8 量化/反量化中间层），必须按 f32 语义实现（f32→f16 会破坏
  bitwise 一致）。两模型 ops 清单见 §2。

## 2. 两个模型 IR 结构（importer v2 输出）

| 模型 | 节点 | op 配置 |
|---|---|---|
| mobilenetv2_int8 | 69 | QLinearConv 52, QLinearAdd 11, QLinearGlobalAveragePool 1, QLinearMatMul 1, QuantizeLinear 1, DequantizeLinear 2, Reshape 1 |
| shufflenetv2_int8 | 189 | QLinearConv 56, QuantizeLinear 18, DequantizeLinear 34, Concat 16, Reshape 32, Transpose 16, Split 13, ReduceMean 1, MaxPool 1, QLinearAdd 1, QLinearMatMul 1 |

- importer v2 已支持这些算子（task-79 importer 侧：QLinearConv/QLinearAdd/QLinearMatMul/
  QLinearGlobalAveragePool/Q/DQ 校验、MaxPool u8/i8 支持）；IR 节点保留 ONNX 输入引用
  （scale/zp/bias 为 `graph.values[...]` 常量，`const` 是 little-endian bytes），attrs 为
  ONNX 原名（QLinearConv: pads/strides/dilations/group/kernel_shape/auto_pad 等）。
  `QuantizeLinear.attrs["axis"]` 可为 per-channel（shuffle 13 个 Q/DQ 带 axis 属性）。

## 3. 集成路由（已落盘）

### 3.1 e2e（`tools/xmnpu_e2e_model.py`，kc-ir 小 hunk）

- models.json 的 int8 项 tolerance 为 `precision="exact", gate="bitwise_exact"`；
  `run_case` 在解析 tolerance_policy 后：
  ```python
  precision_requested = precision
  if tolerance_policy.get("quantized") and str(precision).lower() != "f32":
      precision = "f32"          # quantized 模型外部 IO/编译走 f32 路由
  ```
  （`models.json` 的 `e2e.precision` 保持 f16 不改；report 同时记录
  `precision_requested` 与 effective precision；tolerance 仍 exact。）
- `build_io_contract` 要求 `internal_dtype == PRECISION_TO_DTYPE[precision]`；
  f32 路由下 input/output 均为 f32（[1,3,224,224] NCHW / [1,1000] NC）。
- `test_xmnpu_e2e_model.py` 27/27、`test_xmnpu_compile.py` 28/28、QA 26/26 PASS；
  15 个已 PASS 的 f16 模型 plan sha 不变。

### 3.2 compile（`tools/xmnpu_compile.py`，kc-ir 小 hunk；kc-p3 后续也改了此文件）

- `_QUANT_ROUTE_OPS = {QuantizeLinear, DequantizeLinear, QLinearConv, QLinearAdd,
  QLinearGlobalAveragePool, QLinearMatMul}`；`_has_quantized_route(graph)`。
- `quant_route = (precision in ("auto","f32") and lowering in ("auto","p1") and
  _has_quantized_route(graph))`；quant_route → `use_p1=True`、P1 precision 检查放行、
  tile_backend 拒绝、`probe_lowering`/`lower_graph` 传 `precision="f32"`、
  report["lowering"]["quant_route"]=True；`effective_precision="f32"`。
  （09:35 复核补丁：原条件仅 `precision=="f32"`，CLI 默认 `auto` 时量化图会落到 P0 报
  `E_LOWERING_UNSUPPORTED`；现在 auto 也走 f32 quant 路由，非量化图 auto 语义不变。）
- `_p1_output_bytes` 支持 f32；`run_reference` 输出按 io entry dtype 取 f32/f16。
- 非 quant 的 `--precision f32` 仍 `E_DTYPE` 或 lowering_unsupported（不变）；
  默认 f16 路径逐字节不变。
- 注意：直接调用 `compile_model(...)` 时 int8 模型需显式 `precision="f32"`；
  e2e 已自动改传。`--lowering p0`/`--analyze-only` 等语义不受影响。

### 3.3 lowering dispatch（`tools/xmnpu_lowering.py`，kc-ir 小 hunk，08:21）

- 新增 `_INT8_ROUTE_OPS`、`needs_int8_lowering(graph, precision="f32")`；
- `lower_graph(graph, *, precision="f16", strict=True, tile_backend=None)` 开头：
  ```python
  if needs_int8_lowering(graph, precision):
      from xmnpu_onnx_int8 import lower_int8_graph   # late import
      return lower_int8_graph(graph, strict=strict)
  ```
  ImportError → `E_LOWERING`（"quantized graph requires tools/xmnpu_onnx_int8.py"）。
- 其余路径逐字节不变（lowering tests 99/99 PASS）。`probe_lowering(..., precision="f32")`
  经 `lower_graph` 自动走 int8 分支，analyze-only 报告可用。
- 接口契约（与 kc-asm 对齐，m09411/m09454）：
  `lower_int8_graph(graph: Graph, *, strict: bool=True) -> LoweringResult`
  （可直接 `from xmnpu_lowering import LoweringResult` 返回；字段
  `legacy_ir/io_layout/stats/notes/diagnostics` 等）。kc-asm 负责模块实现：
  纯 GC 原语/现有内核 + 必要新 i8/u8 小内核（避免改 GC），本地 interpret 对拍
  ReferenceEvaluator/int32 规范；IO 为 f32（input f32 NCHW→首 Q u8；output 末 DQ 后
  f32 [1,1000]——复用现有 e2e f32 IO 契约，不新增 u8 外部 entry）。

## 4. 待解与后续

0. **09:26 分工（lead m09843）**：kc-asm 接手 `tools/xmnpu_onnx_int8.py` 唯一作者
   （他负责 GC 侧 int8 节点 compile+interpret 与新内核），kc-ir 转为复核 importer/lowering/
   ReferenceEvaluator 语义、核查/修补 int8 路由与 E_* 诊断（不写该文件）。**09:41 状态**：
   模块仍未落盘（GC mtime 03:42）；kc-ir 已补 compile auto 路由（§3.2）并跑回归：
   compile 28/28、lowering 99/99、e2e 27/27、IR 34/34、QA 26/26 PASS；e2e int8 路由实测
   在模块缺省时给出 blocked[compile]=E_LOWERING_UNSUPPORTED，报告 precision=f32、
   precision_requested=f16、compile.diagnostics E_LOWERING hint "No module named
   'xmnpu_onnx_int8'"。
0.5. **验收口径（lead m10028，10:04）**：采用方案 (a) —— int8 本地验收 = 语义 lowering
   + numpy interpret 对 golden **逐位一致**（`test_xmnpu_onnx_int8.py` 2/2 PASS、max_abs=0、
   0/1000 mismatch）；e2e `--local-only` 预期 `blocked[compile]=E_INT8_COMPILE_NOTIMPL`
   （不得产假 plan / 不得自称 local PASS）。`m1_*_int8.json`/P4 状态记为
   `P1-d semantic local PASS; device/compile pending (E_INT8_COMPILE_NOTIMPL)`，归入
   P1-d 二阶段（真机可执行 qconv 内核待做）。P4 队列结束（约 10:10）后配合 kc-asm 的
   GC interpret hook 接线复核：最小 hunk、保留 E_INT8_COMPILE_NOTIMPL、不破坏已冻结
   M1 plan sha。
1. 等 kc-asm 的 `tools/xmnpu_onnx_int8.py`（骨架/两模型逐步）落地后：
   - **10:03 已落地并复核**：`tools/test_xmnpu_onnx_int8.py` 2/2 PASS（mobile 69 nodes / shuffle
     189 nodes，bitwise 0/1000 mismatch）；独立交叉验证 `models/golden/*.ref.npz`
     `in::`/`out::` → `I8.interpret_ir(lower_graph(g, precision="f32").legacy_ir, ...)`
     **两模型 max_abs=0.0、mismatch 0/1000（f32 bitwise）**。方案 A：`compile_node`
     抛 `E_INT8_COMPILE_NOTIMPL`，GC 对 12 个语义 op 的接线待 kc-asm 解冻后补（当前
   - **10:24 GC hook 落盘并复核**（kc-asm 10:21 GC 90079B，10:10 int8_ops 4043B）：
     `GC.compile_graph` 在节点循环首对 12 语义 op 调 `xmnpu_int8_ops.compile_node`
     → `XmnpuError("E_INT8_COMPILE_NOTIMPL", op=工作首节点 quant_u8_f32)`，不进 plan/buf
     分配；`compile_model` 原样上抛该码。两模型 e2e `--local-only --no-report` 与
     `--dry-run` 均 `blocker[compile] E_COMPILE_ERROR: XmnpuError:
     [E_INT8_COMPILE_NOTIMPL] op=quant_u8_f32 ...`（符合裁决 a）。`GC.interpret(ir, None)`
     在注入 NHWC f32 物理输入 hex 后走 `I8OPS.interpret_gc`，两模型 golden 对拍
     **max_abs=0.0、0/1000 bitwise mismatch**（注意：脚本直接注入时须先
     NCHW→NHWC 转物理布局；e2e 的 `encode_input` 会做）。回归：compile 28/28、
     lowering 99/99、IR 34/34、e2e 27/27、QA 26/26 PASS；冻结 plan sha 不变
     （mnist `5c650c47…`、mobilenetv2 `04a6102f…`）。
   - 验收口径（e2e blocked vs 模块 bitwise）已由 lead 10:04 裁决 (a)。
   - 用 e2e `--models mobilenetv2_int8,shufflenetv2_int8 --local-only` 跑本地；
     核对 `precision=f32`、`precision_requested=f16`、tolerance exact、bitwise 输出；
   - 若失败，按 golden 层/节点定位（先用 `tools/xmnpu_compile.py ... --precision f32 --analyze-only` 探 lowering 可行性；对照 ReferenceEvaluator intermediate 与 `legacy_ir`/解释输出）；
   - 与 kc-p3 补 int8 × optimize/memplan × segment/bench/robustness 测试；
   - 若出现新 ELF/kernel：通知 kc-guard task-72 provenance 登记、补 e2e/report 的
     sha/计划快照、更新 `models.json` 状态（仅 lead 允许后）。
2. 需要 kc-asm 确认：`lower_int8_graph` 的 `stats`/`notes` 字段约定、新 legacy node op
   名称与参数格式（同步给 kc-guard/k-e2e 白名单）、QConv per-channel scale、
   QDQ per-channel axis、group=1/depthwise 的 weight 布局、f32 shuffle 子图的精度实现。
3. 文档：本文件 + 完成后补 `notes/xmnpu-lowering.md` §16 与 `notes/xmnpu-toolchain-status.md`、
   `models/reports/m1_mobilenetv2_int8.json`/`m1_shufflenetv2_int8.json`（等 lead 解除冻结后）；
   重跑全量本地 status_all 与 QA 26/26。
4. 真机：两个 int8 模型真机 e2e 需 lead 排期并持设备锁；本地 PASS 前不动设备。

## 5. 关键命令

```bash
# 本地 int8 e2e（模块落地后；--no-report 可先试）
tools/mlvenv/bin/python tools/xmnpu_e2e_model.py --models mobilenetv2_int8,shufflenetv2_int8 --local-only --no-report --work-root /tmp/kc_ir_int8
# 分析导入/lowering 可行性
tools/mlvenv/bin/python tools/xmnpu_compile.py models/prepared/mobilenetv2_int8.onnx --precision f32 --analyze-only --out-dir /tmp/kc_ir_int8_an
# 相关回归
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

## 6. task-89 Stage-1 离线原型（kc-conv2，2026-12-22）

> 设计文档见 `notes/xmnpu-int8-p1d-design.md`（kc-ir 维护）；本节记录**已落盘的离线原型、接口草案与实测数字**。

### 6.1 文件与状态

- `tools/xmnpu_int8_device.py`（新增，未改生产 GC/lowering/内核）：Exact-First 分解的确定性 plan 构建 + numpy 解释器 + inventory CLI。
- `tools/test_xmnpu_int8_device.py`（新增）：**12/12 PASS（约 9.3s）**，覆盖 inventory/边界、零拷贝 alias、copy2d 配方对拍、pack 往返、EO.reference_exact 对拍、两模型全链路逐位、f32 反例、broadcast 模式、int32 wrap/DD stress、诊断错误码。
- 运行：`tools/mlvenv/bin/python tools/test_xmnpu_int8_device.py`；inventory：`tools/mlvenv/bin/python tools/xmnpu_int8_device.py --no-layers`。

### 6.2 数值与接口契约（已验证）

- 语义恰为设备目标：`acc_i32 = conv_int32(x_u8, w_s8) + bias_i32`（**mod 2^32 wrap，不饱和**）；`R = round_even(clip(acc_i32 * r32 + yzp))`；`r32 = f32(f32(xs) * f32(ws) / f32(ys))`；u8 输出 `+128` 偏置后 clip。golden（ONNX ReferenceEvaluator）R 用 f64 乘加，`acc_i32` 为 int32 wrap。
- `run_plan(plan, x_phys_nhwc, w, *, mode="dd"|"exact64"|"f32", w_mode=None, bufs=None, return_stats=False)`；bias 已折入 `plan.B_i32 = bias - xzp*sumW`（**不再接受外部 bias 覆盖**；kc-ir 复核意见已修）。
- `simulate_model(ir, feed_logical, *, mode="dd", w_mode="replicated", plans=None, check_golden=True, collect_layers=False)`。
- `materialize_b_buffers(plan, w, bufs)`：按 `pack_chunk_b` 物化每个 `b_buf`（replicated=`n_blocks` 行，broadcast=1 行），解释器从 `bufs[ch.b_buf]` 读 B，**打包布局已端到端走通**。
- `w_mode`：**默认/首版目标 `replicated`**（`DEFAULT_W_MODE`）；`broadcast` 仅用于 inventory 内存估算与通过后的单节点探针（P1 pitch=0 TMA 尚未真机验证）。
- 诊断（全部 `XmnpuError` 带 `node`）：`E_INT8_DEVICE_CONST`（缺常量）、`E_INT8_DEVICE_DTYPE`（输入非 u8/权重非 i8）、`E_INT8_DEVICE_GEOM`（形状/几何/参数）、`E_INT8_DEVICE_WZP`（非零 w_zp）、`E_INT8_DEVICE_WINDOW`（8KB TMA 窗口）、`E_INT8_DEVICE_DILATION`、`E_INT8_DEVICE_GROUP`、`E_INT8_DEVICE_MODE`、`E_INT8_DEVICE_SHAPE`、`E_INT8_DEVICE_BOUND`、`E_INT8_DEVICE_CHUNK`、`E_INT8_DEVICE_RECIPE`。`EO.validate_spec`/`EO.tma_arg_strings` 失败均包装为上述诊断；输入/权重/输出物理 shape 在 `build_plan` 校验。

### 6.3 实测 inventory（默认 replicated；别名优化后）

| 项 | mobile | shuffle |
|---|---|---|
| qconv / exactconv / merge=int32 / requant=DD | 52 / 1177 / 960 / 960 | 56 / 533 / 432 / 432 |
| copy2d 节点 / zero-init A 块 | 109,645 / 0 | 36,189 / 13 |
| B broadcast / replicated | 2,639,328 / 102,873,472 B | 1,407,336 / 38,528,448 B |
| A 字节（不含 alias=x 层）/ partialC / xpad | 25,338,592 / 46,092,288 / 4,372,812 | 8,089,520 / 15,478,784 / 1,177,508 |
| max C chunk / max A 窗口 / max B row / max |partial| 界 | 256 / 8192 / 8192 / 8,355,840 | 232 / 8192 / 8192 / 7,572,480 |

- 全部 chunk 满足：`|partial| ≤ 255*128*C ≤ 2^23`；A 行窗口 `R*C ≤ 8192`；B 行 `C*OC ≤ 8192`；`C` 上限逐 OC：OC=8→128、16→256、32→256、64→128、128→64、256→32、512→16；OCp 先补 8 再贪心 512/256/.../8；depthwise 固定 8 通道块（对角矩阵，K=KH*KW*8）。
- A 配方：tap-major `k = tap*C + c`（std）/ `tap*8 + cl`（dw）；xpad 用 copy2d 填 xzp（pad 常量缓冲）；copy=W*C 等字段由 GC copy2d 自动按 512 字节分段。
- 零拷贝：`alias_x=True`（std 1x1 s1 pad0、单 K chunk、n_pad==n_pix）时 A 直接引用 `x` 缓冲（mobile `v_480_quantized` 112×112 C32→OC16、`v_483_quantized`、`v_489_quantized`、`v_507/516/525`；shuffle 无）。**最小垂直切片候选：`v_480_quantized`（单 exactconv + 单 merge + 单 requant，无 im2col/copy2d，无分块）**。

### 6.4 全链路验证结果（test 断言）

- mobile dd：52 层、6,678,112 元素、**0 mismatch**、final_equal_golden=True、输出 sha `08e522ed…11ae7981` 与 golden npz 逐位一致；2.4s。
- shuffle dd：56 层、1,950,200 元素、**0 mismatch**、final_equal_golden=True、输出 sha `3f13694c…b180cdb`；`max_abs_acc = 2,147,519,706 > INT32_MAX` 且 wrap 后仍逐位一致（dead 通道边界）；0.9s。
- f32 naive requant 反例：mobile 345,071 处值不等、50 层坏、final_equal_golden=False（证明 DD 必要）。
- broadcast 模式 dd 同样 0 mismatch；exact64 模式 0 mismatch。
- `EO.reference_exact == _exactconv_ref` 逐位；`pack_chunk_a` 长度=`n_pad*klen`、`pack_chunk_b` 长度=`b_buf_bytes`、`EO.unpack_b` 回读==`chunk_b_matrix`；copy2d 配方执行结果==`build_A_reference`（含 std s2 pad1、dw s2 k3、dw s1 k3、K-split 层）。
- DD stress：50,000×8 随机 int32（±2^31 全域）→ u8/i8 输出与 exact64 0 mismatch；`i32_wrap` 边界单测。

### 6.5 关键风险与下一步（Stage-2 前）

1. **节点数/规模**：全模型 ~112k 节点（copy2d 占 109k，depthwise im2col 每条 8 通道×9tap×OH 一张）；GC 接入前必须评估 `--split-nodes`/guard/preflight/runner instantiate 上限（mobile 曾 11,380 节点触发 instantiate 异常）。优化候选（未实现）：先按 8 通道块整图重排（块主序）后按 kw=0..2 合并每 tap 24B（约 3× 减少）；或新增 im2col/gather 内核；建议 Stage-2 先单层垂直切片（零拷贝 `v_480`）再谈全模型。
2. **新设备原语**（设计稿 §4.3/§4.4）：① int32 merge（exactconv f32 partial 求和 + B_i32，**int32 2^32 wrap**）；② DD requant（f32 two_prod/two_sum 或等价精确序列；DD 在 f32 ALU 上不得被融合成 FMA，否则需 Dekker 拆分/新内核）；③ 需要时 A 零填充/xpad（现有 copy2d 可做，pad 值 xzp）。
3. **真机前**：所有新内核/plan 需 guard 模板与 provenance 登记（kc-guard）、lead 批准后才可单节点真机；broadcast 路径未真机验证，首版不用。
4. **非 qconv 量化算子**（QAdd/QGAP/QMatMul/QDQ/ReduceMean/MaxPool/布局）尚未做设备 lowering：mobile 11 qlinear_add + 1 qgap + 1 qmm + 2 dequant + 1 quant + 1 reshape；shuffle 16 concat + 13 split + 16 transpose + 32 reshape + 34 dequant + 18 quant + 1 maxpool + 1 reduce_mean + 1 qadd + 1 qmm。整模型 e2e 前需按设计稿 §4.5 逐个排期/实现。
5. **接口对拍**：kc-ir 已提出用 `EO.pack_a/pack_b/validate_spec` 对拍（已纳入测试）；Stage-2 GC 接入前需 kc-ir 复核 plan 节点形态与 guard/preflight，且解冻后由 lead 协调最小 hunk。

## 7. 垂直切片原型（Stage-2 第一步，kc-conv2，2026-12-22）

- 新增（未改共享 GC/lowering 文件）：
  - `tools/xmnpu_int8_kernels.py`：`Int8MergeS32Kernel`（s32 加法，127 words）、`Int8DdRequantU8Kernel`（f32 DD 重定量，358 words）；指令级 sim + ELF 生成（`build_elf_bytes`）。
  - `tools/xmnpu_int8_plan.py`：两模型 37 个唯一 EO spec 并集、`exactconv_int8.elf`、`int8_kernels.elf`、v_480 slice plan 构造与本地端到端对拍。
  - `tools/test_xmnpu_int8_slice.py`：`--local-only` 打包本地对拍；`--device` 真机单次（自带健康检查/持锁/timeout，待 lead+guard 放行）。
- 切片 `v_480_quantized`（1×1 C32→OC16 u8，n_pix=12544，n_blocks=392，xzp=0，yzp=119）：
  - `n0_exactconv`（`EO.kernel_name` = `ExactConv_u8_ws8_p1_c32_o16_f32Kernel`，A=401408B，B=200704B replicated，C=802816B）
    → `n1_merge`（p_f32+bias_p→tot_s32）→ `n2_dd`（tot_s32+r32_p+u32 yzp_bits→y_u8 200704B）。
  - plan 1137 B，sha256 `051755d3ccefd38a44619c3011c183afa7b4842ae66bf205713cb64ebd91df60`；
  - 本地结果：merge 0/200704、dd vs golden 0/200704、dd vs exact64 0/200704；输出 sha256 `76572381cd9442704d6ef24cfe772186c5a4f2404a89908230ea93093eb786a6` == golden。
  - ELF：`exactconv_int8.elf` 325,192 B / 37 specs / sha `bf2b16917ba24db4814c28afa5ed1d5555d93a7d0195e4429817f1f050b1bac1`（module_name=`exactconv_int8_kernel.mida`）；`int8_kernels.elf` 5,768 B / sha `1e69227d7b402b272fd4f4a1399737826e2b71edcb22f86e8b64ac3718ec3e71`（module_name=`int8_kernels.mida`；每 kernel text 末尾以 `A.NOP_WORD` 补到 128B：merge 1024B、dd 2944B）。
- DD 指令序列（硬件版）：`s32→f32`（758/0b）取 a_hi，饱和边界用 flag 修正（`acc_f-(2^31-64)` 钳位）；Dekker 4097 拆分 two_prod + two_sum；`hi` 钳位 ±1024；magic round `12582912.0` 做 RNE（q0、d 两步）；`f32→s32`（756/0c）+ s32 clamp [0,255]（602/1d/1f）+ 低字节存储。
- 已知边界：近半 tie 且大 acc/小 r（如 acc=500, r=0.001f → 0.5000000237）f32 delta+lo 丢修正，500/2000 合成偏差（5/2000）→ 真实两模型 8.6M 元素 0 mismatch；可选校正标志（~30 ops，未实现）。
- 真机状态：**已真机单次 PASS（2026-12-22 15:59，见 §7.3）**；单 spec 哈希与 union 已澄清对齐（见 §7.1），guard provenance 已登记（task-95）。

### 7.1 ELF 来源/规格/限制（2026-12-22 定稿）

- 生成命令：`tools/mlvenv/bin/python tools/xmnpu_int8_plan.py --write-elfs`（会写 `artifacts/xmnpu/kernels/exactconv_int8.elf` 与 `int8_kernels.elf`）。
- `exactconv_int8.elf`：`module_name="exactconv_int8_kernel.mida"`；37 个 spec 去重后按 `EO.kernel_name` 升序；全部 `in_kind=u8, w_kind=s8, out_kind=f32, phases=1, phase_base=0, bias=False, post_scale=None, w_scale=1.0, weight_mode=replicated`；325,192 B，sha256 `bf2b16917ba24db4814c28afa5ed1d5555d93a7d0195e4429817f1f050b1bac1`。单 spec C32/OC16 canonical module 为 5,288 B / sha `c5b974ef139c7aefc97668a0ef5dff0461c420dc601639947cb2bed8eaece58d`（kc-ir 先前 108fea23 系误用 module `xmnpu_int8_exactconv_test.mida`，已澄清）。
- `int8_kernels.elf`：`module_name="int8_kernels.mida"`；2 个手写 asm kernel `Int8MergeS32Kernel`(127 words→text 1024B)、`Int8DdRequantU8Kernel`(358 words→text 2944B)，text 末尾 NOP 补 128B 对齐；5,768 B，sha256 `1e69227d7b402b272fd4f4a1399737826e2b71edcb22f86e8b64ac3718ec3e71`；builder 重放 `tools/xmnpu_int8_kernels.py:build_elf_bytes()`。
- 37 个 exactconv kernel 名：
  `ExactConv_u8_ws8_p1_c104_o64_f32Kernel ExactConv_u8_ws8_p1_c104_o8_f32Kernel ExactConv_u8_ws8_p1_c116_o16_f32Kernel ExactConv_u8_ws8_p1_c116_o32_f32Kernel ExactConv_u8_ws8_p1_c116_o64_f32Kernel ExactConv_u8_ws8_p1_c116_o8_f32Kernel ExactConv_u8_ws8_p1_c128_o32_f32Kernel ExactConv_u8_ws8_p1_c128_o64_f32Kernel ExactConv_u8_ws8_p1_c128_o8_f32Kernel ExactConv_u8_ws8_p1_c144_o16_f32Kernel ExactConv_u8_ws8_p1_c144_o32_f32Kernel ExactConv_u8_ws8_p1_c16_o32_f32Kernel ExactConv_u8_ws8_p1_c16_o512_f32Kernel ExactConv_u8_ws8_p1_c16_o64_f32Kernel ExactConv_u8_ws8_p1_c16_o8_f32Kernel ExactConv_u8_ws8_p1_c192_o32_f32Kernel ExactConv_u8_ws8_p1_c232_o32_f32Kernel ExactConv_u8_ws8_p1_c24_o128_f32Kernel ExactConv_u8_ws8_p1_c24_o16_f32Kernel ExactConv_u8_ws8_p1_c24_o64_f32Kernel ExactConv_u8_ws8_p1_c256_o32_f32Kernel ExactConv_u8_ws8_p1_c27_o16_f32Kernel ExactConv_u8_ws8_p1_c27_o32_f32Kernel ExactConv_u8_ws8_p1_c27_o8_f32Kernel ExactConv_u8_ws8_p1_c32_o128_f32Kernel ExactConv_u8_ws8_p1_c32_o16_f32Kernel ExactConv_u8_ws8_p1_c32_o256_f32Kernel ExactConv_u8_ws8_p1_c32_o64_f32Kernel ExactConv_u8_ws8_p1_c40_o128_f32Kernel ExactConv_u8_ws8_p1_c58_o64_f32Kernel ExactConv_u8_ws8_p1_c64_o128_f32Kernel ExactConv_u8_ws8_p1_c64_o32_f32Kernel ExactConv_u8_ws8_p1_c64_o64_f32Kernel ExactConv_u8_ws8_p1_c72_o8_f32Kernel ExactConv_u8_ws8_p1_c96_o16_f32Kernel ExactConv_u8_ws8_p1_c96_o64_f32Kernel ExactConv_u8_ws8_p1_c96_o8_f32Kernel`
- 已知限制：
  1. DD 指令序列在近半 tie 且大 acc/小 r 的合成样本（acc=500, r=0.001f→R=0.5000000237）存在 f32 delta+lo 丢修正：5/2000 合成样本偏差；真实两模型 8,667,112 + 1,950,200 元素与 v_480 200,704 均 0 mismatch。可选校正标志未实现（~30 ops），当前不加。
  2. broadcast 权重 TMA 路径未真机验证；slice 仅 replicated。
  3. 切片链已通过 guard/preflight 并完成单次真机（§7.3）；尚未接入生产 GC/lowering，当前仍为独立原型脚本。

## 8. 非 qconv 量化算子可行性初探（kc-conv2，2026-12-22 15:05）

- 目的：评估 v_480 之后的下一层切片（QLinearAdd/QGAP/QLinearMatMul 等；mobile 11+1+1，shuffle 1+0+1）。
- 离线对照（`golden_forward` 物理 buffer，numpy f32 直接实现 vs golden）：
  - mobile QLinearAdd 11 层 / 217,384 元素：naive f32 公式 `((a-azp)*asc+(b-bzp)*bsc)/csc+czp` → rint/clip **0 mismatch**。
  - mobile QGAP 1 层 / 1,280 元素：f32 `((x-xzp)*xs).mean((1,2)) / ys + yzp` → rint/clip **0 mismatch**。
  - mobile QLinearMatMul 1 层 / 1,000 元素：f32 `rint(int32matmul*(xs*ws/ys)) + yzp` → **0 mismatch**。
  - 注意：语义参考（`xmnpu_onnx_int8.py`）QAdd/QGAP 用 f64；当前模型数据上 naive f32 恰好全对，若换数据/边界需重新验证，不能当作精确保证。
- shuffle：qadd 1、qmm 1 待查（节点无 `out` 键时用 `outs`）；另有 16 concat_f32、13 split_f32、16 transpose_f32、32 reshape_f32、34 dequant_u8_f32、18 quant_u8_f32、1 maxpool_u8、1 reduce_mean_f32（均为 f32/布局子图，可考虑先做通用 f32 算子）。
- 建议顺序：先完成 v_480 单节点真机 → 单层 QAdd（u8 elementwise，走现有 elem/vector f32 路径 + u8 打包）→ 布局/池化 f32 子图 → 全模型 plan；不在本阶段扩太远。

## 7.2 设备单次执行 runbook（v_480 切片，待 lead 放行）

- 放行前 gate：kc-guard2 登记完成（task-95；`exactconv_int8.elf` §9.37、`int8_kernels.elf` §9.39 provenance），
  本机复核 guard strict PASS（errors=0 warnings=0 waived=3411，证据见 2026-12-22 15:51 运行）；本地 `--local-only` PASS；
  lead 明确批准窗口。**当前尚未真机运行**。
- 命令（本地复核 + 真机单次；`--device` 仅 lead 放行后执行）：
  ```bash
  cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
  tools/mlvenv/bin/python tools/test_xmnpu_int8_slice.py --local-only
  tools/mlvenv/bin/python tools/test_xmnpu_int8_slice.py --device
  ```
- bundle（默认 `/tmp/kc_conv2_int8/v480_bundle`）：
  - `plan.xkg` 1137 B，sha256 `051755d3ccefd38a44619c3011c183afa7b4842ae66bf205713cb64ebd91df60`；
  - `exactconv_int8.elf` 325,192 B sha256 `bf2b16917ba24db4814c28afa5ed1d5555d93a7d0195e4429817f1f050b1bac1`；
  - `int8_kernels.elf` 5,768 B sha256 `1e69227d7b402b272fd4f4a1399737826e2b71edcb22f86e8b64ac3718ec3e71`；
  - 输入 `x_in.bin` 401,408 B、`w_b.bin` 200,704 B、`bias_p.bin` 802,816 B、`r32_p.bin` 802,816 B；
  - 期望输出 `golden_y_u8.bin` 200,704 B，sha256
    `76572381cd9442704d6ef24cfe772186c5a4f2404a89908230ea93093eb786a6`（设备输出 `out_y_u8.bin` 需逐字节相等）。
- 脚本行为：推 runner 与 bundle 到 `/data/local/tmp/fsr4_npu/xmnpu/int8slice/`；`su -c` 在
  `/data/local/tmp/fsr4_npu/.devlock` 上 `flock -x 0`，`timeout 20 ../xmnpu_kgraph_run --plan plan.xkg
  --elf-dir .. --in-file x_in:x_in.bin ... --out-file y_u8:out_y_u8.bin`；前后 health 检查 root/boot_id/uptime；
  拉回并对比 golden（期望 ndiff=0）。异常（超时/非零 rc/健康检查失败/输出不等）立即停并上报 lead/kc-ir/kc-guard2。

## 9. int8 执行路径设计与后续切片（kc-conv2，2026-12-22 15:52）

### 9.1 Exact-First 路线总则

对每个非 f32 int8 算子，用 f64 golden 定义精确语义，再分解为已验证原语：
1. `exactconv`（u8×s8→f32 partial，EO ELF；Stage-1 对拍通过）；
2. `Int8MergeS32Kernel`（int32 加法 mod 2^32 wrap；`i32_wrap` 单测通过）；
3. `Int8DdRequantU8Kernel` / DD 配方（f32 精确模拟；两模型 8,667,112+1,950,200 元素 0 mismatch）。
新线性/求和算子优先走 `整数精确 + DD 重定量`；输入域小的（QAdd 全 65,536 对、QGAP 全 12,496 个整数和）
直接穷举证明与 golden 全等。`quant_u8_f32` 的 f32 除法必须用 DD 修正配方（见 9.2），不得用 `x*inv` 近似。

### 9.2 各算子配方与实测（离线，物理 buffer/golden）

- **QLinearAdd（u8/u8 per-tensor）**：语义 `round(clip(((a-azp)*asc + (b-bzp)*bsc)/csc + czp))`（f64 参考）。
  DD 配方（两个整数 u8 输入减去 zp → int32 加权？或先 DD 化整数/scale）对 mobile 11 层 + shuffle 1 层、
  **全部 65,536 个 (a,b) 对穷举 0 mismatch**（12×65,536=786,432 全过）。纯 f32 在实际数据上 rint 后也 0，
  但除法/舍入不安全。实现选项：新 hand kernel（1 节点）或 `elem_affine`+DD 组合（多节点）。
- **QGAP（u8，per-tensor，NHWC 物理 [1,7,7,1280]→[1,1280]）**：参考 f64 `(S*xs/49)/ys+yzp`，
  `S=Σ(x-xzp)`（mobile xzp=0）。DD 配方 `two_prod(S,xs) * (1/49 DD) * (1/ys DD) + yzp` 对
  **全部 S=0..12495 穷举 0 mismatch**（1,280 输出层实际数据也 0）；注意 S*xs 恰好、1/49 与 1/ys 用双项表示。
  需新 kernel（或 49 次 u8 归约 + DD），无法用单 r32 exactconv 精确表达（golden 有 f32 1/49 舍入）。
- **QLinearMatMul（u8×i8 → u8）**：mobile K=1280 OC=1000（per-channel ws，r32 per-OC [0.00014548…]），
  shuffle K=1024 OC=1000（ws scalar 0.31670764，r32 0.00177091），xzp=wzp=0。整数 `C=Σ x*w` 精确（int32 不溢出）；
  `C*factor` 在 numpy 参考中提升为 float64，故 exact64 与 golden **0 mismatch**；DD 重定量两模型 **0 mismatch**。
  分解：OC 分块 `[512,256,128,64,32,8]`（R=512/OC），C 分块由 `R*C≤8192`、`C*OC≤8192`、
  `C*255*127<2^24` 得：OC512→C16（R1）、OC256→C32（R2）、OC128→C64（R4）、OC64→C128（R8）、
  OC32→C256（R16）、OC8→C128（R64，A 窗口 8192）。exactconv 节点数 mobile 165（80+40+20+10+5+10）/
  shuffle 132（64+32+16+8+4+8），merge mobile 159 / shuffle 126，DD 各 6 → 核心 330 / 264 节点。
  **6 个 (C,OC) spec 已全在现有 37-spec `exactconv_int8.elf` 中**（c16_o512/c32_o256/c64_o128/c128_o64/c256_o32/c128_o8），
  无需新 exactconv ELF。额外开销：A 每块需补 R 行（row0 有效、其余零，n_pix=R，n_blocks=1）：需 zero+copy2d
  （每 exactconv 约 +2 节点，合计 ~+330/+264）或共享 A-pad 优化；输出 6 个 DD u8 片段按 OC 偏移拼接（copy2d 6 节点）；
  B 每块一行权重（replicated=1 行，≤8192B）。估算 mobile ~700 节点、shuffle ~550 节点（plan 数十 KB，远小于
  11380 节点风险）；**无新 kernel、无新 ELF**。风险：A 零行初始化/拷贝配方与 B/C 描述符需离线 walk 验证，
  输出拼接需按每片段有效行（row0）抽取。
- **quant_u8_f32 / dequant_u8_f32**：两模型 QDQ 均 **per-tensor scalar scale（float32）+ scalar zp**（mobile：3 节点
  =1 quant +2 dequant；shuffle：52=18 quant+34 dequant）。dequant `(x-zp)*scale` 朴素 f32 在全部实际输出
  **0 mismatch**（可复用现有 `elem`/`elem_affine`：a=scale, b=-zp*scale）。quant 参考为 numpy f32 除法
  `x/scale`：`x*f32(1/scale)` 原始值有差异（mobile 输入层 52,778/150,528 等），当前数据 rint 后 0，
  但不可作保证；DD 除法修正配方（q0=f32(x*invh)；two_prod(q0,sc) 取残差 r；q1=DD_mul(r,ih,il)；q=f32(q0+q1)；
  再做一次 refinement）在 1,120,576 模型实际值 + 200k random 上 **0 mismatch**。实现需新 kernel 或在
  `elem` 机制上加 DD 变体（~25 f32 ops）。
- **shuffle reduce_mean_f32**（输入 v_610 [1,7,7,1024] f32 → [1,1024]）：golden 为 `np.mean(float32)`，
  实测顺序 f32 累加（h,w 序）/49 与实际数据及 random 各 0 mismatch；而 f64 均值转 f32 有 114/1024 mismatch
  → 必须按 f32 顺序和实现；可用 48 个 f32 加法（现有 elem 或 tile 加法）+ 1 次乘 `f32(1/49)`，~49 节点/层。
- **maxpool_u8**（[1,112,112,24]→[1,56,56,24]，3x3 pad1 stride2）：纯整数 max，需布局/索引（GC 无现成
  maxpool op）；可 padding 后逐 tap max（9 个 u8 max 节点 + 布局复制），或新 gather/kernel。
- **布局子图**：shuffle 有 16 concat（channel 轴 NHWC）、13 split、16 transpose（perm [0,2,1,3,4]）、
  32 reshape；concat/split 沿最后通道轴需行级 strided copy（现有 copy2d 支持行/通道切分），transpose/reshape
  可用 copy2d 或视图别名；预计 ~100–200 个 copy2d/布局节点，具体由离线模拟统计。
- **QConv（Stage-1 全链路）**：Exact-First 分解已离线 0 mismatch（mobile 52 层 6,678,112 元素；shuffle 56 层
  1,950,200 元素；输出 sha 与 golden 相同）；全模型库存见 §6.3（copy2d 109,645/36,189 需后续合并优化）。

### 9.3 最小单层切片顺序（建议）

1. **v_480 QConv 切片（已 ready）**：3 节点（exactconv→merge→dd），plan 1137 B，guard strict PASS，
   本地 0 mismatch；等 lead 放行单次真机（§7.2）。
2. **Mobile QLinearMatMul 切片（最后层 v_472→v_output）**：复用现有 exactconv ELF，~700 节点，
   先离线构建 A-padding/copy2d 配方并核对 exact64/DD step 0 mismatch；验证 copy2d 零行初始化与
   输出拼接语义，无需新 kernel；可作为"多节点复用现有原语"的第二里程碑。
3. **Mobile QGAP**：单层（[7,7,1280] u8 → [1280] u8）DD 配方已穷举证明；建议新 hand kernel（1 节点，
   需 guard 模板/provenance/lead 批准），或先离线用现有 u8 算子拼 49 项归约+DD（节点多但无新 ELF）。
4. **QDQ（quant/dequant）**：dequant 用现有 elem_affine（配置 per-tensor scale/zp，需验证 scale 参数
   走运行时/常量）；quant 用 DD 除法新 kernel（或离线验证用 49? 不适用，需新 kernel）。
5. **QAdd 单层**（mobile v_339 等）：DD 穷举全过，1 节点新 kernel 或既有 elem_affine+tile 组合；
   与 QGAP 类似需新 ELF 登记。
6. **shuffle 布局 + reduce_mean + maxpool** 子图：copy2d 布局 + 49 节点 reduce_mean + maxpool 分解；
   完成后再拼整模型。

### 9.4 风险 / 待确认

- QMM A-padding：`zero` op 与 copy2d 跨行/跨字节配方在 EO/GC 的精确符号（本原型暂未构建节点）；
  exactconv 单相位单 block（n_blocks=1）的 A 描述符 p1/p2/p3 需在离线 walk 中验证（R 行×C 通道）。
- QMM 权重 B：每块 `C*OC` 行（≤8192B）replicated=1，总权重按块摊开仍约等于原权重（无重复），
  但每块由 `pack_b` 填充；需核对 EO 约束（w_scale=1.0、phases=1 base0 bias=False）。
- broadcast TMA（P1 pitch=0）仍未真机验证；当前所有切片用 replicated。
- 新 hand kernel（QAdd/QGAP/quant/maxpool）需 guard 模板合同、SHA 登记与 lead 批准；DD 除法/加法
  在硬件上的 f32 舍入（RNE、FMA 行为）需按 v480 的首个真机结果和后续单节点探针确认。
- 未修改生产 GC/lowering/guard 文件；除 `tools/xmnpu_int8_*`、`tools/test_xmnpu_int8_*` 与 notes 外无共享写入。

## 7.3 真机单次结果（v_480，2026-12-22 15:59）

- 前置：guard 修复（`TMA_LOOP_V2A_PLAN_SHA256` NameError 由 kc-guard2 15:58 修复）后 preflight 复核：
  `tools/mlvenv/bin/python tools/xmnpu_preflight.py /tmp/kc_conv2_int8/v480_bundle/plan.xkg
  --allow-waiver --template-policy --elf-root /tmp/kc_conv2_int8/v480_bundle`
  → **PASS strict=True errors=0 unwaived_warnings=0 waived=3411**（ELF waived 3389 + 22），
  plan sha `051755d3…`、`exactconv_int8.elf` `bf2b1691…`、`int8_kernels.elf` `1e69227d…`。
- 执行（单次，未重试）：`tools/mlvenv/bin/python tools/test_xmnpu_int8_slice.py --device`；
  **脚本 rc=0，设备 runner rc=0**，无 timeout（timeout=20、flock `.devlock`、单次）。
  runner 日志：3 个节点全部 `mida* -> 0`（`n0_exactconv`→`n1_merge`→`n2_dd`），
  `midaGraphInstantiate -> 0 (0.821 ms)`；无 fault/abort。
- 输出对比：got 200,704 B / exp 200,704 B，**ndiff=0**，
  sha256 `76572381cd9442704d6ef24cfe772186c5a4f2404a89908230ea93093eb786a6`（== golden == manifest）。
- 健康检查：before `uid=0(root)`、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、uptime `389327.01`；
  after `uid=0(root)`、同 boot_id、uptime `389327.54` → 无重启/无 root 丢失。
- 证据路径：`/tmp/kc_conv2_int8/v480_device_evidence_20261222_155920/`
  （`out_y_u8.bin`、`golden_y_u8.bin`、`plan.xkg`、`manifest.json`、`preflight.json`、`device_run.log`）。
- 结论：Exact-First 切片链（`ExactConv_u8_ws8_p1_c32_o16_f32Kernel` → `Int8MergeS32Kernel` →
  `Int8DdRequantU8Kernel`）在真机上逐位正确；DD requant 的首个真机验证通过（mobile v_480 层 200,704 输出）。

## 10. QLinearAdd / QGAP / QDQ 离线 Exact-First 验证（kc-conv2，2026-12-22 16:15）

### 10.1 QLinearAdd 语义基准与误差来源

- 12 个 `qlinear_add_u8` 节点（mobile 11 个、shuffle 1 个）；均为 scalar 三 scale（a/b/c）、scalar
  zero point，且每层三 scale 两两不等 → 整数域直接加 `clip(a+b-azp-bzp+czp)` 语义无效：
  实际激活上 mismatch **193,952 / 218,384**（约 88.8%）。
- 语义参考：`r = round(clip(((a-azp)*asc + (b-bzp)*bsc)/csc + czp, 0, 255))`，全程 float64
  （`xmnpu_onnx_int8._exec_node` 口径）。当前 golden 文件由 ONNX 1.24 `ReferenceEvaluator`
  生成（opset19 + canonical QLinearAdd/QGAP），与本 f64 参考在实际数据上 **12/12 逐字节一致**
  （`models/README.md` 记录旧 ORT golden 与当前 golden 有 915/1000、774/1000 级差异）。
- 全 65,536 个 (a,b) 对穷举（每层 65536，合 786,432）：
  - naive f32 中间（各乘法/加法/除法 f32）mismatch 合计 **6**（v_339=1、v_356=2、v_417=2、v_426=1）；
    实际激活数据上恰好 0 / 218,384 mismatch。
  - **ORT 1.32 CPU QLinearAdd 探针**（com.microsoft 节点、12 节点图、输入 65536 对）：
    vs f64 参考 mismatch **3**（v_356=2、v_417=1）；vs naive f32-mid mismatch **3**
    （v_339=1、v_417=1、v_426=1）。结论：ORT CPU 也不是 f64 参考逐位一致，不能作为
    Exact-First 的目标语义；本项目目标仍为 f64 参考 / ReferenceEvaluator golden。
  - **指令级 f32 DD 配方**（two_prod/two_sum Dekker、split=4097、csc 2 项倒数 ih/il、
    2^23*1.5 magic RNE、f32 clamp）在全 786,432 对上 **0 mismatch**。
- 常量/形状：各层元素数 mobile 217,384 + shuffle 1,000 = 218,384；各层 asc/bsc/csc 与 zp
  见 `/tmp/kc_conv2_int8/qadd_survey_ort.json`（JSON 含每层 workload/exhaustive）与
  `tools/xmnpu_int8_qadd.py --json`。

### 10.2 QLinearAdd 最小切片分解（Exact-First）

- 新增原语：1 个 512-lane DD 融合 kernel `QAddDdU8Kernel`（f32 DD：a/b 去 zp + scale、
  相加、除 csc（2 项倒数 DD）、加 czp、magic RNE、f32 clip、s32 转换并写 u8；遵循
  ABI slots 6=czp/7=azp、8=bzp 与常量行规约），需要 guard 模板/provenance 与 lead 放行，
  本阶段不落盘生产。
- 每层：1 kernel 节点；n 非 512 倍数时（mobile 11 层中 8 层、shuffle 1 层）A/B 零初始化
  buffer 可省 zero 节点：`zero_init=True` 时 2 个输入 copy2d 补齐 + 1 个输出 copy2d 裁剪
  （共 3 节点），否则零填充+copyd 共 5 节点。
  节点合计：mobile **51**（zero_init 35）、shuffle **6**（zero_init 4），两模型共 **57**（39）。
- 常量 8 行×512 f32（asc,bsc,csc,czp,azp,bzp,ih,il）：replicated（每 block 一份）mobile
  **7,012,352 B**、shuffle 32,768 B；broadcast 模式各层 16,384 B，共 **180,224 B /
  16,384 B**（TMA P1 pitch=0 仍待真机验证）。
- 风险：DD 除法的 f32 舍入路径、magic RNE 对硬件 f32 舍入的依赖、复制常量带内存开销
  （replicated 约 7 MB）；可先做单层最小切片（推荐 mobile v_339，n=75,264 恰为 147×512，
  无尾块）真机验证再推广。

### 10.3 QGAP / QDQ / Shuffle / QMM 方案清单（§9 细化状态）

- **QGAP**（mobile 1 节点，[7,7,1280] u8 → [1280] u8）：已离线穷举验证 DD 配方（此前
  `sim_qgap.py` 记录，实际数据与 xzp 全扫描 0 mismatch）；方案为新 hand kernel 1 节点
  （双 TMA 常数行 + 49 行求和的 DD 融合），需 guard/provenance。
- **QDQ**（mobile 3 节点：1 quant + 2 dequant；shuffle 52 节点：18 quant + 34 dequant）：
  per-tensor scalar scale/zp；dequant 可用现有 elem_affine（配置 per-tensor），quant
  用 DD 倒数/除法 recipe（已验证 0 mismatch），或复用 v480 式 DD 融合 kernel 模板。
- **Shuffle 布局 + reduce_mean + maxpool + concat/transpose/split**：按 §9 子图方案
  （copy2d 处理 NHWC/NC 布局、49 节点 reduce_mean 或扩展 DD reduce、maxpool 分解）。
- **QMM**（mobile K=1280、OC=1000 per-OC ratio；shuffle K=1024、OC=1000 scalar ratio）：
  ExactConv 分块方案已验证离线 0 mismatch，节点估计 mobile 330（165+159+6）、
  shuffle 264（132+126+6）；权重 B 常量与广播/复制约束见 §9。
- 测试探针：`tools/xmnpu_int8_qadd.py` 与 `tools/test_xmnpu_int8_qadd.py`（6 tests PASS，
  `/tmp/kc_conv2_int8/qadd_survey_ort.json`）；其余算子离线原型/测试按 §9 逐项推进，
  真机验证均需 lead 批准新窗口。

## 11. 非 QConv 算子离线调研与最小切片方案（2026-12-22 16:50，task-89 ①②）

本节对应 lead 指令"继续 QGAP/QDQ 最小原型 + Shuffle/QMM 工作量/方案整理（离线，不触设备）"。
所有数字由 `tools/xmnpu_int8_survey.py` 在真实 golden/IR 上算出，并由
`tools/test_xmnpu_int8_survey.py`（8 tests PASS）锁定；完整 JSON 在
`/tmp/kc_conv2_int8/survey_all.json`；未修改生产 GC/语义 IR，不涉及设备。

### 11.1 QGAP（mobile `v_464_quantized`：`[1,1280,1,1]` u8，全局平均池化 7x7）

- 语义：`y = round_even( (mean_sp((x-xzp)*xs)) / ys + yzp )`，f64 参考；实测 golden 与
  `xmnpu_onnx_int8` 参考 0 mismatch（1280 元素）。
- 参数：`xs=0.0235294122248888`、`xzp=0`、`ys=0.019110053777694702`、`yzp=0`；
  S 轴全扫描 12,496 个可能 σ 值穷举 DD 与 f32 配方均 0 mismatch（该层 f32 恰好足够，
  但约一半容差情形仍未覆盖，若推广到其它参数/通道数需 DD）。
- 方案：单 hand kernel（每 block 读 49 行 TMA 常数行 + 逐行累加 + DD 除/加 yzp + magic
  RNE + u8 写回；尾部 C=1280 需 3 个 512-lane block）；节点估计：1 kernel + 3 个 trim
  copy2d = **4 节点**；常量行 4 行（xs,xzp,ys,yzp）replicated 24,576 B / broadcast
  8,192 B（P1 pitch=0 广播待真机验证）；需 guard/provenance 与 lead 放行。

### 11.2 QDQ（QuantizeLinear / DequantizeLinear，f32↔u8）

- 规模：quant **19** 节点（mobile 1 + shuffle 18）、1,120,576 元素；dequant **36**
  节点（mobile 2 + shuffle 34）、933,392 元素；全为 per-tensor scalar scale/zp。
- quant 语义：`y = clamp(rint(x / scale), 0, 255)`（x 在 f32 输入为 f32；scale f32）。
  结果：ref 0 mismatch；naive 倒数乘法 raw mismatch 189,246、rint 后 0；
  DD raw/rint 0；ddround（DD 除法 + 残差最小化 RNE）raw/rint 0。
  说明：f32 除法 vs 乘倒数会有大量 raw 1-ULP 级中间残差，但本数据集 rint 后恰好 0
  mismatch；**exact-first 仍采用 DD 除法**（`dd_div_round`），不依赖幸运的 rint 掩蔽。
  新 kernel 节点 35（19 kernel + 16 尾块 trim）。
- dequant：`y = (x - zp) * scale`（f32 输出）；ref 0 mismatch；与后级融合的 f32
  recipe（例如先 x*scale + (-zp*scale) 单次 fma）mismatch **1,761** —— 不能融合，
  逐位实现需按 (x-zp)*scale 两操作；现有 elem_affine 每节点 2 个 op（sub+mul），
  36 节点共 op_nodes=72（或 1 个新 hand kernel/dquant：1 kernel + trim = 36 节点级）。
  结论：dequant 保持独立节点或专用 hand kernel，禁止与 conv/elem 融合改写顺序。

### 11.3 QMM（QLinearMatMul：mobile K=1280、shuffle K=1024，OC=1000）

- 语义：`C = i32_matmul(x_u8-xzp, w_i8-wzp)`；`R = f64(C) * f64(r32) + yzp`
  （r32 = f32(xs*ws/ys)），RNE clip 到 u8/i8。两模型 ref/exact64 与 golden 均 0 mismatch。
- 参数：mobile per-OC ws（1000 个，r32 首 3 值 0.000145483、0.000184863、0.000185434），
  yzp=76；shuffle scalar ws（r32=0.0017709074），yzp=49；xzp=wzp=0 两者。
- ExactConv 分块（EO 约束：OC∈{8,16,32,64,128,256,512} 且整除 512；C≤1024；
  B row ≤8192B → c*oc≤8192；A window ≤8192B；c*255*127<2^24 保证 int32 精确）：
  两模型均用 6 个 OC 块方案：OC512→c16/R1、OC256→c32/R2、OC128→c64/R4、
  OC64→c128/R8、OC32→c256/R16、OC8→c128/R64（A_win≤8192、B_win≤8192 全满足）。
- 节点估计（exactconv + A_zero/copy + merge + dd + trim）：
  mobile **672**（exact 165、A zero+copy 330、merge 165、dd 6、trim 6），
  shuffle **540**（132、264、132、6、6）；权重 i8 常量 1,280,000 / 1,024,000 B，
  r32 常量 12,288 B，A buffer 121,600 / 97,280 B。合并用 1 个 merge kernel/块 + DD
  requant（每 512 元素 1 block）已验证 bitwise；正式落地前仍需新 hand kernel 的
  guard/provenance 与 lead 放行（属新原语，暂不入生产）。
  **merge 计数修正（17:03）**：现有 `Int8MergeS32Kernel` 语义是
  `s32 = s32_rne(f32(A)) + s32(B)`（A=f32 partial，B=s32），QMM 没有 bias 输入，
  因此每个 OC 块需要 `nk` 次 merge（首个 `partial_0 + 零 s32 缓冲` 完成 f32→s32，
  其余逐个累加），不是 159/126 的 `nk-1`。原估计 666/534 不含零基那 6 个节点；
  修正为 **672/540**（切片独立运行时 A/B 用预固化的 input 文件，见 §11.8）。

### 11.4 Shuffle 布局子图（ShuffleNetV2，13 块）

- 结构：`concat_f32 → reshape_f32 → transpose_f32(perm=[0,2,1,3,4]) → reshape_f32
  → (quant) → split_f32`；13 块形状：B=58/28×28 共 3 块、B=116/14×14 共 7 块、
  B=232/7×7 共 3 块（全部分块，非 16 块——此前估计有误）。
- copy2d 配方（对 f32 物理 NHWC 缓冲）：concat 2 nodes（两输入各 1，copy=B、
  rows=H*W、src_row=B、dst_row=2B）→ interleave 2B nodes（每个 b 两条 copy=1 elem、
  rows=H*W、src_row=dst_row=2B，偶/奇通道交错）→ split 2 nodes（各 B 通道切片）=
  **2B+4** 节点/块。总 **3,416 copy2d 节点**，逐元素对比 reshape2 输出 golden 物理
  缓冲 **0 mismatch**（注意 split 的输出来自 quant 后的 `*_quantized`，不能直接与 f32
  布局输出比较；本验证用 quant 前的 reshape2 缓冲）。
- 风险：3416 个 copy2d 节点数量大、级联多；若 P2 TileIR 或专用 shuffle kernel
  （读入 NHWC 按 2B 交错写出）可用则节点数可降至 1/块；在 P1/Exact-First 阶段先按
  copy2d 配方估算，真机前需评估节点上限/拆分策略。

### 11.5 ReduceMean（shuffle v_611：`[1,1024,7,7]` f32 → axes [2,3] → `[1,1024]` f32）

- 语义：49 个 f32 求平均（golden = ONNX 参考 np.mean f32）。实测：
  `np.mean` 0 mismatch；顺序 f32 求和后 `/49` 0 mismatch；`* (1/49)` **64** mismatch；
  f64 累加再 cast **114** mismatch。结论：必须 f32 累加并按元素除以 49（或 np.mean
  的等价顺序），不能乘倒数、不能 f64 中间结果；49 非 4 倍数（无向量整除便利）。
- 方案：现有 CPU/op 路线需 98 copy2d（每 plane 2 段）+ 48 f32 add +1 final div（现有
  op 或 1 个 hand kernel）= **147 现有节点 +1 新 kernel**；或 1 个 DD/f32 reduce
  hand kernel（每 block 读 1 plane 49 元素，串行 f32 add + f32 除法）→ 低节点数但需
  新原语与 guard。先做后者的局部原型与 bitwise 验证前，保持方案估算。

### 11.6 MaxPool u8（shuffle v_342_quantized：3x3 pad1 stride2，24ch 112→56）

- 语义：u8 max，ONNX 零 padding 对 u8 合法（0 为最小）；配方（f32/u8 通用按行最大）
  0 mismatch / 75,264 元素。
- 节点估计：CAS gather(9 taps)+max(8)=**17** 现有节点（或 1 个新 hand kernel）；
  pad-route 短评 690 节点（大 pad buffer 4 行×112×24 分段 copy2d），不可取；推荐
  gather 或 hand kernel，真机前本地验证 gather K=9≤64 合法。

### 11.7 朴素节点合计与结论

- 非 QConv 节点合计（不含新 hand kernel 省掉的路径）：QGAP 4 + QDQ 107（quant kernel
  35 + dequant 72）+ QMM 1212（672+540，含零基 merge 修正）+ Shuffle copy2d 3416 +
  ReduceMean 147 + MaxPool 17 = **4,903 节点**（naive）；dominant 是 shuffle 布局 3,416。
- 可行性：六个算子都已有 bitwise 0-mismatch 的离线语义原语/分解；不新增内核即可组装
  大部分（除 QGAP、DD quant、merge、dd requant 这四个需 hand kernel 或批量 DD 原语）。
  下游建议：先 QGAP/QDQ(QDQ 复用 v480 的 DD 模板) 最小原型，QMM 现有 exactconv 已
  接近可落地，Shuffle 评估专用 kernel 换取节点数，ReduceMean/MaxPool 可后置。
- 约束：所有 TMA broadcast 常量（P1 pitch=0）未真机验证；新 hand kernel 需
  kc-guard2 provenance/模板合同与 lead 放行；修改生产 GC/语义前端需等 kc-ir 解冻并
  报 lead；本文件所有内容为离线（无设备操作）。

### 11.8 QMM 最小切片原型（离线，17:03）

- `tools/xmnpu_int8_qmm.py`（新文件）：仅用既有计划中的 ELF
  (`exactconv_int8.elf` + `int8_kernels.elf`)，为两模型最终 QLinearMatMul 构造
  完整 plan 文本 + 输入文件，并用 EO.reference_exact + Int8MergeS32Kernel/
  Int8DdRequantU8Kernel 指令级模拟端到端对拍；不触设备、不改 GC。
- 切片节点数（A/B/r32 预固化为 input 文件，不需要 A zero/copy；trim copy2d 暂留宿主
  侧拼接）：mobile **336** = exact 165 + merge 165 + dd 6；shuffle **270** =
  exact 132 + merge 132 + dd 6。plan 中：mobile 673 bufs/337 input files/335 edges/
  1,345 lines，输入 1,415,936 B；shuffle 541 bufs/271 files/269 edges/1,081 lines，
  输入 1,135,616 B。
- 结果：mobile `gold_bad=0`、`exact64_bad=0`、`sim_total_bad=0`、`sim_dd_bad=0`，
  输出 1000B sha256 `eb617ca1ff1e435f2e2870d36e5e8300fe343481427a1b1adb00c64004a99265`
  == golden；shuffle 全 0，输出 sha256
  `e0eb13850967f80f2e0610325ad6bf14d690a7d2bc2be2a665043d36a46798d7` == golden。
- 每个 OC 块 R*oc=512 恰为 1 个 block（dispatch=1），A 窗口 = R*c、B 行 = c*oc
  均 ≤8192；n_pix 通过补齐到 R 行（行 0 为真实向量，其余 0）满足 EO n_pix%R==0。
  merge 链：`merge_0(p0, z_s32) -> tot0`，`merge_j(pj, tot_{j-1}) -> tot_j`，
  最后 dd 读 tot 与 r32（r32 按像素行重复 R 份）。全部 6 块输出在宿主编排实际
  row0 后逐字节等于 golden（0/1000 mismatch）。
- 切片原型验证了 exactconv+merge+dd 三段链路对 GEMM（n_pix=1 补齐）的可用性；
  设备前还需：trim copy2d 节点入 plan（或 GC 输出切片）、TMA arg/plan 静态校验、
  guard/provenance 登记、lead 真机窗口批准。broadcast 常量未用（replicated）。

### 11.9 QGAP 最小切片原型（离线，2026-12-22 17:31）

- `tools/xmnpu_int8_qgap.py` + `tools/test_xmnpu_int8_qgap.py`（5/5 PASS）：
  mobile QGAP（C=1280, 空间 49）映射为 4 节点：
  1) exactconv `ExactConv_u8_ws8_p1_c98_o8_f32Kernel`：A[c,0:49]=x、A[c,49:98]=xzp
     （Ck=98），B=前 49 行 +1 / 后 49 行 -1（s8），C=1280, OC=8, R=64, n_blocks=20，
     p_f32 (1280,8) 恰为整数 S[c]=Σ(x-xzp)（pc_bad=0）；
  2) `Int8MergeS32Kernel`：f32 partial → s32（t_s32）；
  3) `Int8DdRequantU8Kernel`：r32=f32(xs/(49*ys))=0.02512772 标量，yzp=0，
     输出 8 份重复 u8（dup_inconsistent=0）；
  4) copy2d trim 每第 8 字节（rows=1280, copy=1, src_row=8, dst_row=1）→ y_out。
  结果：gold_bad/pc_bad/tot_bad/r0_bad/dup_inconsistent 全 0；y_out sha256
  `454a9f21165ae366c327fbd4c9f58427978111661ca6f91c9372dc6dcd2fcfe8` == golden；
  spec C=1280,Ck=98,OC=8,R=64,n_blocks=20；bytes_in=182,080、const_bw=15,680、
  const_r32=40,960、zero=40,960。无新内核；TMA 常量 replicated。

**参数组合精确性（kc-ir 17:56 独立穷举复核）**：对该节点参数
（xs=0.0235294122248888, ys=0.019110053777694702, xzp=0, yzp=0, N=49），
`rint(S*f32(xs/(N*ys))+yzp)` 对全部 S∈[0,12495]（12,496 个）与 f64 golden
**0 mismatch**（到最近半整数的最小距离 2.18e-5），因此**该节点对任意 u8 输入
都是逐位精确的**（强于实际数据 0）。但**仅对该参数组合成立**：换 N/xzp/scale
后不能保证，生产 QGAP 必须（a）编译期限定该参数组合/穷举检查，或（b）改为
§11.1 的完整 DD 路径（xs 两项、1/N、1/ys + DD 加 yzp）。4 节点结构与
trim rows=1280≤65535 已复核安全。

**quant 路径语义风险（lead 17:45 要求标注）**：QGAP 切片本身走 exactconv+DD，
无近似；但其后 QDQ quant 的 2 项倒数乘路线在实际模型 1,120,576 元素上 0 mismatch，
构造 near-half 值 9.5M 中 53,564（~0.56%）翻转，真实节点参数上已有反例（§12.3）。
lead 17:45 决策：quant 交付仍用 `elem_affine(2 项倒数)+quant_u8` 路线并明确标注
tie 风险；DD 除法作为严格模式后置/可选项，不进本轮交付。17:58 裁决口径见 §12.3。

## 12. QDQ 切片原型（离线，2026-12-22 17:43，kc-conv2）

> **状态（lead 17:58 裁决）**：dequant 两步方案为严格 bitwise；**quant 的 2 项倒数
> 近似仅作离线原型，不得计入验收 PASS，不得称逐位一致**。生产口径采用 **(b) 严格
> DD 除法**（新 DD quant 内核已离线实现并验证，见 §12.4；是否入本轮交付待 lead 定）。
> 下述 0 mismatch 仅为真实模型分布内数据，
> 并非任意输入保证；反例与裁决见 §12.3。

### 12.1 设计（不新增手写内核，复用现有 ELF + 动态 Elem ELF）

- `tools/xmnpu_int8_qdq.py`：覆盖 MobileNetV2 int8（1 quant + 2 dequant）与
  ShuffleNetV2 int8（18 quant + 34 dequant）全部 **19 quant + 36 dequant** 节点。
  输入/输出按**物理字节序**（与 golden env 相同）直接逐元素处理：所有 QDQ 节点
  输入/输出物理 shape 相同（quant NHWC/NC 一致，dequant 一致），无需 layout 变换。
- quant（每节点 2 个 core node）：
  1) `elem_affine_f32`（动态 Elem ELF）：`ka=f32(1/scale)`, `kb=f32(1/scale-ka)`,
     `bias=zp`, `lo=0`, `hi=255`，A/B 都读同一 x f32 缓冲；kernel 语义
     `y=f32(f32(f32(x*ka)+f32(x*kb))+zp)` 再 clamp f32 [0,255]；
  2) `quant_u8`（`quant.elf`，GC 既有 length 节点约定：
     `arg=ptr:out arg=ptr:in arg=u64:N`，无 extra，runner 默认 block=128/dispatch=1，
     输出 1B@4i 稀疏缓冲 init=zero）：f32 clamp→`756/0c` RNE→u8 store。
  - 尾部补 0 到 512 倍数 N（R=N/512），x 输入文件补零；输出稀疏缓冲 4N B，
    宿主取每 4 字节第 0 字节并裁剪前 n 字节对拍 golden。
- dequant（每节点 2~3 个 core node）：
  1) `dense_u8_f32`（`dense_cvt.elf`，GC 既有节点：3 TMA fmt 1/1/3 + 3 u32=0，
     B=dummy zero_u8，extra block=512 dispatch=R shared=0x20000）；
  2) `zp != 0` 时先 `elem_affine_f32`：`ka=1, kb=0, bias=-zp, lo=-inf, hi=inf`，
     得到精确 `f32(x - zp)`（t1=x，t2=0，s=f32(x+0)=x，s=f32(s-zp)）；
     只有 mobile v_output(zp=75) 与 shuffle v_output(zp=54) 两个节点需要；
  3) `elem_affine_f32`：`ka=scale, kb=0, bias=0, lo=-inf, hi=inf`，
     即 `f32(f32(x-zp)*scale)`。
  - 融合单步 `f32(x*scale) + f32(-zp*scale)` 在 v_output 上失败（869/1000、
    892/1000 mismatch），因此必须两步。
- 动态 Elem ELF：41 个唯一常量配置（19 个 quant 配置 + 2 个 sub + 36 个 mul）
  由 `xmnpu_kernels_elem.build_elf_bytes` 生成 →
  `elem_f672a4ca.elf`（68,264 B，sha256
  `a841517ca4c98f2d6a9cfb11cf2d51e8818fd3f25894d925e2e7f75c71e13ea0`），
  文件名按 guard 动态约定 `elem_<md5(sorted kernel names)[:8]>.elf`；已本地用
  `xmnpu_guard.elem_builder_provenance` 验证通过（dynamic, 41 kernels, byte-exact replay）。
- 二进制复用清单：`quant.elf`(quant_u8)、`dense_cvt.elf`(DenseU8ToF32Kernel)、
  动态 Elem ELF（均为既有 builder，无新手写汇编）。

### 12.2 离线结果（与 ONNX ReferenceEvaluator golden 逐字节比较）

- dequant 36 节点/933,392 元素：**0 mismatch**（严格两步方案，可计入验证证据）；
  quant 19 节点/1,120,576 元素：当前实际模型输入 0 mismatch，但实现是 2 项倒数
  **近似、非严格逐位一致**（见 §12.3），**不得计入验收 PASS**。`total_bad=0`，
  每节点 `out_sha == gold_sha`（仅表示该模型数据上一致）。
- 切片聚合 plan：112 core nodes（quant 38 + dequant 74：36 dense + 36 mul + 2 sub）、
  168 bufs、55 input files（5,435,904 B）、57 edges、339 行。
  无 trim 节点（原型输出缓冲保留 512-tile 填充；宿主裁剪）——生产化需要追加
  trim copy2d：quant sparse→compact 每节点 `ceil(n/65535)` 个（27 个），dequant
  padded f32→compact 每节点 `ceil(n/65535)` 个（36 个，rows=n copy=1 f32 恒等拷贝），
  合计 **63 trim copy2d**，QDQ 全量节点估计 **175**（quant 65 = 38+27；dequant
  110 = 74+36）。（rows 是 TMA u16 字段，上限 65535，超过须按行分段 + subbuf 别名。）
- 关键节点：mobile input quant n=150528 N=150528 R=294 sha `51c86f9b…`（trim 3）；
  mobile v_627 dequant n=62720 N=62976 R=123（core 2，trim 1）；
  mobile v_output n=1000 N=1024 R=2，core 3（zp=75），sha
  `08e522ed27ab402a45e784de93eb0d515d2b072f178d450a16d1cc0511ae7981` == 模型输出 golden；
  shuffle v_361_quantized n=90944 N=91136 R=178 sha `ca62c9df…`（trim 2）；
  shuffle v_output sha `3f13694c3151b054165b1d4b6e9d5d16bc0b587cde527da511e5a58bdb180cdb`（core 3）。
- 测试：`tools/test_xmnpu_int8_qdq.py` 6/6 PASS（清单/关键 sha/动态 ELF provenance/
  plan 结构/数值 helper/trim 估计）。

### 12.3 语义风险与限制（必须如实记录）

- **结论：本原型 quant 是近似，不是严格逐位一致（对任意输入）**。
  2 项倒数乘（`x*ih + x*il`）+ 先加 zp 再 rint 是对 golden
  `rint(f32(x/scale)) + zp` 的近似：
  - 实际两模型全部 1,120,576 量化输入：**0 mismatch**；
  - 随机 fuzz（19 个 scale 共 7.6M 值，quotient 范围约 [-100,500]）：0 mismatch；
  - 构造的 near-half 边界值 `(k+0.5)*scale` fuzz：9.5M 中 53,564（~0.56%）在
    `rint` 后翻转；[-1,1] 小范围 9.5M 中 1 个。
- **kc-ir 17:56 评审给出的可观测反例（真实 19 个 quant 节点参数，本地已复核）**：
  * shuffle `v_409_quantized`：scale=0.02388361655175686, zp=0,
    x=0.035825423896312714；golden `f32(x/scale)=1.5 → RNE=2`，本原型 sim=1。
  * mobile `v_input_quantized`：scale=0.01865844801068306, zp=114,
    x=-0.5131072998046875；golden `f32(x/scale)=-27.499998 → rint=-27 + 114 = 87`，
    本原型 sim=86（近似值恰为 -27.5，RNE→-28）。
  * 加量化 zp 的节点注意：x 放大到 0.5 等小值时负侧翻转会被 clip 吃掉，正侧/中间值仍可见。
- **裁决（lead 17:58，kc-ir 转达并已写入 notes/xmnpu-int8-p1d-status.md 与
  notes/xmnpu-v1-acceptance.md §3.5）**：QDQ quant 生产口径采用 **(b) 严格 DD 除法**
  （新 DD quant 内核已离线实现，见 §12.4）；当前 (a) 两项倒数近似**仅离线原型、不得计入
  验收 PASS、不得称逐位一致**。新 DD quant 内核与 QAddDd 的
  two_prod/two_sum/2 项倒数/f32 RNE 路径共用模板，保持参考顺序
  `rint(f32(x/scale)) + zp` 再 clip（比先加 zp 再 rint 更贴近参考）；完成后需登记
  guard 并按真机流程验证。本原型保留 (a) 仅作离线近似与节点/字节预算参考。
- QDQ dequant 两步（dense_u8_f32 → zp!=0 时减 zp → 乘 scale）语义正确；kc-ir
  17:56 复核同意两步方案。
- 动态 Elem ELF（kc-ir 17:56 复核）：`elem_builder_provenance` ok=True（41 kernels、
  dynamic order、byte-exact replay、sha256 a841517c…）；guard 侧**无需逐文件
  SHA/CD 合同/pin 登记**（文件名 md5(sorted kernel names)[:8] 绑定，失败为 hard
  `ELF_ELEM_PROVENANCE_MISMATCH`；通过且 `--allow-waiver` 时降级 stock template
  policy；bundle preflight 默认 allow_waiver=True）。但**生产/bundle 仍需把 ELF
  提供给 bundle**：`materialize_elfs` 仅在 `compiled["elem_configs"]` 存在时经
  `GC.write_elem_elf` 生成动态 ELF，或 elf_dir 已有同名文件；当前原型是独立 plan+
  预构建 ELF，未走 GC compiled；生产化须将 41 configs 接入
  `compiled["elem_configs"]/elem_elf` 或 stage 进 bundle（artifact 清单按
  lead/kc-guard2 要求）。
- 动态 Elem ELF 是新增 ELF 工件（虽由既有 builder 生成且 guard 可验证）：真机前需
  放入 bundle/artifacts、预检、lead 放行；当前原型只做离线（未触设备）。
- 生产化仍需：trim copy2d（63 节点）与 subbuf 分段、把 QDQ 节点接入 Graph
  Compiler lowering（E_INT8_COMPILE_NOTIMPL 解除）、`quant_u8` 的 sparse 输出约定
  与下游 QConv/QAdd 的衔接、避免 4N 稀疏中间缓冲的内存优化（可改 dense 输出 kernel
  或复用 GC dense quant 路径）。
- `dense_u8_f32` 的 B 是 dummy zero_u8（仅满足 TMA 输入）；`elem_affine` 的 A/B
  同缓冲（读两次）也需真机验证。

### 12.4 严格 DD 除法 quant 内核（离线实现，2026-12-22 18:20）

- `tools/xmnpu_int8_quant_dd.py`（新文件，模块 `int8_quant_dd.mida`，kernel
  `Int8QuantDdU8Kernel`，独立 ELF `int8_quant_dd.elf`）：
  - 语义：`q = rint(f32(x/scale)) + zp`，再 clamp[0,255]（与 golden
    `np.clip(np.rint(f32(x/scale)) + zp, 0, 255)` 一致；先 rint 后加 zp）。
    内部流程：`(ih, il) = split(f32(1/scale))` 经 host float 计算（与 qadd
    `inv2` 一致）；`qf = DD_add(two_prod(x,ih), two_prod(x,il))`；clamp `qf`
    ±1024；magic `12582912.0` RNE；`+zp`；`756/0c` f32→s32；`602/1d,1f`
    clamp [0,255]；u8 store。
  - ABI：512-lane dense block；TMA A=f32 x（fmt 3）、B=f32 zp 常量行（fmt 3，
    replicated per-block）、C=u8 输出（fmt 1）；inline u32 槽 6=`ih` bits、
    7=`il` bits、8=0；`block=512 dispatch=n_blocks traversal=0 shared=0x20000`。
  - 实现：290 words；ELF **3,776 B**，sha256
    `35ad9ba5e9e0eb0cdef65abdf7e92e1b1ae4db64b2d3f6bac4d5bb0622fc9073`；
    精度约 **48-bit DD**（~2^-47 相对；非 106-bit），属经验验证非形式证明
    （kc-ir 独立复核：300 随机 scale + near-half ±8 ulp 共 3,100,800 例 0 mismatch）；
    复用 `xmnpu_int8_kernels` 的 `Prog/STOCK/RAMP_WORD` 与 `TI._presave_words`；
    自写寄存器分配 `_KB`（v2..v10 工作池，v11=-1.0、v12=zp、v13=ih、v14=il、
    v15=0、v1=x、v0=lane）；f32 减法一律 `add(a, mul(-1,b))`（未验证 f32 SUB 编码）。
  - 验证（`tools/test_xmnpu_int8_quant_dd.py` 全 PASS）：
    * 内核指令级仿真 vs numpy 配方逐位一致，且 vs golden 0/49,152（含 ±0/极值）；
    * 真实 19 quant 节点（mobile 1 + shuffle 18）：**1,120,576 元素 0 mismatch**；
    * kc-ir 两反例均正确：shuffle `v_409_quantized` x=0.035825423896312714→**2**；
      mobile `v_input_quantized` x=-0.5131072998046875→**87**；
    * 精确 tie（1.5/2.25→2、2/1.0→0、2/3.0→2、0.5/0.75→2 等）全对；
    * near-half `±256 ulp` 定向 + 随机压力：19 个模型 scale 共 **7,662,000 元素
      0 mismatch**。
  - 单层切片（`build_slice`）：mobile `v_input_quantized` n=150,528、n_blocks=294
    （golden sha `51c86f9b…`）；shuffle `v_409_quantized` n=90,944、n_blocks=178
    （golden sha `26a16286…`）；均已生成 plan/x_in/zp_b/ELF 到
    `/tmp/kc_conv2_int8/quant_dd_slice/{mobile,shuffle}/`，离线对拍 0 mismatch。
  - **guard 状态**：当前 strict 校验只报既有 policy 类别错误（`d4c/06` control form
    与 stock suffix `d60` sync 变体，与 `int8_kernels.elf` 登记前同类），需
    kc-guard2 为新独立 ELF 登记 builder/provenance 后才能在 `--allow-waiver` 下
    通过；**未触设备、未改生产 GC/guard**；是否把严格 DD quant 纳入本轮交付与
    真机窗口由 lead 决定。
  - **验收口径（lead 18:28）**：本内核为可选/后置，**不计入验收 PASS，直到完成
    真机验证**；当前仅离线 0 mismatch 与合成/压力验证记录。测试命令：
    `tools/mlvenv/bin/python tools/test_xmnpu_int8_quant_dd.py`。
  - **固定仓库工件（18:34，kc-guard2 建议，供后续入册）**：
    `artifacts/xmnpu/kernels/int8_quant_dd.elf`（`build_elf_bytes()` 在 repo 内确定性
    重放同 SHA `35ad9ba5…`）；单层切片 plan 固定路径
    `artifacts/xmnpu/int8/quant_dd_slice/{mobile,shuffle}/plan.xkg`
    （mobile sha256 `59ba17613d49a9628d71826ac2e956526d9efa71bddf6efbae6e7826adaff370`；
    shuffle `c4c83c7e8c2f02a06b5a32d03ea6b540b63485160712d9a742e54e01e73c6999`），
    清单 `artifacts/xmnpu/int8/quant_dd_slice/manifest.json`（含 n/n_blocks/golden sha/
    input sha）。preflight 以 `--elf-root artifacts/xmnpu/kernels` 解析 ELF，仅剩既有
    policy 错误（待 kc-guard2 立项登记；本轮未写 guard）。

## 13. Shuffle / ReduceMean / MaxPool plan 原型（task-106，离线，2026-12-22 19:30）

- 文件：`tools/xmnpu_int8_ops_proto.py` + `tools/test_xmnpu_int8_ops_proto.py`；
  只使用现有已验证 ELF（`demo_add_f32_copy/add/mul/sub.elf`、
  `demo_add_u8_max.elf`、`elf30_gatherFloat.elf`），不新增内核、不改 GC/lowering；
  `GC.compile_graph` 生成 plan 文本，`GC.interpret` 与 golden 逐字节比较。
  计划与输入写 `/tmp/kc_conv2_int8/ops_proto/{shuffle_layout,reduce_mean_f32,maxpool_u8}/`。
- **Shuffle 布局**（13 块，f32，物理 NHWC flat）：concat 2 copy2d + interleave
  2B copy2d + split 2 copy2d = 2B+4 节点/块。块分布：B=58/H=W=28 ×3（120 节点/块）、
  B=116/H=W=14 ×7（236）、B=232/H=W=7 ×3（468），合计 **3,416 节点**。
  结果：`sh` 与 golden reshape2 f32 物理缓冲 0 mismatch；split 两半与 sh 的
  前/后半通道 0 mismatch（共 13 块）。注意 split 输出基于交织后通道的半切，
  **不等于** concat 的两个输入；且模型里 split 输入是 quantized u8（本原型只做到
  f32 reshape2/split，quant 节点未入）。
- **ReduceMean**（shuffle `v_610` `[1,7,7,1024]` NHWC f32 → `v_611` `[1,1024]`）：
  49 平面 copy2d（copy=1024 由 GC 拆 2 段 = 98 节点）+ 48 个 `tile_add_f32` 顺序
  累加（与 numpy f32 顺序一致）+ 14 个 `tile_{mul,sub,add}_f32` 精确 `/49`
  （simple2：`q0=x*ih; (p,e)=two_prod(q0,n); r=(x-p)-e; q=q0+r*ih`，
  `ih=f32(1/49)`；two_prod 的 split 用 `SPLIT=4097.0`，`split(49)=(49,0)` 化简；
  已验证实际 0/1024、随机 1.4M 0、构造 ties 0；f32 逐 op 舍入，无 FMA 依赖）。
  合计 **160 节点**（原 147 是“1 个新 kernel”估算口径；现改用现有 tile 原语
  14 节点替代 1 个除法 op）。结果 **0/1024 mismatch**，输出 sha 与 golden 一致。
  注：输入/常量均为 plan `in` 文件（原型；生产需常量固化/GC 集成）；1D tile 节点
  R=2（len=1024）走 TMA `p1=(512,2,1)`。
- **MaxPool u8**（shuffle `v_341_quantized` `[1,112,112,24]` → `v_342_quantized`
  `[1,56,56,24]`，3×3 pad1 stride2）：**17 节点 = 9 gather + 8 tile_max_u8**，
  0/75,264 mismatch。实现要点：
  * 无 pad buffer / 无 copy2d / 无新 ELF；gather 直接从未 pad 输入 NHWC 物理
    flat 取窗口：`inner=24`、`D=224`（2 行像素，使 outer 组步长 = 2 行）、
    `K=OW=56`、`outer=OH`（di=0 时 55，输出行 1..55，`dst_off=56*24=1344` 元素，
    输出 row0 由零初始化 input buffer 保持 0；`src_off=2688` 即 1 行）。
    di=1: outer=56, src_off=0；di=2: outer=56, src_off=2688。
  * padding 幂等技巧（仅 u8 非负 max 有效）：左 pad（dj=0,ow=0）索引用 0 代替
    -1，读取的 col0 值也由相邻 dj=1 tap 包含（同输出位置）；上 pad（di=0,oh=0）
    整行输出保持 0；因此 max 结果与真零 pad 一致。索引向量：dj=0 →
    `[0,1,3,...,109]`（2*ow-1, ow≥1），dj=1 → `2*ow`，dj=2 → `2*ow+1`。
  * gather guard 约束满足：K=56≤64（32*K=1792≤2048）；subbuf offsets
    1344B/2688B 均 16B 对齐；di=2 时 GC 会扩展输入 buffer 到
    2688+56*224*24+4096（尾部补零，不 OOB 读）。输出 `out` 由 gather 描述符写入，
    `dst_off` 用 subbuf 别名。
  * 9 tap buffer 用 `tile_max_u8` 链（len=75,264, R=147）归约到 golden。
- 测试：`tools/mlvenv/bin/python tools/test_xmnpu_int8_ops_proto.py` PASS
  （shuffle 3,416/13、reduce 160、maxpool 17；全部 0 mismatch）。
  本轮**未跑 guard/preflight/真机**（原型 plan 输入为 in 文件，生产集成时由
  GC/lowering 生成常量与 buffer；需 kc-guard2 审核新 plan 形态后才有设备资格）。
- kc-ir（task-107）接口：可直接调用 `build_shuffle_ir/build_reduce_ir/build_maxpool_ir`
  得到 GC 原语 IR（或复制节点构造）；`shuffle_blocks` 元数据与 bytes 见返回的
  `blocks_meta`。我没有修改任何 GC/lowering/compile/ir 文件。

## 14. task-114：语义层健壮性、负例诊断与传入约束（kc-conv2，2026-12-23 08:57）

- 范围：不改 `xmnpu_lowering/compile/ir/gc/guard`；仅 `tools/xmnpu_onnx_int8.py` 与
  `tools/test_xmnpu_onnx_int8.py`。补充算子清单/原型此前已在 task-89/106/109 完成
  （mobile 69 节点：52 qconv、11 qadd、1 qgap、1 qmm、1 quant、2 dequant、1 reshape；
  shuffle 189 节点：56 qconv、18 quant、34 dequant、16 concat、32 reshape、16 transpose、
  13 split、1 reduce_mean、1 maxpool、1 qadd、1 qmm；全部语义 interpret 逐位 0 mismatch）。
- 语义层改动：
  * 别名规范化 `_OP_ALIASES`（quant/dequant/reshape/transpose/concat/split/reduce_mean/maxpool
    的 dtype 中性名 → 历史 `*_f32`/`*_u8` 名），解释器通过 `_canonical_op` 接受两种命名，
    不改变 lowering 产物与 golden。
  * `quantize_linear_ref/dequantize_linear_ref`：输出/输入 dtype 限 u8/i8，scale>0，
    0-D 标量/1-D per-axis（含负 axis 规范化）严格校验；`_axis_param` 即使标量参数也校验
    axis 范围（rank>0）。
  * `lower_int8_graph(..., strict=True)` 提前 fail-closed（`E_INT8_*`）：
    - QuantizeLinear/DequantizeLinear：输出/输入 dtype、const scale/zp、per-axis scale
      形状与 axis（按常量字节 + dtype 解析）；
    - MaxPool：dilations=1、auto_pad=NOTSET、storage_order=0、2-D kernel_shape、
      pads 4 个非负、u8/i8 输入；
    - ReduceMean：仅 f32 输出；Reshape：allowzero=0 + 元素数一致；Transpose：perm 为排列；
      Concat：axis 合法 + rank/非 axis 维一致；Split：axis 合法、split 长度/总和或等分整除。
  * `_exec_node` 运行时同样执行上述校验并抛 `E_INT8_RUNTIME`（负例与直接解释器调用也受保护）；
    可处理 Reshape/Transpose/Concat/Split/ReduceMean/MaxPool 的 u8/u8/i8 激活（语义保持）。
- 测试：`tools/test_xmnpu_onnx_int8.py` 现 3/3 PASS（2 模型 golden bitwise + 负例/边界块：
  quant tie/clip、u8 maxpool pad、别名布局链、量化/布局非法输入错误码）；`tools/test_xmnpu_int8_*.py`
  全 PASS（device/qadd/qmm/qgap/qdq/quant_dd/survey/ops_proto）；QA 26/26 PASS（38.7s）。
- 未做/剩余（整图 compile 阻塞）：`xmnpu_int8_ops.compile_node` 仍 `E_INT8_COMPILE_NOTIMPL`
  （需 kc-ir task-107 接线 + GC 原语/新内核评审）；Shuffle 3,416 节点/ReduceMean 160/MaxPool 17
  已 plan 原型验证但未生产化；TMA broadcast 未真机验证（切片用 replicated）；严格 DD quant
  未真机/未入整图；所有真机窗口须 lead 批准。写范围未触 guard/lowering/GC/设备。

## 15. task-107：int8 编译接入（QDQ 原生切片，kc-ir，2026-12-23）

> 状态注（2026-12-23 13:30，§16 之后）：§15 记录第一阶段 QDQ-only 切片；§16 把
> compile 期展开扩展到 qconv/qadd/qmm/qgap/reshape，mobile 整图现已可编译。
> §15 中“整图仍不能编译”和“7 用例”是当时状态；当前覆盖边界与 9 用例测试结果
> 以 §16 为准。QDQ 切片 plan 因 `lower_graph` 丢弃未被引用的旧常量输入，由
> 4298 B / `f03565a5…` 变为 4261 B / `044caf56…`。

### 15.1 设计盘点：语义节点 → 现有可编译原语

`lower_int8_graph` 继续只产出语义 IR（`schema=xmnpu_int8_semantic_v1`，
`I8OPS.interpret_gc`/`interpret_ir` 与 ONNX 参考对齐），不在 lowering 内改语义；
编译期在 `xmnpu_compile.compile_model` 的量化路由（precision=f32/auto）里调用
`xmnpu_onnx_int8.lower_native_qdq(ir)` 做逐节点替换，再交给
`xmnpu_graph_compiler.compile_graph`。选择这条“语义 IR + 编译期原生 pass”路线的原因：
保留既有语义测试/解释器契约（survey/qdq 测试无需改期望），不新增 ELF/不改 GC/guard/
lowering 接口，能先让真实参数 QDQ 生成真 plan；后续算子切片可复用同一 pass 或后续
在 GC 接原型 IR。

| 语义节点（lower_int8_graph 产物） | 现有可编译原语 / 原型 | 本轮状态 |
|---|---|---|
| `quant_u8_f32` / `dequant_u8_f32`（per-tensor scalar f32 scale、整型 zp、f32/u8/i8） | `elem_affine_f32`（hi/lo 倒数拆分）+ `quant_u8`/`quant_i8` + `dense_u8_f32`/`dense_i8_f32` + `copy2d` 分带 trim；仅用已有 GC 节点/已有 ELF | **已实现并验证**（mobile 真实 Q 参数切片） |
| per-axis / 非 f32 scale / 动态 scale-zp 的 QDQ | 需 per-channel elem 配置或新内核；当前无验证路径 | 保留语义节点，编译给 `E_INT8_COMPILE_NOTIMPL`（明确提示仅 per-tensor QDQ 可编） |
| `reshape_f32` / `transpose_f32` / `concat_f32` / `split_f32` | GC 已有 `layout_*` + `copy2d`/gather 展开（kc-conv2 Shuffle 原型 3,416 节点/13 块）；但 int8 lowering 产出的是 `*_f32` 语义名，当前不在 `lower_native_qdq` 映射范围 | 未接（保留语义拒绝）；需逐类验证形状/padding 后引入 |
| `maxpool_u8` | 9 gather + 8 `tile_max_u8`（17 节点原型，0/75,264 mismatch） | 未接（原型只到 plan 原型，需生产化） |
| `reduce_mean_f32` | 49 copy2d + 48 `tile_add_f32` + 14 个 `tile_*` 精确除法（160 节点原型，0/1024） | 未接 |
| `qlinear_add_u8` | kc-conv2 QAdd 原型（DD 拆分，0 mismatch；见 ops-proto 笔记） | 未接 |
| `qlinear_matmul_u8` | QMM 原型（r32/p_f32/bias 等，0 mismatch） | 未接 |
| `qgap_u8` | QGAP 原型（4 节点，0 mismatch） | 未接 |
| `qconv_i8` | kc-conv2 QConv 原型（exactconv/int8_kernels ELF，两模型全部 52/56 层 0 mismatch） | 未接；需 GC 接入/guard 审核后才能进入 compile |

结论：**QDQ → 原生 elem/dense/quant/copy2d** 是当前改动范围内唯一能端到端产出真 plan
的切片；layout/池化/归约/量化算术算子需后续按原型逐个接入（或扩展本 pass）。

### 15.2 实现

* `tools/xmnpu_onnx_int8.py`：新增 `_ir_scalar_param(meta, kind)` 与
  `lower_native_qdq(ir) -> int`。仅当节点为 `quant_u8_f32`/`dequant_u8_f32`、
  scale 为 const f32 标量且有限>0、zp 为 const 且 dtype 匹配 u8/i8、输入/输出
  元素数相同（n>0）、scale/zp 均为标量时替换；否则原样保留。n 补到 512 倍数 N，
  输出按 60,000 行一段用 `copy2d` 精确 trim 回 n 元素（避免越界）。
  quant：`elem_affine_f32(ka=hi(1/s), kb=lo(1/s), bias=zp, clamp 0..255/-128..127)`
  → `quant_u8|quant_i8`（sparse stride4）→ `copy2d(u8, src_row=4,dst_row=1)`。
  dequant：`dense_u8_f32|dense_i8_f32` → 可选 `elem_affine_f32(bias=-zp)` →
  `elem_affine_f32(ka=scale)` → `copy2d(f32)`。所有新增 buffer 为 flat 1-D，
  命名确定性去重（`q_<out>_f32`、`q_<out>_q`、`dq_<out>_dense` 等）。
* `tools/xmnpu_compile.py`：量化路由拿到 `lres.legacy_ir` 后调用
  `lower_native_qdq`，记录 `lowering_stats["native_qdq_converted"]` 和
  `lowering_notes`；`_print_human` 对 analyze-only 的 `lowering` 报告不含
  `plan_bytes` 时打印 `lowering: ok (analyze-only: no plan compiled)`（修复
  `--analyze-only` KeyError）。
* `tools/xmnpu_int8_ops.py`：`compile_node` 仍拒绝未接管的语义算子，诊断消息
  明确“only per-tensor QDQ (elem/dense/quant/copy2d) compiles offline today.
  No fake plan is emitted”。`xmnpu_lowering/GC/IR/guard` 未改。
* 覆盖计数（`lower_native_qdq` 后的 IR）：mobile 69 语义节点中 **3** 个 QDQ
  转为原生（52 qconv、11 qadd、1 qgap、1 qmm、1 reshape_f32 仍为语义 → 整图编译
  `E_INT8_COMPILE_NOTIMPL`）；shuffle 189 节点中 **52** 个 QDQ 转为原生（其余含
  56 qconv、32 reshape、16 concat、16 transpose、13 split、1 maxpool、1 reduce、
  1 qadd、1 qmm 等仍为语义）。

### 15.3 离线证据（无设备）

* 真实参数来源：`models/prepared/mobilenetv2_int8.onnx` 的 `input_scale`
  = 0.018658448（f32，bytes `9ad9983c`）、`input_zero_point` = 114。该图没有
  直接 Q→DQ 相邻对（input Quantize 后即 QLinearConv），因此构造
  `input[f32 NCHW] → QuantizeLinear(真实 input 参数) → DequantizeLinear(同参数) → out`
  的最小 QDQ 切片验证往返（不是伪造 plan：走同一 lowering/compile 管线）。
* 种子 20261223，输入 `np.random.default_rng(20261223).standard_normal((1,3,224,224)).astype(np.float32)`；
  输入 sha256 `ec1dd121ec12b8e3250360466fc3b2e30486de0176ed474cf914a820241cf76d`；
  ONNX Runtime 1.32.0 CPU golden sha256
  `224db80bc8d2036a455900e0230d14ac1cf1e44a7fc286a05a44f6abc0727410`。
  `compile_model(precision="f32")` → plan.xkg 4298 B，
  sha256 `f03565a5dcc171aaea58ab4e3e4ccd4e35fc70aa4572c8edcba3e9a7d7a029c5`；
  用 legacy_ir + `GC.interpret` 读物理 NHWC 输入（`io_layout` 契约）输出与 ORT
  golden **0 mismatch、max diff 0、输出 sha 相同**。
* `--opt`：plan 不变（4298 B）；`--memplan`：4411 B，输出仍逐位一致；bundle dir
  产物含 `elfs/{demo_add_f32_copy.elf, demo_add_u8_copy.elf, dense_cvt.elf,
  elem_91b30d7b.elf, quant.elf}`，`preflight.json` `ok=true, errors=[]`。
* CLI：`tools/xmnpu_compile.py <slice.onnx> --precision f32 --default-batch 1
  --json --out <dir>` 返回 0 并写 plan.xkg（sha 同上）；`--analyze-only` 人类输出
  返回 0 且打印 analyze-only 提示（不再 KeyError）。整图 mobile CLI 返回 2、
  stdout 含 `E_INT8_COMPILE_NOTIMPL`、无 Traceback、无 plan.xkg。
* 负例：per-axis QDQ（scale [3] axis=1）保留语义 → `E_INT8_COMPILE_NOTIMPL`
  并提示仅 per-tensor QDQ 可编；zp dtype 错误 → `E_DTYPE`（node/op 诊断）；
  scale 与 axis 尺寸不一致 → `E_SHAPE_INFER`（node/op 诊断）。
* i8 输出切片（scale=0.05、zp=-5、16×16）同样编译成功（2 个 QDQ 转原生），
  GC.interpret 与 ORT golden 逐位 0 mismatch（quant_i8/dense_i8_f32 路径）。
* 新测试：`tools/test_xmnpu_int8_graph_compile.py`（§15 当时 7 用例，后续扩展见 §16）。

复现命令：

```bash
tools/mlvenv/bin/python tools/test_xmnpu_int8_graph_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_onnx_int8.py
tools/mlvenv/bin/python tools/test_xmnpu_p3_compat.py
```

### 15.4 边界、guard 与真机前置

* 本轮只支持 per-tensor scalar f32 QDQ（u8/i8 输出或输入、f32 对端）；per-axis、
  非 f32 scale、动态参数、空张量、元素数不一致均不转换，走
  `E_INT8_COMPILE_NOTIMPL`/导入诊断。
* 整图 mobile/shuffle 仍不能编译（qconv/qadd/qmm/qgap/reduce/maxpool/layout
  语义节点未接），因此没有任何真机执行；不改 `xmnpu_guard.py`，不触设备/adb。
  现有动态 elem / dense_cvt / quant ELF 的 guard provenance 已覆盖，QDQ 切片
  bundle preflight 本地通过；若后续接入 QConv/QAdd/QMM/QGAP 原型，需先把新
  plan 形态与 ELF 引用提交 kc-guard2 审核再谈真机。
* 后续建议顺序：布局（reshape/transpose/concat/split）→ maxpool/reduce →
  qadd/qmm/qgap → qconv；每步保持 `lower_int8_graph` 语义契约和逐位 golden。

## 16. task-107 续：int8 语义算子展开与 mobile 整图离线编译（kc-ir，2026-12-23）

### 16.1 设计决策与实现

继续采用“语义 IR 不变 + 编译期展开”的路线：`lower_int8_graph` 仍只产出
`xmnpu_int8_semantic_v1` 语义节点（`interpret_ir`/`interpret_gc` 仍是精确参考），
`xmnpu_onnx_int8.lower_native_qdq` 仍负责 per-tensor scalar QDQ。新增
`tools/xmnpu_int8_ops.py:lower_graph(ir) -> int` 作为编译期唯一展开入口：

1. 先调用 `lower_native_qdq(ir)`（幂等）把可覆盖的 QDQ 转原生；
2. 按原图节点顺序遍历，用 `xmnpu_int8_ops_proto` 的已存在构造器/分解把覆
   盖语义算子展开为 GC 原语（`elem_affine_f32`、`dense_*`、`copy2d`、`tile_*`、
   `stock_quant_f32_u8`、`quant_*` 等），不新增/不改 ELF，不修改
   `xmnpu_graph_compiler.py`、`xmnpu_ir.py`、`xmnpu_lowering.py` 或 guard；
3. 子 IR 合并时把局部名重命名为全局唯一 `g_*` 缓冲，输入/输出映射回语义
   缓冲名；保留 `ir["buffers"]` 语义元数据表，只重写 `nodes`/`inputs`；未被
   最终节点引用的旧常量输入被丢弃（真实图输入按 `role=input` 保留）；
4. 任一节点不能展开时立即抛结构化 `XmnpuError`（`E_INT8_OP_UNSUPPORTED`/
   `E_INT8_QDQ_UNSUPPORTED`/`E_DTYPE`/`E_SHAPE_INFER` 等，带节点/算子/hint），
   由 `compile_model` 原样上抛，不生成 plan.xkg、不产生 Fake plan。

`tools/xmnpu_compile.py` 的量化路由（precision=f32/auto）在
`lowering_stats` 前调用 `xmnpu_int8_ops.lower_graph(ir)`（本任务前仅调
`lower_native_qdq`），记录 `native_qdq_converted`（来自
`ir["lowering_stats"]["native_qdq"]`）和 `int8_native_expanded`；非 XmnpuError
异常包装为 `E_INT8_NATIVE_LOWERING`。`tools/xmnpu_int8_ops.py:compile_node`
仍是 per-node hook，保持 `E_INT8_COMPILE_NOTIMPL` 拒绝语义节点（整图不经它）。

| 语义算子 | 展开路径 | 约束/边界 |
|---|---|---|
| `quant_u8_f32` / `dequant_u8_f32` | §15 的 `lower_native_qdq`（elem affine hi/lo + quant/dense + copy2d trim） | per-tensor scalar f32 scale、常数 zp、u8/i8；否则 `E_INT8_QDQ_UNSUPPORTED` |
| `qconv_i8` | `xmnpu_int8_ops_proto.build_qconv_ir(..., w_mode="replicated")`（exactconv 分解） | proto 构造器自检权重/偏移/通道；u8 输入输出、常数 i8 权重 |
| `qlinear_add_u8` | `build_qadd_ir` 的 DD 精度拆分 + 尾部 copy2d | u8 输入/输出；输出 shape/元素数必须与 a/b 一致 |
| `qlinear_matmul_u8` | 当作 1×1 `qconv_i8` 调 `build_qconv_ir`；u8 [M,K]×i8 常数权重 [K,N]，转置/reshape 为 1×1 权重 | 仅 u8 rank2 输入、i8 常数权重、权重 zero_point 为 0、N>0、per-channel/scalar w_scale 尺寸匹配 |
| `qgap_u8` | DD 全局平均：逐行 `copy2d` + `dense_u8_f32` → `tile_add` 求和 → affine 减 `n_sp*xzp` → DD 乘 `xs/n_sp/ys`、加 `yzp`、rint → `stock_quant_f32_u8` → 对齐 trimming copy2d | `channels_last=0`、rank4 NHWC 物理输入、batch=1、输出 `[1,1,1,C]`、u8；通道补到 512 倍数 |
| `reshape_f32` | 字节保持的 `copy2d`（u8/i8/f32，N=总元素数） | dtype 不变、输入输出字节数相等；不支持的 dtype/长度给 `E_INT8_OP_UNSUPPORTED` |
| `transpose_f32` / `concat_f32` / `split_f32` / `maxpool_u8` / `reduce_mean_f32` / 其它 | 无生产化路径 | `E_INT8_OP_UNSUPPORTED`（node/op 与 `supported today: ...` hint） |

设计盘点的结论：QConv/QAdd/QMM/QGAP/Reshape 已有可复用的 proto 分解且不需要
新 ELF 或新内核；因此先接通这些、保留 layout（transpose/concat/split）、
maxpool、reduce_mean 的拒绝路径，是当前写范围内能达成“真实量化图整图
compile→plan→interpret 0 mismatch”的最小可行路线。

### 16.2 整图与切片离线证据（host-only，无设备/adb）

* **mobile 整图**：`models/prepared/mobilenetv2_int8.onnx`（69 ONNX 节点）。
  API：`XC.compile_model(MOBILE, precision="f32", default_batch=1)` 返回
  `status=ok`，`lowering_stats.native_qdq_converted=3`、
  `int8_native_expanded=69`，展开后 **190,564** 个原生 GC 节点，plan.xkg
  **102,254,277 B**，sha256
  `54303e13822c87dd0b6e1fa557f1c5099a326f37a3cc90585076530b67c8cdca`。
  CLI：`tools/xmnpu_compile.py models/prepared/mobilenetv2_int8.onnx
  --precision f32 --default-batch 1 --json --out <dir>` 返回 0，plan 大小/sha
  同上，报告 `lowering` 带 `quant_route=true`、`native_qdq_converted=3`、
  `int8_native_expanded=69`；产出 `compile_report.json`、`ir_v2.json`、
  `plan.xkg`、`segmentation.json`。
* **mobile golden / 输入来源**：测试用
  `tools/xmnpu_int8_device.py:load_model_ir("mobile")` 读取
  `models/golden/mobilenetv2_int8.ref.npz`（keys `in::input` / `out::output`）；
  其 `__meta__` 记录 `seed=0`、`input rule=uniform[-1,1]`、
  `provider=onnx.reference.ReferenceEvaluator/int32`（opset 13→19）、
  prepared model sha256 `6c0cb71feaad6129aa9d29bbada7521057679b20faec00959cba4f1c987316cd`。
  输入 `in::input` sha256
  `ac57334788540116659ce7c7946950333b8d7ae7a7a1f1a43ecb3b0e3c8b3408`；
  golden 输出 sha256
  `08e522ed27ab402a45e784de93eb0d515d2b072f178d450a16d1cc0511ae7981`。
  把该输入按 `io_layout` 转成物理 NHWC 注入 `res.legacy_ir`，
  `GC.interpret(ir, res.compiled)` 读 `io_layout.outputs.output` 后反变换，
  与 golden 逐位 **0 mismatch**（`np.array_equal(got.view(uint32),
  golden.view(uint32))`，输出 sha 与 golden 相同）。
* **QDQ 切片**（§15 真实 input 参数 scale=0.018658448、zp=114，种子 20261223）：
  plan 4261 B，sha256
  `044caf56494e1e0f947d0716d5b85c908488eb5635cc86953859e18682905596`；
  输入 sha `ec1dd121…`，ONNX Runtime golden sha `224db80b…`，interpret
  逐位 0 mismatch；`--opt` 不改 plan，`--memplan` 仍逐位一致，bundle
  preflight `ok=true, errors=[]`。
* **负例/诊断**：shuffle 整图 `lower_graph` 展开到 `maxpool_u8`（node
  `v_342_quantized`）时抛 `E_INT8_OP_UNSUPPORTED`，message 含
  `semantic int8 op` 与 `supported today`，CLI exit 2、JSON
  `error.code=E_INT8_OP_UNSUPPORTED`、无 Traceback、无 plan.xkg；
  per-axis QDQ → `E_INT8_QDQ_UNSUPPORTED`；zp dtype → `E_DTYPE`；
  scale/axis 尺寸不一致 → `E_SHAPE_INFER`（均带 node/op 诊断）。
* 测试：`tools/test_xmnpu_int8_graph_compile.py` **9 用例全绿**
  （23.6 s）：mobile 整图 API+CLI plan/sha、interpret 0 mismatch、
  QDQ 切片 opt/memplan bitwise、i8 切片、语义契约保留、shuffle/per-axis
  受控诊断；`tools/test_xmnpu_p3_compat.py` 的 int8 断言已改为 QDQ 切片
  成功 + shuffle `E_INT8_OP_UNSUPPORTED` 守卫（保留 --opt/--memplan 无假 plan）。

复现命令：

```bash
tools/mlvenv/bin/python tools/test_xmnpu_int8_graph_compile.py
tools/mlvenv/bin/python tools/xmnpu_compile.py \
  models/prepared/mobilenetv2_int8.onnx --precision f32 --default-batch 1 \
  --json --out /tmp/xmnpu_i8_mobile
tools/mlvenv/bin/python tools/xmnpu_compile.py \
  models/prepared/shufflenetv2_int8.onnx --precision f32 --default-batch 1 --json
```

### 16.3 覆盖边界、guard 与真机前置

* 已覆盖整图：`mobilenetv2_int8.onnx`（QDQ + QLinearConv + QLinearAdd +
  QLinearGlobalAveragePool + QLinearMatMul + Reshape）离线编译计划与精确
  interpret；**未覆盖**：shufflenetv2_int8 的 transpose/concat/split/maxpool/
  reduce_mean（以及任何非 per-tensor QDQ、非 0 权重 zero_point、非 batch=1
  QGAP、`channels_last=1` QGAP、非 1×1 QMM 之外形状等，均有明确
  `E_INT8_*` 诊断）。未接入 layout/maxpool/reduce 的原型，不声称这些可用。
* 全部产物为 host-only 离线编译/仿真；**未执行任何设备/adb/真机命令**。
  整图 plan 约 102 MB，含 190,564 节点和动态/固定 elem、dense_cvt、
  quant、exactconv 等 ELF 引用；本轮未新增或修改 ELF，也未改 guard
  (`tools/xmnpu_guard.py`) 的 provenance 清单。真机前必须由 guard/lead
  审核整图 plan 形态、bundle ELF 清单与执行时间/内存预算，并持锁做最小
  单次 `timeout` 冒烟；当前只算本地编译与仿真验证通过。
* 文件名/写范围：`tools/xmnpu_onnx_int8.py`、`tools/xmnpu_int8_ops.py`、
  `tools/xmnpu_compile.py`、`tools/test_xmnpu_onnx_int8.py`、
  `tools/test_xmnpu_p3_compat.py`、新增 `tools/test_xmnpu_int8_graph_compile.py`、
  `notes/xmnpu-int8-lowering.md`、`notes/xmnpu-int8-p1d-status.md`；未改
  GC/IR/guard/lowering/proto 文件。

## 17. task-int8-shuffle：shufflenetv2_int8 整图离线编译（kc-ir，2026-12-23 15:50）

> 本节补齐 §16.3 列出的 shuffle 未覆盖项；语义 IR 与 `xmnpu_onnx_int8.interpret_ir`
> 精确参考保持不变，全部展开在 `tools/xmnpu_int8_ops.py:lower_graph` 内完成，
> 复用现有 GC/LO/PL 原语，不新增/修改 ELF、guard、GC、lowering、IR、proto。

### 17.1 语义节点 → 现有原语映射（shuffle 189 节点）

* `reshape_f32`（32）：先用语义布局的 LO 高层节点
  `layout_transpose_nhwc_nchw` / `layout_transpose_nchw_nhwc`（4D）或 5D 时
  走 `layout_transpose`，中间字节保持的 reshape 用 copy2d；纯字节相同的
  fast path 仍发出旧的单 `copy2d(rows=1, copy=n, src_row=n, dst_row=n)`，
  保证 mobile 冻结 plan 不变。
* `transpose_f32`（16，5D perm `[0,2,1,3,4]`）：NHWC 输入先转 NCHW
  logical，调用 `xmnpu_layout_ops` 的 `layout_transpose`（rank≤5，展开为
  邻接 swap 的 copy2d/gather），输出 NHWC 时再转回。
* `concat_f32`（16，rank4 NHWC axis=1）→ `layout_channel_concat`；
  `split_f32`（13，rank4 NHWC axis=1）→ `layout_channel_split`，并在
  `_merge_sub` 中支持 `outs` 列表重命名。
* `maxpool_u8`（1，3x3 pad1 stride2，NHWC 24ch 112→56）：u8 值在 f16 中
  精确可表示，链路 `layout_channel_pad(u8, C→Cp=ceil(C/16)*16)` →
  `dense_u8_f16`（原 `dense_cvt.elf`）→ `maxpool_f16`（原 pool 原语）→
  `layout_channel_slice(Cp→C)` → `dense_f16_f32` → `quant_u8`（原
  `quant.elf`）→ copy2d 按 stride-4 稀疏字节 trim。只覆盖 `u8`、
  rank4 NHWC、ceil_mode=0、dilation=1 且被 PL.parse_pool 接受的窗口几何；
  其余 padding/kernel/stride/ceil/dilation/auto_pad 给
  `E_INT8_OP_UNSUPPORTED`，不近似。
* `reduce_mean_f32`（1，axes=[2,3], keepdims=0，NHWC f32 [1,1024,7,7]→
  NC [1,1024]）：复刻 §11/§13 已验证配方——49 个逻辑平面 copy2d、
  48 次 `tile_add_f32` 顺序累加、再按 simple2 精确 DD 除法除以 N（14 个
  tile 节点）。仅覆盖 f32、NHWC、N=1、axes=[2,3]、keepdims=0、输出
  NC/logical；其余给 `E_INT8_OP_UNSUPPORTED`。
  - 精确性口径：语义解释器 `_to_logical` 对 NHWC 返回 strided view，
    NumPy 对该 strided view 的 `np.mean` 与顺序求和/49 逐位一致（真实
    `v_610`/`v_611` 对比 `exact=True, maxdiff=0`；另 50 组随机 7x7 strided
    视图 0 neq）。注意对 contiguous NCHW 副本 NumPy 会用不同归约顺序
    （实测 96/1024 通道差，max 4.47e-8），因此本 lowering 只承诺复现语义
    解释器路径，不声明任意 f32 NCHW `mean` 的通用逐位一致。
* `qconv_i8`/`qlinear_add_u8`/`qlinear_matmul_u8`/`qgap_u8` 沿用 §16 路径；
  per-axis QDQ 仍保留语义节点并给 `E_INT8_QDQ_UNSUPPORTED`。
* `compile_node` 仍是对直接语义节点调用的 typed 拒绝
  （`E_INT8_COMPILE_NOTIMPL`）；整图编译前必须经 `lower_graph` 展开。

### 17.2 实现与诊断

* `tools/xmnpu_int8_ops.py`：新增 `_build_transpose` / `_build_concat` /
  `_build_split` / `_build_reduce_mean` / `_build_maxpool`、
  `_flat_copy_nodes` 60,000 行 TMA 分带、`_dry_expand`（构建期先用
  LO/PL expander 试展开，失败包成 `E_INT8_OP_UNSUPPORTED`）。所有不支持
  几何的错误都带 node/op/hint，不产生 plan。
* `tools/xmnpu_compile.py`：`compile_model` 参考输出解码修复
  `channel_pad` 显式为 `None` 时 `entry.get("channel_pad") or c`；
  量化路由注释/覆盖说明同步。未引入新的异常路径，CLI 仍把
  `XmnpuError` 输出为结构化 `E_INT8_*`（exit 2、无裸 traceback）。
* `tools/xmnpu_onnx_int8.py` 仅更新 docstring/notes（语义行为不变）。

### 17.3 离线证据（host-only，无设备/adb）

* shuffle 整图：`models/prepared/shufflenetv2_int8.onnx`（prepared sha256
  `dafdc10d6ed267ddd29b8bd6b5a63f9eac8f81fc52209bbc8d25648cac84b20b`）
  API `compile_model(precision="f32", default_batch=1)` → status ok；
  `native_qdq_converted=52`、`int8_native_expanded=189`；展开后 LO 语义
  节点 73,301、最终编译原生节点 81,907；plan **42,089,151 B**，sha256
  `40ed7d3d1346ea96a0f2c5817a335c2e0b774c512fda1c2e78a2a093d590dfdb`。
  编译约 2.1–2.2 s（host），无新 ELF。
* golden 来源：`models/golden/shufflenetv2_int8.ref.npz`（注意实际文件名
  是 `shufflenetv2_int8.ref.npz`，不是 `shuffle.ref.npz`）；`__meta__`
  记录 seed=0、input rule `uniform[-1,1]`、provider
  `ReferenceEvaluator`、golden_source `onnx.reference.ReferenceEvaluator/int32`、
  opset 13→19。输入 `in::input` sha256
  `ac57334788540116659ce7c7946950333b8d7ae7a7a1f1a43ecb3b0e3c8b3408`；
  输出 `out::output` sha256
  `3f13694c3151b054165b1d4b6e9d5d16bc0b587cde527da511e5a58bdb180cdb`。
  注入固定 golden 输入（NHWC 物理布局）后 `GC.interpret(ir, compiled)`
  与 golden 逐位 **0 mismatch**；中间 `v_611`（reduce f32）与语义
  `interpret_buffers` 亦 `exact=True`。
* CLI：`xmnpu_compile.py models/prepared/shufflenetv2_int8.onnx --precision
  f32 --default-batch 1 --json --out ...` exit 0、status ok、plan 同
  sha/size、无 Traceback；`--opt`/`--memplan` 组合（含 `run_reference`）
  仍 status ok 且 `outputs_fnv64` 与基线一致（p3 测试内验证）。
* 负例：对 shuffle 语义 IR 注入 pool `ceil_mode=1`、reduce `axes=[1,2]`、
  concat `axis=0`、split `axis=2`，`lower_graph` 均给
  `E_INT8_OP_UNSUPPORTED`（消息含对应 op 与几何线索）；per-axis QDQ
  API/CLI 仍给 `E_INT8_QDQ_UNSUPPORTED`、CLI exit 2、无 Traceback、
  不生成 `plan.xkg`。
* 测试：`tools/test_xmnpu_int8_graph_compile.py` **11 tests OK**（33.8 s，
  覆盖 shuffle 整图 API+CLI、mobile、QDQ 切片、i8 切片、负例几何、
  per-axis、bundle preflight）；`tools/test_xmnpu_onnx_int8.py` 3/3；
  `tools/test_xmnpu_int8_*.py` 其余全部 rc=0（含 `ops_proto` shuffle
  3416 节点 0 mismatch、`slice --local-only`）；`tools/test_xmnpu_p3_compat.py`
  6 tests OK（73.1 s）；guard 184/184；preflight 65/65；QA 26/26（35.0 s）。

### 17.4 覆盖边界、guard 与真机前置

* 已覆盖整图：`mobilenetv2_int8.onnx`（190,564 节点、102,254,277 B）与
  `shufflenetv2_int8.onnx`（81,907 节点、42,089,151 B）的离线
  compile→plan→interpret，最终输出与 golden 逐位 0 mismatch。
* 形状/属性边界：shuffle 覆盖 QDQ（per-tensor scalar）、QLinearConv、
  QLinearAdd、QLinearMatMul、QGAP、Reshape、Transpose（rank≤5）、Concat/
  Split（rank4 NHWC channel 轴）、MaxPool u8（NHWC、ceil0、dilation1、
  PL 可接受窗口）、ReduceMean（f32 NHWC N=1 axes[2,3] keepdims0）；
  未覆盖项（其他 layout/rank/axis/dtype、非 per-tensor QDQ、ceil_mode=1、
  dilation≠1、ChannelsLast QGAP 等）均给 `E_INT8_*`，不会静默近似或生成
  假 plan。
* 真机/guard：**未触设备、adb、guard、GC/IR/lowering/proto**；没有新增或
  修改 ELF。shuffle plan 42 MB / 81,907 节点含既有 elem、dense_cvt、
  exactconv、quant、pool 等 ELF 引用；真机前仍需由 guard/lead 审核完整
  plan/ELF 清单与执行时间/内存预算，持设备锁并带 `timeout` 做最小单次
  冒烟；当前结论仅为 host 离线编译与仿真逐位通过。

## 18. task-int8-device-gate-fix：exactconv_int8 引用与动态 elem ELF 落盘（kc-ir，2026-12-23 16:45）

背景：`notes/xmnpu-guard-review-int8-device.md` 的 BLOCKING 项——
（1）int8 exactconv 节点引用 stock `exactconv.elf`（f16 内核）而应引用
`exactconv_int8.elf`；（2）`elem_<md5>.elf` 只在 bundle 里物化，`compile_model
--out` 目录没有 plan 引用的动态 elem ELF。按 lead 任务纯离线修复，不触设备/
adb/guard，不 commit。

### 18.1 修改

* `tools/xmnpu_int8_ops_proto.py`：`build_qconv_ir` 的 int8 exactconv 节点显式
  加 `"elf": "exactconv_int8.elf"`（仅此原型 int8 路径；GC 的 f16 默认
  `KX.ELF_NAME` 不变）。
* `tools/xmnpu_compile.py`：
  * `CompileResult` 新增 `elem_elf_path/elem_elf_sha256`、
    `phase_elf_path/phase_elf_sha256`；
  * `compile_model(out_dir=...)` 在写 plan 后调用
    `GC.write_elem_elf(comp, out_dir)`（`comp["elem_configs"]` 非空时）与
    `PH.write_phase_elf(comp, out_dir)`（phase 配置非空时），返回/记录
    `report["elem_elf"]/["phase_elf"]`（文件名、路径、字节、sha256）；
    写失败包成 `E_LOWERING` 带可写目录 hint；两者实现幂等（同内容不重写）。
  * plan 生成逻辑本身未改；`--bundle-dir` 路径仍经
    `export_runtime_bundle` → `bundle/elfs/`。
* `tools/test_xmnpu_int8_graph_compile.py`：
  * 更新 mobile/shuffle/QDQ 切片 frozen plan 的字节数与 sha256；
  * 断言 plan 中 `exactconv_int8.elf` 引用数为 665（shuffle）/ 1342（mobile）、
    不再出现裸 `exactconv.elf`；
  * 断言 `elem_87a4f668.elf`（shuffle）/ `elem_5085be8a.elf`（mobile）
    已写到 out_dir，大小与 sha256 固定；CLI 报告含 `elem_elf`；
  * 新增 `test_out_dir_elem_elf_bundle_and_idempotency`（shuffle 完整图）：
    同一 out_dir 重复编译结果幂等；bundle 导出不冲突；完整图 bundle 预检
    因既有 `kgraph_bundle` 扁平 ELF 冲突走 `bundle_preflight=False`（见 §18.3）。
* `notes/xmnpu-int8-p1d-status.md` §15 同步本记录。

### 18.2 离线证据（host-only，无设备/adb）

先清空输出目录，再分别执行：

```bash
tools/mlvenv/bin/python tools/xmnpu_compile.py \
  models/prepared/shufflenetv2_int8.onnx --precision f32 --default-batch 1 \
  --json --out /tmp/kc_int8_fix/shuffle_out
tools/mlvenv/bin/python tools/xmnpu_compile.py \
  models/prepared/mobilenetv2_int8.onnx --precision f32 --default-batch 1 \
  --json --out /tmp/kc_int8_fix/mobile_out
```

| 模型 | plan.xkg 字节 | sha256 | 节点数 | `exactconv_int8.elf` 引用 | 裸 `exactconv.elf` | 动态 elem ELF |
|---|---|---|---|---|---|---|
| shuffle | 42,092,476 | `bb7f8aa012d4efd2c2d376393d673603dc8b2d490c5ec486409bfbe72077211d` | 81,907 | 665 | 0 | `elem_87a4f668.elf` 92,912 B sha256 `021b58e9cd5000d68bbf937e8ac2dd818be47674330267d6c14965a99b7f3d84` |
| mobile | 102,260,987 | `466f3ebd0379dacf02ccb4c949558807af0f28e88d0dcfb346c7db709f763c39` | 191,531 | 1342 | 0 | `elem_5085be8a.elf` 275,280 B sha256 `22f970a5df4151d79267ac163e0cd951e1cd7a331a73442829c675a00f075e1e` |

相对 task-107 的旧 plan（shuffle 42,089,151 B / `40ed7d3d…`，mobile
102,254,277 B / `54303e13…`），大小恰好各增 5×exactconv 节点数
（+3,325 / +6,710 B），节点数不变；语义还原因无 exactconv 内核变化不变。
out_dir 还含 `compile_report.json`、`ir_v2.json`、`segmentation.json`。

### 18.3 guard、bundle 与回归

guard 严格静态（临时 `--elf-root /tmp/kc_int8_fix/elfroot`：真实目录树含
`artifacts/xmnpu/kernels` 静态 ELF 与上述两个动态 elem ELF；guard 的
`_get_artifact_index` 不跟随目录 symlink）：

```bash
tools/mlvenv/bin/python tools/xmnpu_guard.py plan /tmp/kc_int8_fix/shuffle_out/plan.xkg \
  --summary --elf-root /tmp/kc_int8_fix/elfroot
tools/mlvenv/bin/python tools/xmnpu_guard.py plan /tmp/kc_int8_fix/mobile_out/plan.xkg \
  --summary --elf-root /tmp/kc_int8_fix/elfroot
```

* shuffle：`PASS (strict=True errors=0 warnings=1 infos=0 waived=4604)`
* mobile：`PASS (strict=True errors=0 warnings=1 infos=0 waived=5651)`
* 唯一 warning 均为 `PLAN_LARGE_INSTANTIATE`（81,907 / 191,531 节点超过单次
  instantiate 观测上限 4096；真机 runner 需 `--split-nodes 3000 --no-inspect`
  等分段执行；非阻塞）。
* `--no-waiver` 预期 FAIL：shuffle `errors=4588`，mobile `errors=5635`
  （基线 SHA 豁免/provenance 豁免关闭后 stock policy findings；设备门禁使用
  默认 waived）。
* bundle：完整图 `--bundle-dir` 在默认 `bundle_preflight=True` 下会报既有
  `E_BUNDLE`：bundle `elfs/` 采用扁平 basename，`artifacts/xmnpu/kernels/quant.elf`
  （stock kernel）覆盖了 `artifacts/xmnpu/kernels/quantraw/quant.elf`
  （含 `Quant_Infloat_Scalefloat_Outuint8_t_Gen`），preflight 找不到后者。
  这是 `xmnpu_kgraph_bundle` 既有局限，本任务未改 bundle/guard；
  `--no-bundle-preflight` / `bundle_preflight=False` 导出成功（manifest ok，
  12 个 ELF 含 elem/exactconv_int8）；QDQ 切片 bundle preflight 仍通过。
  如要求完整图默认 preflight，需另开任务修 `materialize_elfs` 的同名冲突。
* 回归（本次全量，host-only）：`test_xmnpu_onnx_int8.py` 3/3 PASS；
  `test_xmnpu_int8_graph_compile.py` 12 tests OK（41.6 s）；其余
  `test_xmnpu_int8_*.py` 全部 rc=0（device 19.7 s、ops_proto PASS 23.9 s、
  qadd/qdq/qgap/qmm/quant_dd/slice/survey 全 PASS）；`test_xmnpu_p3_compat.py`
  6 tests OK（74.4 s）；`test_xmnpu_guard.py` 184/184 PASS；
  `test_xmnpu_preflight.py` 65/65 PASS；`test_xmnpu_compile.py` 28/28；
  `artifacts/xmnpu/qa/run_local_tests.py` 26/26 PASS（35.8 s）。
* 未触设备/adb、未 commit；无新增或修改内核 ELF。真机前仍需 guard/lead 审核
  完整 plan+ELF 清单与时间/内存预算，持设备锁、带 `timeout` 做最小分段冒烟。

## 19. task-int8-b6-quant-token-split（kc-ir，2026-12-23 17:33）：quant.elf / quant_stock.elf 拆分

背景：kc-guard3 复审（B6）——两个 int8 plan 同时引用 `quant.elf` 下
`quant_u8`（`artifacts/xmnpu/kernels/quant.elf`，5,536 B，sha256
`cfe94bbb…`）和 `quant.elf` 下 `Quant_Infloat_Scalefloat_Outuint8_t_Gen`
（`artifacts/xmnpu/quantraw/quant.elf`，35,024 B，sha256 `72771588…`）；
flat 设备 ELF 目录一个 basename 只能放一个，两者互斥。

### 19.1 修复（仅 int8 发射路径）

* `tools/xmnpu_int8_ops_proto.py`：`build_qadd_ir` 的 `stock_quant_f32_u8`
  节点（line 696；任务说明里误写成 QGAP，实际是 QAdd 原型）与
  `build_qconv_ir` 的 `sq_op` 节点（约 line 829）显式
  `"elf": "quant_stock.elf"`；`tools/xmnpu_int8_ops.py` 的 `_build_qgap`
  节点（约 line 440）同样。grep 核对 `tools/` 下只有这 3 个 int8
  stock_quant 发射点；几何/参数/节点数未改。
* `quant_u8` / `quant_i8` 继续使用默认 `quant.elf`（kernels/quant.elf）；
  未改 GC 默认、`STOCK_QUANT_OPS`、guard/bundle/gate。
* `tools/test_xmnpu_int8_graph_compile.py`：更新 frozen plan SHA/大小；新增
  `_plan_elf_kernels`（解析 plan 的 `node` elf/kernel 对）与
  `_assert_quant_tokens`（`quant.elf` 仅 quant_u8、`quant_stock.elf` 仅
  `Quant_Infloat_Scalefloat_Outuint8_t_Gen`，并校验字符串计数）；新增
  `test_quant_elf_token_split_no_flat_basename_conflict`：构造 flat 目录
  （`quant.elf`=kernels/quant.elf sha cfe94bbb…、`quant_stock.elf`=
  quantraw/quant.elf sha 72771588…），断言 kernel 符号互斥，并重编译两个模型
  校验每个 plan 节点的 quant kernel 在对应 flat ELF 中可解析。
  `test_out_dir_elem_elf_and_idempotency` 保留 out_dir/elem 幂等；完整图 bundle
  导出因下述 bundle alias 暂不纳入本测试（QDQ 切片 bundle/preflight 测试保留）。
* 两处 notes：本节与 `notes/xmnpu-int8-p1d-status.md` §16。

### 19.2 新 plan 证据（`/tmp/kc_int8_b6/{shuffle_out,mobile_out}`，host-only）

命令同 §18（`xmnpu_compile.py ... --precision f32 --default-batch 1 --json
--out <clean>`）。新 plan：

| 模型 | plan.xkg 字节 | sha256 | 节点 | `quant.elf` 引用 | `quant_stock.elf` 引用 | `exactconv_int8.elf` | 裸 `exactconv.elf` |
|---|---:|---|---:|---:|---:|---:|---:|
| shuffle | 42,095,110 | `384c8fdbb662a2bda80ad7b132740a701cce56fe0fd00528f0e13bd91144722d` | 81,907 | 19（全 `quant_u8`） | 439（全 `Quant_…`） | 665 | 0 |
| mobile | 102,266,855 | `64cec277d481f07241e83edf8843da26f4374ed8729d4ceb5a5aab35d72e3fa0` | 191,531 | 1（全 `quant_u8`） | 978（全 `Quant_…`） | 1342 | 0 |

相对 §18：shuffle +2,634 B（=439×6）、mobile +5,868 B（=978×6）。
`quant_stock.elf`（15 B）比 `quant.elf`（9 B）长 6 B，故每个 stock_quant 节点
实际 +6 B（不是估算的 +7 B）。节点数/几何不变；动态 elem 与 exactconv_int8
不变（`elem_87a4f668.elf` 92,912 B sha256 `021b58e9…`，`elem_5085be8a.elf`
275,280 B sha256 `22f970a5…`）。

### 19.3 guard / bundle / 回归

* guard elfroot `/tmp/kc_int8_b6/elfroot`：从 §18 的 elfroot 删掉旧的
  `kernels/quant.elf` 与 `quantraw/quant.elf` 两份，在 flat 根目录放入真实
  文件 `quant.elf`（=kernels/quant.elf）与 `quant_stock.elf`
  （=quantraw/quant.elf），其余 artifact 同 §18。严格：
  * shuffle：`PASS (strict=True errors=0 warnings=1 infos=0 waived=4604)`；
  * mobile：`PASS (strict=True errors=0 warnings=1 infos=0 waived=5651)`；
  * 唯一 warning 仍为 `PLAN_LARGE_INSTANTIATE`（81,907 / 191,531 节点超单次
    instantiate 上限，真机需分段）；
  * `--no-waiver`：shuffle FAIL errors=4588，mobile FAIL errors=5635（与 §18
    相同，预期）。
  * guard 的 `KNOWN_ELF_ALIASES` **无需修改**：staged elfroot 按 basename 即可
    解析；若用 artifacts 根目录直接解析则需另加映射（见下）。
* **bundle 仍需 lead/后续裁决（本任务未改 bundle/guard/gate）**：
  `xmnpu_kgraph_bundle._static_elf_candidates` 只含 `convSplitHW.elf` 别名，
  完整 shuffle/mobile 用 `--bundle-dir`（即使 `bundle_preflight=False`）
  现在会报 `[E_BUNDLE] runtime bundle is not runnable: missing ELF(s):
  quant_stock.elf`。需在 bundle 加 alias
  `"quant_stock.elf": artifacts/xmnpu/quantraw/quant.elf`（pack 后 flat
  `elfs/` 中同时放 `quant.elf`←kernels/quant.elf 和 `quant_stock.elf`←
  quantraw/quant.elf；后者 SHA 72771588 已在 guard `BASELINE_ELF_SHA256`）。
  QDQ 切片 bundle preflight 测试仍通过。
* 回归（2026-12-23 17:40–17:44，host-only）：`test_xmnpu_onnx_int8.py` 3/3；
  `test_xmnpu_int8_device.py` rc=0；`test_xmnpu_int8_graph_compile.py` 13 tests
  OK（49.0 s）；其余 `test_xmnpu_int8_*.py` 全 rc=0（ops_proto PASS、qadd 6、
  qdq 6、qgap 5、qmm 5、quant_dd PASS、slice `--local-only` LOCAL PASS、
  survey 8）；`test_xmnpu_p3_compat.py` 6 tests OK（73.8 s）；
  `test_xmnpu_guard.py` 184/184；`test_xmnpu_preflight.py` 65/65；
  `test_xmnpu_compile.py` 28/28；`artifacts/xmnpu/qa/run_local_tests.py`
  26/26 PASS（36.4 s）。未触设备/adb，未 commit。
* 限制/待办：bundle alias 由 lead/kc-guard3 决定是否跟进；gate 脚本 pins 与
  复审由 lead/kc-guard3 接续。真机前仍需 guard/lead 审核、持锁、`timeout`
  与分段执行。
* **lead 跟进（17:43–17:50）**：`quant_stock.elf` 名称别名已加入
  `tools/xmnpu_guard.py` `KNOWN_ELF_ALIASES`（进而进入 preflight
  `PINNED_ELF_ALIASES`）、`tools/xmnpu_kgraph_bundle.py` 与
  `tools/xmnpu_e2e_model.py` 的 `_static_elf_candidates`，映射
  `artifacts/xmnpu/quantraw/quant.elf`；非 waiver。bundle 导出实测通过
  （`/tmp/lead_shuffle_bundle`：`elfs/quant.elf` cfe94bbb… +
  `elfs/quant_stock.elf` 72771588…，只有 217 KB 级 ELF，plan 42,095,110 B）；
  测试 guard 184/184、preflight 65/65、bundle 53 passed、e2e 27/27、
  graph_compile 13/13。gate 脚本 pins/复审仍待 kc-guard3。

## 20. 2026-12-23 18:15–18:27 任务 int8-memplan：int8 整图 memplan 接入与候选 plan

* `tools/xmnpu_compile.py::compile_model` 的 `memplan`（`--memplan`）与
  `memplan_regions` 在 `GC.compile_graph` 之后调用
  `xmnpu_memplan.plan_memory(comp, apply=True, regions=...)`；int8 整图在
  `quant_route` 中同样经过该点，因此 CLI/API `--memplan` 已直接适用于
  shuffle/mobile int8 整图，无需在 `lower_graph` 或 `xmnpu_int8_ops` 增加分支
  （本任务未改 tools 代码）。
* 已保留旧候选为同目录 `plan.nomemplan.xkg`，并写入新候选：
  `artifacts/xmnpu/int8_full/plans/shuffle/plan.xkg`
  （47,307,663 B，sha `f8888f3903e4d9f2b474a5b8879d737f98487eca37ed94a39b642d3af06daac9`，
  buf 2,023 / subbuf 130,837 / node 81,907 / edge 257,061）与
  `artifacts/xmnpu/int8_full/plans/mobile/plan.xkg`
  （113,167,840 B，sha `57a0437ff5046bb1145899b71aa8d980e7173fdf69fd3199736b10990e8865e0`，
  buf 4,371 / subbuf 311,505 / node 191,531 / edge 561,085）。生成命令、memplan
  saved bytes、guard/预算/语义风险与回归见
  `notes/xmnpu-int8-p1d-status.md` §18。
* host 验证：`GC.interpret` 对 memplan 编译对象与 golden 输入逐位 0 mismatch（shuffle
  与 mobile，plan sha 与 `comp["plan"]` 一致）；guard strict errors=0（各 1 条
  `PLAN_LARGE_INSTANTIATE` advisory）；graph_compile 13/13、onnx_int8 3/3、
  p3_compat 6/6、QA 26/26 全通过。未触设备/adb、未改 guard/gate pins、未 commit。

## 21. 2026-12-25（ice/int8-reduce-keepdims）：reduce_mean_f32 keepdims=1 小步增量

目标：在现有已验证域上让 `reduce_mean_f32` native lowering 支持 `keepdims=1`（仅 N=1、f32、NHWC rank4、axes=[2,3]）；`keepdims=0` 行为不变；不改 ELF/guard/GC/lowering/device。

### 21.1 代码变更

- `tools/xmnpu_int8_ops.py::_build_reduce_mean()`：`keepdims` 由仅允许 0 放宽为允许 `{0,1}`（其它值仍 `E_INT8_OP_UNSUPPORTED`）。输出契约按 keepdims 分支：
  - `keepdims=0`（原行为）：输出逻辑形状 `[1,C]`，layout `NC` 或 `logical`（物理同 `[1,C]`）。
  - `keepdims=1`（新增）：输出逻辑形状 `[1,C,1,1]`，layout 必须 `NHWC`（物理 `[1,1,1,C]`，与 keepdims=0 同一 flat C 元素缓冲）。不支持的 shape/layout 给 `E_INT8_OP_UNSUPPORTED`（含 keepdims 值）。
- 计算核心不变：49 个逻辑平面 `copy2d` + 48 次 `tile_add_f32` 顺序累加 + 14 个 `tile_*` 精确 `/N`（simple2/DD 配方），最后 `_flat_copy_nodes(q,"out","f32",C)`。`keepdims` 只影响输出 meta 校验，不影响数值路径。
- `tools/test_xmnpu_int8_graph_compile.py`：新增 `Int8QdqGraphCompileTests.test_reduce_mean_keepdims1_native_compile_and_interp`（构造 [1,3,2,4] f32 语义 IR，keepdims=1/axes=[2,3]；核对 `xmnpu_onnx_int8.interpret_ir` 与 NumPy `np.mean(..., keepdims=True)` 在 1e-6 内一致；`I8OPS.lower_graph` 展开后经 `GC.compile_graph/interpret` 输出 shape=[1,3,1,1]，与 NumPy/ref 在 1e-6 内一致，且与 builder 同款 sequential-sum+exact-/N 配方逐位 `assert_array_equal`）；新增 `test_reduce_mean_keepdims1_negative_cases`（keepdims=0 正控、keepdims=1 错 shape/layout、keepdims=2、keepdims=1+非 batch=1 均 `E_INT8_OP_UNSUPPORTED`）。

布局确认（本地）：`xmnpu_onnx_int8._layout_of([1,1280,1,1])=='NHWC'`，`_phys_shape([1,1280,1,1],'NHWC')==[1,1,1,1280]`；keepdims=0 `[1,1280]` -> `NC` `[1,1280]`。语义解释器 `interpret_ir` 对 keepdims=1 NHWC rank4 返回逻辑 `[1,C,1,1]`（已用合成 case 核对）。

### 21.2 证据（host-only）

环境：`/tmp/free_eval/ice_int8_keepdims`，分支 `ice/int8-reduce-keepdims`，基线 `6778e1b`；`tools/mlvenv/bin/python`。

| 命令 | 结果 |
|---|---|
| `python -m py_compile tools/xmnpu_int8_ops.py tools/test_xmnpu_int8_graph_compile.py` | PASS |
| `python -m unittest tools.test_xmnpu_int8_graph_compile.Int8QdqGraphCompileTests.test_reduce_mean_keepdims1_native_compile_and_interp tools.test_xmnpu_int8_graph_compile.Int8QdqGraphCompileTests.test_reduce_mean_keepdims1_negative_cases` | `Ran 2 tests ... OK` |
| `TMPDIR='/vol1/1000/DeepSeek 工作区/小米Pad项目/.tmp_keepdims_test' python tools/test_xmnpu_int8_graph_compile.py` | `Ran 16 tests in 48.804s OK`（2 个预置 golden npz 由共享 repo golden 临时 symlink；测试后已删除 symlink 与 TMPDIR；stderr 有预置 ResourceWarning unclosed file） |
| `python tools/test_xmnpu_onnx_int8.py` | `3/3 PASS`（含 reduce_mean keepdims=0） |
| `python tools/test_xmnpu_int8_ops_proto.py` | PASS（shuffle/reduce/maxpool/qadd/qconv 全 0 mismatch） |
| `python tools/test_xmnpu_int8_survey.py` | `Ran 8 tests ... OK` |
| `python -m unittest tools.test_xmnpu_int8_qdq tools.test_xmnpu_int8_qadd tools.test_xmnpu_int8_qgap tools.test_xmnpu_int8_qmm` | `22 OK` |
| `python tools/test_xmnpu_int8_quant_dd.py` | PASS |
| `python tools/test_xmnpu_int8_slice.py --local-only` | `LOCAL PASS` |
| `TMPDIR='/vol1/1000/DeepSeek 工作区/小米Pad项目/.tmp_keepdims_test' python artifacts/xmnpu/qa/run_local_tests.py` | `17/26 PASS, total 12.0s`；9 FAIL 均为该 worktree 缺少本地 fixture/runner（`tools/fsr4/tests/fsr4_ref_64x40_seed0.npz`、`tools/npu/out/xmnpu_kgraph_run` 等），非本改动引起；与 §20 同类环境缺口 |

未运行（按要求/环境）：`tools/test_xmnpu_int8_device.py`、`tools/test_xmnpu_int8_full_device.py`（设备/adb）；未跑设备。

### 21.3 数值/布局限制

- 支持域仍严格：`f32`、NHWC rank4 输入、`N=1`、`axes` 规范化后精确 `[2,3]`、`keepdims in {0,1}`。其它情况继续 `E_INT8_OP_UNSUPPORTED`。
- keepdims=1 输出必须是 `[1,C,1,1]/NHWC`（物理 `[1,1,1,C]`）；keepdims=0 仍 `[1,C]/NC|logical`。不接受其它 layout/shape 组合，避免 silent buffer 错配。
- 数值口径沿用 §11/§13/17：native 是顺序累加 + 精确 `/N`（simple2/DD）；语义解释器 `interpret_ir` 走 `np.mean`。两者对本用例在 `atol=1e-6` 内一致，且 native 与 builder 配方逐位一致；不声称对任意 contiguous NCHW `np.mean` 逐位一致（见 §17.1 说明）。
- 未改 GC/lowering/ELF/guard/device；未扩展到 keepdims=1 的其它 axes/rank/N>1/非 f32，也未声明真实模型端到端覆盖。
