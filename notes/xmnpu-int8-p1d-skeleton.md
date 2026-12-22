# xmnpu int8 量化图 P1-d 语义 lowering 骨架（task-79 / task-83，kc-asm）

日期：2026-12-22 10:00（Asia/Shanghai）。新文件（冻结窗口内允许）：
- `tools/xmnpu_onnx_int8.py` — `lower_int8_graph` + `interpret_ir`
- `tools/xmnpu_int8_ops.py` — `OPS`、`compile_node`（拒绝，E_INT8_COMPILE_NOTIMPL）、`interpret_node`
- `tools/test_xmnpu_onnx_int8.py` — 两模型本地 golden 对拍
- `notes/xmnpu-int8-p1d-skeleton.md`（本文）

## 1. 当前结论（已验证）

- 两 int8 模型（`models/prepared/mobilenetv2_int8.onnx`、`shufflenetv2_int8.onnx`）通过
  `xmnpu_onnx_importer.import_onnx` → `xmnpu_lowering.lower_graph(g, precision="f32")`
  → `xmnpu_onnx_int8.lower_int8_graph` → `interpret_ir` 与 `models/golden/*.ref.npz`
  **逐位一致（max_abs=0，0/1000 mismatch）**，无 NaN：
  - mobile：69 nodes，解释 423ms（lower 14ms）
  - shuffle：189 nodes，解释 190ms（lower 9ms）

  命令：`tools/mlvenv/bin/python tools/test_xmnpu_onnx_int8.py`
  输出：`xmnpu_onnx_int8 tests: 2/2 PASS`

- `lower_graph` 路由已由 kc-ir 落盘：`needs_int8_lowering(g, precision="f32")` 命中 Q/DQ/QLinear*，
  `lower_graph(... precision="f32")` 动态调用 `xmnpu_onnx_int8.lower_int8_graph`（f16 路径不变）。
- **没有**生成假 plan、没有修改既有 tools 文件（P4 真机队列冻结期间）。设备未触碰。
- 设备编译路径尚未实现：`compile_node` 明确抛 `E_INT8_COMPILE_NOTIMPL`；GC 中注册该 hook
  需等冻结窗口结束后做最小 hunk（import + compile/interpret 分派）。

## 2. Legacy IR schema（`xmnpu_int8_semantic_v1`）

```
legacy_ir = {
  "inputs": [{"name": buf, "bytes": n, "init": "in"|"hex:<...>"}],   # GC 风格
  "nodes":  [{"op": ..., "name": "", "in": [bufs], "out": buf, "attrs": {...}}
             | {"op":"split_f32", ..., "outs":[bufs], ...}],
  "outputs": [buf],
  "buffers": {buf: {"dtype","shape"(logical),"physical_shape","layout","role","logical_name","init"}},
  "schema": "xmnpu_int8_semantic_v1",
}
io_layout = {
  "inputs": {name: {buffer,dtype:"f32",dtype_in,logical_name,logical_shape,
                    logical_layout:"NCHW"|"NC",physical_shape,physical_layout:"NHWC"|"NC",
                    channel_pad: C, channel_logical: C, direction:"input"}},
  "outputs": {name: {buffer,dtype:"f32",...}},
  "internal_layout":"NHWC","internal_dtype":"f32","channel_align":1,
  "logical_layout":("NCHW/NC","rank4: ONNX NCHW; rank2: NC"),
  "physical_layout":("NHWC/NC","rank4: [N,H,W,C]; rank2: NC"),
  "precision":"f32","lowering":"int8_semantic_p1d",
}
```

- 外部 IO 为 f32（NCHW/NC 逻辑 ↔ NHWC/NC 物理）；所有中间激活 dense NHWC/NC（不补通道、`channel_align=1`）；
  秩 5 的 float shuffle 中间量按逻辑 NCHW 存储（layout `logical`），直到 Reshape 回 rank4 再转 NHWC。
- 权重/常量 buffer：`role="const"`, `init="hex:..."`，逻辑形状（如 OIHW i8、`[OC]` i32 bias、per-OC f32 scale）。

### 语义节点（8 类 + float layout 节点）

| legacy op | 对应 ONNX/来源 | 语义（ReferenceEvaluator 精确） |
|---|---|---|
| `qconv_i8` | QLinearConv | `X=x.astype(i32)-xzp`; `W=w.astype(i32)-wzp`; `res=_conv_implementation(X,W,B,auto_pad,dilations,group,kernel_shape,pads,strides).astype(i32)`; per-OC w_scale expand_dims (0,2,3); `R=res*(xs*ws/ys)`; `R+=yzp`; clip(0..255/-128..127); `np.round(R).astype(u8/i8)` |
| `qlinear_add_u8` | com.microsoft QLinearAdd | int64 去 zp；`r=(a64*f64(As)+b64*f64(Bs))/f64(Cs)+f64(Czp)`；`np.rint`→clip→dtype |
| `qgap_u8` | QLinearGlobalAveragePool | `xf=(x_f64-xzp)*xs`; mean over spatial f64；`/ys+yzp`；rint→clip→dtype（channels_last=0） |
| `qlinear_matmul_u8` | QLinearMatMul | int32 matmul（去 zp）；`D=np.rint(C*(as*bs/ys))`；`D+=yzp`；clip→yzp dtype |
| `quant_u8_f32` | QuantizeLinear | `x/scale` f32；`np.rint().astype(i32)+zp`；clip→u8/i8；支持 scalar/axis broadcast |
| `dequant_u8_f32` | DequantizeLinear | `(x.astype(f32)-zp)*scale` f32 |
| `maxpool_u8` | MaxPool | NCHW 逻辑；pad 值 dtype 最小（u8=0）；k3 s2 p1、ceil_mode=0（dilations 仅 [1,1]） |
| `reduce_mean_f32` | ReduceMean | 逻辑 NCHW `np.mean(axis=axes, keepdims=...)`，f32 输出 |
| `reshape_f32` / `transpose_f32` / `concat_f32` / `split_f32` | float 子图 | 逻辑 NCHW 上原生 numpy 语义；输出按 rank 转 NHWC/NC |

`split_f32` 是多输出节点（`outs` 列表）；其余单输出 `out`。输入常量名不参与运行（`interpret_ir` 从 buffers hex 解出）。

## 3. 解释器与验证

- `interpret_ir(legacy_ir, feeds)`：`feeds` 键为逻辑输入名（`input`），值 f32 NCHW/NC；返回逻辑输出名→数组。
- 内部逐节点：逻辑 NCHW ↔ 物理 NHWC 转换基于 `buffers[buf].layout/shape`（rank4 NHWC、rank2 NC、rank5 logical）。
- `interpret_node(nd, env, metas)`：单节点 hook（GC `interpret` 环境为 numpy 数组时可用）。
- `interpret_gc(ir, compiled)`：GC `interpret(ir, compiled)` 的整图 hook。按 e2e 注入方式读取
  `ir["inputs"]` 中的 `init=hex:<physical bytes>`（f32 NCHW 输入的物理 NHWC 字节），跑物理 typed buffer，
  输出返回 GC 风格 uint8 buffer；host 模拟注入实测 mobile/shuffle 均逐位一致（max_abs=0）。
  GC 预展开器（LO/PL/XOPS `expand_ir`）对 semantic IR 无改动（节点数保持 69/189）。
- QConv 依赖 `onnx.reference.ops.op_conv._conv_implementation`（工具 venv 已装 onnx），与 golden 生成参考一致；
  `test_xmnpu_onnx_int8.py` 带 `--verify` 额外逐位断言。

## 4. 与 kc-ir / kc-elem 的接口

- kc-ir：`lower_graph(g, precision="f32")` 已返回本模块 LoweringResult；本地对照可直接：
  ```python
  res = xmnpu_lowering.lower_graph(g, precision="f32")
  y = xmnpu_onnx_int8.interpret_ir(res.legacy_ir, {"input": x})
  ```
- 设备编译：**按 lead 方案 A 明确拒绝**（`E_INT8_COMPILE_NOTIMPL`，`compile_node` 抛普通 `XmnpuError`，
  非 `SystemExit`），不得把语义 IR 当 plan 跑；
  当前 Stage A 验收为 importer→lowering→golden 对拍。
- GC 接线已于 2026-12-22 10:21 按 lead GO 落盘（冻结解除后）：`xmnpu_graph_compiler.py` 加
  `import xmnpu_int8_ops as I8OPS`、compile 循环首 `if op in I8OPS.OPS: I8OPS.compile_node(nd)`、
  interpret 预展开后 `if any(nd.get("op") in I8OPS.OPS ...): return I8OPS.interpret_gc(ir, compiled)`；
  `xmnpu_compile.py` 在 `except Exception` 前加 `except XmnpuError as exc:`，仅对
  `str(exc.code) == "E_INT8_COMPILE_NOTIMPL"` 原样上抛（其余包 `E_LOWERING`）。
  - `GC.compile_graph` 对 semantic IR 明确拒绝，首 node 报
    `[E_INT8_COMPILE_NOTIMPL] op=quant_u8_f32 ...`，不分配 plan/buf、无假 plan；
  - `GC.interpret(ir, compiled)` 走 `interpret_gc`，GC 预展开器不改语义 IR；
  - e2e `--local-only` 预期在 compile 失败（blocked E_INT8_COMPILE_NOTIMPL，不触设备）。
  - 回归（10:25）：`test_xmnpu_onnx_int8.py --verify` 2/2 PASS；`test_xmnpu_compile.py` 28 passed
    0 failed；`test_xmnpu_lowering.py` 99 passed 0 failed；`artifacts/xmnpu/qa/run_local_tests.py`
    26/26 PASS（37.1s）。mobile/shuffle `xmnpu_e2e_model --local-only --no-report` 均报
    `blocker[compile] E_COMPILE_ERROR: XmnpuError: [E_INT8_COMPILE_NOTIMPL] op=quant_u8_f32 ...`。

## 5. 限制 / 未决

- 仅覆盖两模型实际出现的算子集合；其他 ONNX 量化算子（QLinearSigmoid/Concat 量化、QLinearGlobalAveragePool
  channels_last=1、MaxPool ceil_mode=1、per-channel QDQ vector scale、动态 shape/attr）未实现或 strict 拒绝。
- float layout 仍为语义节点（`reshape/transpose/concat/split_f32`），尚未展开成 `copy2d` 序列（P1-d 第二阶段）。
- per-channel QMask 等未测；QConv 支持 group=1/深度可分离/任意 group（走 ReferenceEvaluator group 卷积）、
  per-channel w_scale；u8/i8 输出、u8 非零 zp。
- 设备执行路径（新 qconv/dwconv int8 内核、TMA/stock/exactconv 展开、性能优化、编译时连段/内存规划）未实现，
  等 lead 解冻并给后续阶段范围。
