# P1 ONNX importer v2：LayerNormalization 分解说明

## 支持范围

- ONNX `LayerNormalization`（opset 13–17，静态 shape）。
- 输入：`X` + 必需 `Scale`，可选 `B`（2..3 个输入）。
- 属性：`axis`（默认 -1）、`epsilon`（默认 1e-5，必须有限且 >0）、`stash_type`（默认 1，仅接受 1）。
- dtype：浮点（仅 f16/f32；f64 在 LayerNormalization 路径被 `_require_dtype(..., ("f16","f32"))` 拒绝）；`Scale`/`B` dtype 必须与 `X` 一致，shape 必须可广播到 `X`。
- 输出：单输出 `Y`（shape/dtype 与 `X` 相同）。ONNX 的 `Mean`/`InvStdDev` 额外输出在 v1 不支持，导入时 `E_ATTR_VALUE`。

## stash_type 语义（ONNX reference）

- `stash_type` 默认值为 **1**；reference 实现仅支持 `stash_type == 1`，其他值 `NotImplementedError`。
- `stash_type=1`：stage 1（Mean/Sub/Mul/ReduceMean/Add/Sqrt/Div）全部在 **float32** 计算；
  归一化结果再 **cast 回 X.dtype**，之后 `Scale`/`B` 按 X.dtype 计算。
- 本实现：`stash_type != 1`（含 0/2）一律 `E_ATTR_VALUE`；省略属性按 1 处理。

## dtype / cast 流程

1. 若 `X.dtype == f16`，先 `Cast X -> f32`（`_ln_x32`）；f32 输入直接使用原值。
2. stage 1 全部节点 dtype 为 `f32`：`ReduceMean`（mean）、`Sub`（diff）、`Mul`（sq）、`ReduceMean`（var）、`Add`（var+eps）、`Sqrt`、`Div`（1/std）、`Mul`（diff*inv_std）。
3. `Cast` 归一化结果 `f32 -> X.dtype`（`_ln_norm`）；f32 输入为恒等/别名。
4. `Mul(norm, Scale)`、可选 `Add(..., B)` 全部在 `X.dtype`。
5. `epsilon` 与常数 `1.0` 为 f32 常量。

## 算子分解（动态输入）

```
ReduceMean(x32, axes=[axis], keepdims=1) -> mean (f32)
Sub(x32, mean) -> diff (f32)
Mul(diff, diff) -> sq (f32)
ReduceMean(sq, axes=[axis], keepdims=1) -> var (f32)
Add(var, eps_f32) -> var_eps (f32)
Sqrt(var_eps) -> std (f32)
Div(1.0_f32, std) -> inv_std (f32)
Mul(diff, inv_std) -> norm32 (f32)
Cast(norm32 -> X.dtype) -> norm
Mul(norm, Scale) -> scaled
Add(scaled, B) -> biased   # B 可选
Identity(biased or scaled) -> Y
```

## 常量折叠

- 当全部输入为常量且 `fold_constants=True`，直接按 ONNX reference 的 f32 stage1 + cast-back + Scale/B 计算输出并写入常量，不生成上述图节点（与动态路径数值语义一致；累加顺序为 `sum/count`，与 reference 一致）。
- `fold` 不作为 lowering 输入；仅用于导入期常量折叠。

## P1 lowering 限制（如实记录）

- P1 lowering 中 `Cast f16<->f32` 为别名（内部计算始终按 f16），因此 **即使 IR 声明 f32 stage1，实际 lowering 仍按 f16 计算**，不满足 f32 累加精度；这是当前 lowering 的限制，不是 IR 语义。
- LayerNormalization 分解依赖的两个能力在 P1 lowering 中**不支持**：
  1. `ReduceMean` 不支持对通道轴（rank≥2 的最后一维 / C 轴）做归约；支持的是空间轴与 batch 集合。
  2. 元素级算子 lowering 不支持非恒定操作数的广播（例如 `Sub(x[N,C], mean[1,C])`），要求操作数 shape 与输出一致。
- 因此 **标准 LayerNormalization（axis=-1/C）在当前 P1 lowering 下无法端到端 interpret**；导入器 IR 与常量折叠路径已验证。要支持 lowering，需要增强 ReduceMean 通道轴归约与元素级非恒定广播（或在 lowering 前插入显式 Expand/Tile），本任务未做，避免硬造。

## 已验证

- `tools/test_xmnpu_ir.py`：35/35 PASS（含本次修改后）。
- `tools/test_xmnpu_lowering.py`：本分支运行 279 PASS / 12 FAIL；失败均为缺失 ELF bundle / TileIR 后端环境问题，与 LayerNormalization 无关。
- 手动探针：stash_type 默认/显式 1 接受；0/2 拒绝；缺 Scale、多输出、不可广播 Scale/B 报错；f32/f16、rank2/3/4、axis=-1/0/1、有/无 bias 的 const 模型与 ONNX Runtime 对照 max_abs ≤ ~2 ULP（f16，ORT 与 reference 本身存在 1–2 ULP 差异）。
- py_compile 通过。

## 复现命令

```bash
cd /tmp/free_eval/beam_frontend_v2
tools/mlvenv/bin/python -m py_compile tools/xmnpu_onnx_importer.py
tools/mlvenv/bin/python tools/test_xmnpu_ir.py
```

## 未做 / 未设备验证

- 未修改 P1 lowering；未运行设备/adb/NPU。
- 未将 LayerNormalization 纳入 lowering 端到端 numerical 门禁（因 lowering 阻塞）。
PY