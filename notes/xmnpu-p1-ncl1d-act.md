# P1 rank-3 NCL（1-D）逐点激活链路主机 lowering 补齐

> 分支 `qwen/relu-ncl1d`，基线 `1422979`（Qwen BN1d 分支 = R86 基线 + BN1d，不含 R87 GlobalMaxPool1d）。
> 仅主机/离线，不触设备/adb/su/NPU，不 push。本文记录范围、实现、精度、限制与测试证据。
>
> **集成（Round 89）**：仅 cherry-pick `qwen/relu-ncl1d@3a80c6c` 单提交（父 `1422979`；未 pick 已存在于 main `7d8db32` 的 `1422979`）到 main `27dee4b`（Round88，已含 R87 `GlobalMaxPool` 与 R88 `BatchNormalization`）；与 R87/R88 **自动合并无冲突**，提交 `ac2968b`；diff vs `27dee4b` 为 **3 files +630/-31**。集成后 `_init_state` rank-3 `ncl_lift` 消费者保持**七者**（`Conv`/`ConvTranspose`/`MaxPool`/`AveragePool`/`GlobalAveragePool`/`GlobalMaxPool`/`BatchNormalization`），R84–R88 行为保留；本文行号以集成后为准（`_lower_elementwise` :1958、`_lower_neg_abs` :2111、`_lower_relu` :2524、`_lower_clip` :2576、`_lower_leakyrelu` :2615、`_f32_activation_layout` :2639-2744、`_ready_after_f32_activation` :2746-2764、`_lower_hardsigmoid` :2782、`_lower_hardswish` :2832）。下游 §8 原“未来集成”表述保留为分支历史计划。

## 1. 背景与问题

rank-3 NCL 图上的 Conv1d / CT1d / Pool1d / GAP1d / BN1d 输出 ready 是 `ncl1d` lifted 表示
（物理 rank-4 `[N,1,L,Cp]`，逻辑 `[N,C,L]`）。而 `_lower_elementwise` / `_f32_activation_layout` /
`_broadcast_nonconst` 的 exact 布局匹配要求 rank 一致，导致 **BN1d→Relu、Conv1d→Relu 等 rank-3 NCL
逐点链失败**（Qwen BN1d 报告记录的已知限制）。本任务补齐该缺口，属 P1 1-D 模型重要一环。

## 2. 范围

- **Stage A（必做，已完成）**：`Relu` 支持 rank-3 NCL 输入/输出。X、Y 均为逻辑 `[N,C,L]`、物理
  `[N,1,L,Cp]`；N≥1、f16、静态 shape。覆盖链：`Conv1d→Relu`、`MaxPool1d→Relu`、`AveragePool1d→Relu`、
  `GlobalAveragePool1d→Relu`、`BatchNormalization1d→Relu`（前驱 ready 为 ncl1d lifted rank-4 或 rank-3 GAP）。
- **Stage B（可选，已完成，改动小且安全）**：`Add/Sub/Mul` 在两个 rank-3 NCL 张量之间、一个 rank-3 NCL
  与**标量**常量广播之间（Round 90 起另支持常量 `[C,1]`/`[1,C,1]` 通道偏置广播，见 `notes/xmnpu-p1-ncl1d-bcast.md`）；NCL 位置/批次广播仍未实现，fail-closed。
- **不做**：不重写整个元素级布局框架；保持 rank2 / rank3 NLC / rank4 NCHW 及其它算子行为不变；不新增
  ELF/kernel/runtime/plan ABI；不改 `xmnpu_ir.py`/guard/importer 行为；不改主仓/其他 worktree/README/SDK/docs/阈值/默认行为。

## 3. 实现（`tools/xmnpu_lowering.py`，+156/−31）

### 3.1 `_f32_activation_layout`（rank-3 分支加 ncl1d 检测）
- rank-3 时先 `_ensure_ready(inp)`；若 `r0.get("ncl1d")` 为真，按 **NCL** 分解 `N,C,L`（否则维持原 NLC
  `N,L,C`），`Cp=_align(C)`、`rows=N*L`、`ncl1d=True`。
- 校验：`ncl_logical_shape == out_shape`；rank-4 几何 `(N,1,L,C,Cp)`；rank-3 GAP 几何 `(N,1,1,1,C,Cp)`
  （仅当 L==1 合法）。不匹配抛 `E_LOWERING`。
- 返回值由 13 元组扩为 **14 元组**（末位 `ncl1d`）。

### 3.2 `_ready_after_f32_activation`（加 `ncl1d: bool = False` 关键字）
- `ncl1d=True` 时写 rank-4 lifted ready：`{"rank":4,"N","H":1,"W":L,"C","Cp","logical_shape":(N,C,1,L),
  "ncl1d":True,"ncl_logical_shape":out_shape}` 并 return；否则维持原逻辑。

### 3.3 激活 caller 传 `ncl1d`
`_lower_neg_abs`、`_lower_relu`、`_lower_clip`（含无界 passthrough 对 ncl1d 写 rank-4 lifted）、
`_lower_leakyrelu`、`_lower_hardsigmoid`、`_lower_hardswish` 均解包 14 元组并传 `ncl1d=ncl1d`。
Unary 激活沿用既有 f16 原语（`tile_relu_f16` 等），仅布局/ready 适配，**未新增内核**。

### 3.4 `_lower_elementwise`（rank-3 NCL 上下文）
- 预扫描 `ncl1d_ctx`：rank-3 且任一非 const operand 的 ready 带 `ncl1d` → 按 NCL 分解 `N,C,L`。
- const 广播：标量常量、Round 90 起 `[C,1]`/`[1,C,1]` 通道偏置（helper `_ncl1d_const_bias_buf`）支持；其余非标量（位置/批次）广播 **fail-closed** `E_LOWERING`/`E_SHAPE_INFER`。
- ncl1d operand 直接 `buf` + 几何校验（rank-4 / rank-3 GAP）；非 ncl1d operand 抛 `E_LOWERING`
  「mixed NLC/NCL layout」。输出 ready 写 rank-4 lifted ncl1d。

### 3.5 fail-closed 语义
不支持组合一律抛清晰 `E_*` 错误，不静默截断/错布局：rank-5 → `E_LOWERING`（unsupported activation rank）；
f64/f32 compile、动态 shape、NLC/NCL 混用、广播不支持形状 → `E_LOWERING`/`E_SHAPE_INFER`/`E_DTYPE`。

## 4. 精度

- 对拍口径：独立 numpy fp32 参考 + `GC.interpret`，f16 容差 `atol=2e-2`（与 conv1d/bn1d 测试一致）。
- 实测最大误差（`tools/test_xmnpu_onnx_ncl1d_act.py`，23 例全过）：
  - Conv1d→Relu：≤0.007004（N=2 C=8 L=6 最大）
  - MaxPool1d→Relu：≤0.000806；AveragePool1d→Relu：≤0.000472
  - GAP1d→Relu：≤0.000199；BN1d→Relu：≤0.001587
  - Stage B：Conv1d→Relu→Add(标量) 0.007438；Conv1d+Conv1d 0.004479；Conv1d→Sub(标量) 0.004927；
    Conv1d→Mul(标量) 0.009853
- 全部 < 2e-2，符合 f16 逐点/激活累加口径。

## 5. 限制 / 已知边界

- **通道偏置 `[C,1]`/`[1,C,1]` 已支持（Round 90 补齐）；其他非标量广播（NCL 位置/批次广播等）未实现**：
  `Add/Sub/Mul` 支持标量常量广播、双 ncl1d 张量与通道偏置常量广播；其余非标量常量广播 fail-closed
  （shape inference 或 lowering 拦截）。
- **rank-5 / f64 / f32 compile / 动态 shape / NLC-NCL 混用**：fail-closed，清晰 `E_*` 错误。
- GAP1d→Relu 仅支持 L==1（GAP 输出天然 `[N,C,1]`）。
- 未新增 ELF/kernel/runtime/plan ABI；未改 importer/guard/`xmnpu_ir.py`。
- 主机/离线验证，**待真机验证**（本任务不触设备）。
- 预存在的 `RuntimeWarning`（dense f32→f16 cast overflow / invalid-value-in-multiply）在 bn1d/gap1d
  基线中即出现，非本改动引入。

## 6. 测试证据

新增 `tools/test_xmnpu_onnx_ncl1d_act.py`（自包含，独立 numpy fp32 参考 + GC interpret 对拍）：
- **正例 20**：Conv1d→Relu（N=1/2、奇偶 L、C=1/5/8 对齐）、MaxPool1d→Relu、AveragePool1d→Relu、
  GAP1d→Relu、BN1d→Relu（各 N=1/2）、Conv1d→Relu→Add(标量)、Conv1d+Conv1d、Conv1d→Sub(标量)、
  Conv1d→Mul(标量)。
- **负例 3**：Relu rank-5 fail-closed（E_LOWERING）、Relu f64 fail-closed（E_LOWERING）、
  Add ncl1d+通道广播 fail-closed（E_SHAPE_INFER）。
- 结果：**23 passed, 0 failed**。

回归（无退化，fixtures 临时只读 symlink，跑完删除）：
| 套件 | 结果 |
|---|---|
| test_xmnpu_lowering | 311/311 |
| test_xmnpu_onnx_bn1d | 41/41 |
| test_xmnpu_onnx_conv1d | 13/13 |
| test_xmnpu_onnx_conv1d_batch | 19/19 |
| test_xmnpu_onnx_conv_batch | 15/15 |
| test_xmnpu_onnx_pool1d | 144/144 |
| test_xmnpu_onnx_gap1d | 111/111（max_abs_err=0.000464） |
| test_xmnpu_ir | 36/36 |
| test_xmnpu_onnx_globalmaxpool | 86/86 |
| test_xmnpu_io_ncl1d | 52/52 |

`py_compile` 通过（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_act.py`）。

> 备注：任务预期 pool1d 92、gap1d「基线不存在」；实际基线 pool1d=144、gap1d 存在且 111/111 全过，
> 以实际为准，未凭空引用 `test_xmnpu_onnx_gmp1d.py`（基线无此文件）。

## 7. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"   # 或对应 worktree
tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_act.py
```

## 8. 集成说明

**已完成（Round 89）**：仅 cherry-pick 本分支 `1422979` 之后的增量 **`3a80c6c`**（单提交；父 `1422979`），
未 pick `1422979`（已在 main 以 `7d8db32` 存在；R88 已合入 BN1d，main 同时含 R87/R88）。本分支仅提交新改动
（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_act.py`、本笔记），不改 base 之外已有提交或主仓。
集成时与 R87/R88 改动自动合并无冲突；保留 `_init_state` rank-3 `ncl_lift` 七者消费者、R84 GAP1d、
R85 Pool1d Stage B、R86 GMP rank-4 Stage A、R87 GMP rank-3 Stage B、R88 BN1d Stage A 全部行为；
`xmnpu_ir.py`/`xmnpu_onnx_importer.py`/registry（87）/`LOWERING_OPS`（49）/guard/preflight/阈值/默认行为/
ELF/内核库/runtime/plan ABI/QA/waiver 未改。
