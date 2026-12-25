# P1 rank-3 NCL（1-D）逐点通道偏置广播主机 lowering（Stage B 补全）

> 分支 `qwen/ncl1d-bcast`，基线 `3a80c6c`（rank-3 NCL Relu/Add/Sub/Mul Stage A/B）。**已集成（Round 90）**：仅 cherry-pick 本分支
> `1cacd66` 单提交到 main `eb08fcf`（未 pick `3a80c6c`，其内容已在 main `ac2968b`），提交 `3434553`；详见
> `notes/xmnpu-p3-sdk-sync-20261226-r90.md`。
> 仅主机/离线，不触设备/adb/su/NPU，不 push；不改 README/toolchain/acceptance/SDK 同步文档（集成轮做）。
> 本文记录语义、支持范围、fail-closed、限制、复现与实测误差/测试计数。

## 1. 背景与问题

基线 `3a80c6c` 的 `_lower_elementwise` 在 rank-3 NCL 上下文（`ncl1d_ctx`）下对常量操作数仅支持
**标量广播**（`arr.size == 1`），任何非标量常量广播一律 fail-closed `E_LOWERING`（「only scalar
broadcast is supported; NCL channel/position broadcast is not implemented」）。这挡住了真实 1-D 模型
中最常见的 **通道偏置** 模式：`Conv1d/BN1d → Add(bias[C,1])`（ONNX 把 `[C,1]` 广播到 `[N,C,L]`）。
本任务补全该缺口，属 Stage B 的通道偏置部分。

## 2. 语义与支持范围

- **支持**：rank-3 NCL `[N,C,L]` f16 逐点 `Add/Sub/Mul`，当一个操作数是常量（initializer/const）且
  形状为 `[C,1]` 或 `[1,C,1]`（ONNX 广播到 X `[N,C,L]`，输出 `[N,C,L]`，C 必须等于输出通道数）。
  语义 = 每通道一个偏置值，跨 N 与 L 复制：`out[n,c,l] = x[n,c,l] ±/* bias[c]`。
- 常量可以在任一操作数位置（`Add(bias,conv)`、`Sub(bias,conv)` 等）；`Sub` 保持 ONNX 顺序语义
  （`Sub(bias,conv)` = `bias - x`）。
- 物理实现：常量物化为完整物理 f16 缓冲 NHWC `[N,1,L,Cp]`（行主序：`N*L` 行 × `Cp`），每行 =
  C 个偏置值 + `(Cp-C)` 个零填充（与 `_full_from_const_array` 的零填充约定一致）。物化复用既有
  缓存全 hex 缓冲路径 `_materialize_vector_repeat`（按 向量字节×行数 缓存），**未新增
  kernel/ELF/runtime/plan ABI**，未用 stride-0 TMA。
- 标量常量（`size==1`，含 C=1 时 `[C,1]`/`[1,C,1]` 退化为 `(1,1)`/`(1,1,1)`）仍走既有标量路径，
  行为不变。
- 输出 ready 仍写 rank-4 lifted ncl1d（`{"rank":4,"N","H":1,"W":L,"C","Cp","ncl1d":True,
  "ncl_logical_shape":out_shape}`），下游链（Relu/再逐点等）不变。

## 3. 实现（`tools/xmnpu_lowering.py`，+57/−13）

### 3.1 新增 `_ncl1d_const_bias_buf(node, operand, arr, out_shape, N, C, L, Cp)`
- 形状识别：`len==2 且 shp[1]==1` → `ch=shp[0]`；`len==3 且 shp==(1,C,1)` → `ch=shp[1]`。
- `ch is None`（其它形状，如 `[C,L]`、`[1,C,L]`、`[N,C,1](N>1)`、`[1,1,L]`、`[1,C]`、rank-1 `[C]`、
  rank-4/5）→ `E_LOWERING`，消息列明「only scalar and channel-bias [C,1]/[1,C,1] supported」。
- `ch != C` → `E_SHAPE_INFER`（通道数不匹配，明确诊断；ONNX 路径下导入期形状推导通常先拦截）。
- 物化：`vals = arr.reshape(-1).astype(f16)`；`row = zeros(Cp, f16); row[:C] = vals`；
  `return _materialize_vector_repeat(row, N*L, tag)`。

### 3.2 `_lower_elementwise` const 分支
- 原「`ncl1d_ctx and arr.size > 1` 一律抛错」改为：`ncl1d_ctx and arr.size > 1` → 调
  `_ncl1d_const_bias_buf`（支持则物化，不支持则在 helper 内 fail-closed）；其余（标量、非 ncl1d
  上下文）维持原 `broadcast_shapes` 校验 + `_full_from_const_array` 路径，逐字节不变。
- 未触碰 `_init_state` tuple、guard/preflight/阈值/默认行为、importer、`xmnpu_ir.py`、融合框架。

## 4. fail-closed 语义（不静默错广播/截断）

不支持的非标量广播一律抛清晰结构化 `E_*` 错误：
- `[C,L]`、`[1,C,L]`、`[N,C,1](N>1)`、`[1,1,L]`、`[1,C]`（即使 C==L 可 ONNX 广播）、rank-1 `[C]`
  （即使 C==L 可广播）→ `E_LOWERING`（helper 拦截）。
- rank-1 `[C]`（C!=L）、`[3,1]`/`[1,3,1]`（C 不匹配）→ 导入期 `E_SHAPE_INFER`。
- f64 常量与 f32 张量混用 → `E_DTYPE`（importer）。
- rank-5 输出、NLC/NCL 混用 → `E_LOWERING`（既有守卫，不变）。
- 动态 shape、f32 compile 等既有 fail-closed 行为不变。

## 5. 精度

- 对拍口径：独立 numpy fp32 参考 + `GC.interpret`，f16 容差 `ATOL=2e-2`（与 conv1d/bn1d/ncl1d_act
  一致）。
- 实测（`tools/test_xmnpu_onnx_ncl1d_bcast.py`，38 例全过）：**正例最大误差 0.013078**
  （回归 `Mul(conv, scalar)`，非本改动新增路径）；本改动新增的通道偏置正例最大误差 ≤ 0.012936
  （`Mul biasC1 N=2 C=8 L=11`）。全部 < 2e-2。
- 误差来源：conv/BN 输出与偏置的 f16 舍入（单次 store 舍入口径），与基线 Stage B 同量级。

## 6. 限制 / 已知边界

- 仅支持 `[C,1]`/`[1,C,1]` 通道偏置常量广播；`[C,L]`/`[1,C,L]`/`[N,C,1]`/`[1,1,L]` 等位置/批次广播
  仍 fail-closed（未实现）。
- 物化为完整 hex 常量缓冲（`N*L*Cp` f16），与既有标量广播同口径；超大 `N*L` 时缓冲体积线性增长
  （P1 已知取舍，无 stride-0 TMA）。填充通道 `[C,Cp)` 置零，与 `_full_from_const_array` 约定一致；
  下游只读 C 通道，语义不受填充影响。
- 未新增 kernel/ELF/runtime/plan ABI；未改 guard/ELF/kernel/文档同步（集成轮做）。
- 主机/离线验证，**待真机验证**（本任务不触设备）。
- 预存在的 `RuntimeWarning`（dense f32→f16 cast overflow）在基线 act/bn1d 测试中即出现，非本改动引入。

## 7. 测试证据

新增 `tools/test_xmnpu_onnx_ncl1d_bcast.py`（自包含，独立 numpy fp32 参考 + GC interpret 对拍）：
- **正例 26**：Add/Sub/Mul × `[C,1]`/`[1,C,1]` × N=1/2 × C=1/5/8/16(对齐)/17(非对齐) × 奇偶 L
  （Conv1d 上游）；常量在前（`Add(bias,conv)`、`Sub(bias,conv)`）；GAP1d→Add（L=1）；
  BN1d standalone→Add；Conv1d→BN1d(fold)→Add；MaxPool1d→Mul；
  回归：标量 Add/Sub/Mul、双 ncl1d Add、Conv1d→Relu。
- **负例 12**：`[C,L]`、`[1,C,L]`、`[N,C,1](N>1)`、`[1,1,L]`、`[1,C](C==L)`、rank-1 `[C](C==L)`、
  rank-1 `[C](C!=L)`、`[3,1]`/`[1,3,1]` C 不匹配、f64 bias、rank-5、NLC/NCL 混用。
- 结果：**38 passed, 0 failed**；正例最大误差 0.013078（ATOL=2e-2）。

回归（无退化；lowering 所需 `models/prepared/mnist.onnx`、`models/golden/mnist.npz` 从主仓临时复制，
跑完删除，工作树不留 symlink/tmp/__pycache__/大二进制）：

| 套件 | 结果 |
|---|---|
| test_xmnpu_lowering | 311/311 |
| test_xmnpu_onnx_ncl1d_act | 23/23 |
| test_xmnpu_onnx_bn1d | 41/41 |
| test_xmnpu_onnx_conv1d | 13/13 |
| test_xmnpu_onnx_conv1d_batch | 19/19 |
| test_xmnpu_onnx_conv_batch | 15/15 |
| test_xmnpu_onnx_pool1d | 144/144 |
| test_xmnpu_onnx_gap1d | 111/111（max_abs_err=0.000464） |
| test_xmnpu_ir | 36/36 |
| test_xmnpu_onnx_globalmaxpool | 86/86 |
| test_xmnpu_io_ncl1d | 52/52 |

`py_compile` 通过（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_bcast.py`）。

## 8. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_ncl1d_bcast"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_bcast.py
```

## 9. 集成说明

已集成（Round 90）：只 cherry-pick 本分支 `1cacd66` 单提交（本笔记 + lowering + 测试三个文件），未 pick `3a80c6c`
（Stage A，内容已在 main `ac2968b`）；`_lower_elementwise` ncl1d_ctx 结构由 Round 89 提供，合并无文本冲突。