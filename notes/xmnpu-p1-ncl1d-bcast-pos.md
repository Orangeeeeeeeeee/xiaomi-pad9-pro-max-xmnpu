# P1 rank-3 NCL（1-D）逐点位置/批次广播主机 lowering（Stage C）

> 分支 `qwen/bcast-pos`，基线 `52b9ddb`（rank-3 NCL Relu/Add/Sub/Mul Stage A/B + 通道偏置 Stage B）。
> 仅主机/离线，不触设备/adb/su/NPU，不 push；不改 README/toolchain/acceptance/SDK 同步文档（集成轮做）。
> 本文记录语义、支持范围、fail-closed、限制、复现与实测误差/测试计数。

## 1. 背景与问题

Stage B（`notes/xmnpu-p1-ncl1d-bcast.md`）补全了 rank-3 NCL 逐点 `Add/Sub/Mul` 的**通道偏置**常量广播
（`[C,1]`/`[1,C,1]`）。真实 1-D 模型中同样常见的是**位置/批次**偏置/尺度模式：逐通道位置偏置
`[C,L]`（如位置编码、逐位置尺度）、逐位置偏置 `[1,1,L]`、逐批逐通道偏置 `[N,C,1]`。基线对这些形状
一律 fail-closed `E_LOWERING`（「only scalar and channel-bias [C,1]/[1,C,1] supported」）。本任务补全
该缺口，属 Stage C 的位置/批次广播部分（仅常量操作数）。

## 2. 语义与支持范围

- **支持**：rank-3 NCL `[N,C,L]` f16 逐点 `Add/Sub/Mul`，当一个操作数是常量（initializer/const）且形状
  匹配以下之一（ONNX 右对齐广播到 X `[N,C,L]`，输出 `[N,C,L]`）：
  - `[C,L]`：逐通道位置偏置/尺度，沿 N 广播。`out[n,c,l] = x[n,c,l] ±/* bias[c,l]`。
  - `[1,C,L]`：同 `[C,L]` 值，沿 N 广播。
  - `[1,1,L]`：逐位置偏置，沿 N/C 广播。`out[n,c,l] = x[n,c,l] ±/* bias[0,0,l]`。
  - `[N,C,1]`（要求 N>1）：逐批逐通道偏置，沿 L 广播。`out[n,c,l] = x[n,c,l] ±/* bias[n,c,0]`。
- 常量可以在任一操作数位置（`Add(bias,conv)`、`Sub(bias,conv)` 等）；`Sub` 保持 ONNX 顺序语义。
- 物理实现：常量物化为完整物理 f16 缓冲 NHWC `[N,1,L,Cp]`（行主序：`N*L` 行 × `Cp`），每行 = C 个值 +
  `(Cp-C)` 个零填充（与 `_full_from_const_array`/Stage B 的零填充约定一致）。物化先构造小行块
  （`[C,L]`/`[1,C,L]`/`[1,1,L]` → `[L,Cp]` 行块 tile N 次；`[N,C,1]` → `[N,Cp]` 行块每行 repeat L 次），
  再经新增 `_materialize_rows_block` 复制成完整缓冲（按 行块字节×次数×模式 缓存全 hex 缓冲），
  **未新增 kernel/ELF/runtime/plan ABI**，未用 stride-0 TMA。
- 标量常量（`size==1`）仍走既有标量路径；`[C,1]`/`[1,C,1]` 通道偏置（Stage B）行为逐字节不变；
  同 shape ncl1d 两操作数路径不变。
- 输出 ready 仍写 rank-4 lifted ncl1d（`{"rank":4,"N","H":1,"W":L,"C","Cp","ncl1d":True,
  "ncl_logical_shape":out_shape}`），下游链（Relu/再逐点/Concat/Pad 等）不变。

## 3. 实现（`tools/xmnpu_lowering.py`，+111/−41）

### 3.1 新增 `_materialize_rows_block(block16, times, mode, tag)`
- `mode='tile'`：行块（R 行）整体重复 `times` 次（`np.tile(b,(times,1))`），得 `R*times` 行；
  `mode='repeat'`：每行连续重复 `times` 次（`np.repeat(b,times,axis=0)`）。
- 缓存键 `("rowsblk_full", 行块字节hex, times, mode)`；全零行块用 `_zero_buf`；
  `size==0` 或 `times<1` → `E_LOWERING`。镜像 `_materialize_vector_repeat` 的全 hex 物化口径。

### 3.2 扩展 `_ncl1d_const_bias_buf(node, operand, arr, out_shape, N, C, L, Cp)`
- Stage B 通道偏置分支（`[C,1]`/`[1,C,1]`，`ch==C`）保持不变（`_materialize_vector_repeat`）。
- 新增 Stage C 分支（严格 tuple 相等识别，`L>1`/`N>1` 守卫）：
  - `len==2 且 shp==(C,L)` → 行块 `[L,Cp]`，行 `l = bias[:,l]`，`tile` N 次；
  - `len==3 且 shp==(1,C,L)` → 同行块 `[C,L]`，`tile` N 次；
  - `len==3 且 shp==(1,1,L)` → 行块 `[L,Cp]`，行 `l = bias[l]` 复制 C，`tile` N 次；
  - `len==3 且 shp==(N,C,1)` 且 `N>1` → 行块 `[N,Cp]`，行 `n = bias[n,:]`，每行 `repeat` L 次。
- 不匹配任一分支 → `E_LOWERING`，消息列明支持集合（scalar / 通道 `[C,1]`/`[1,C,1]` / 位置
  `[C,L]`/`[1,C,L]`/`[1,1,L]` / 批次 `[N,C,1]`(N 匹配)），不静默错广播/截断。
- `_lower_elementwise` const 分支调用点注释更新为 Stage B/C；其余路径（标量、非 ncl1d、非常量
  exact 匹配）逐字节不变。未触碰 guard/preflight/阈值/默认行为、importer、`xmnpu_ir.py`、融合框架、
  NLC/rank4/rank2 既有行为。

## 4. fail-closed 语义（不静默错广播/截断）

不支持的非标量广播一律抛清晰结构化 `E_*` 错误：
- `[1,L]`（即使 C==1 可 ONNX 广播）、rank-1 `[C]`、`[N,1,1]`(N>1)、`[C,L,1]`、rank-4 `[1,C,L,1]`、
  rank-5 → `E_LOWERING`（helper/既有守卫拦截）或导入期 `E_SHAPE_INFER`。
- `[C,L']`(L'!=L)、`[C',L]`(C'!=C) → 导入期 `E_SHAPE_INFER`（形状推导先拦截）。
- **动态操作数**（非 ncl1d ready）携带 `[N,C,1]`/`[C,L]`/`[1,1,L]` 等形状 → `E_LOWERING`
  「rank-3 NCL output requires an ncl1d operand ... mixed NLC/NCL layout」（既有守卫，不变）。
  动态位置/批次广播**未实现**（见 §6），显式 fail-closed。
- f64 常量与 f32 张量混用 → `E_DTYPE`（importer）。NLC/NCL 混用 → `E_LOWERING`（既有守卫）。

## 5. 精度

- 对拍口径：独立 numpy fp32 参考 + `GC.interpret`，f16 容差 `ATOL=2e-2`（与 conv1d/bn1d/ncl1d_act/bcast
  一致）。
- 实测（`tools/test_xmnpu_onnx_ncl1d_bcast_pos.py`，40 例全过）：**正例最大误差 0.011019**
  （`Sub biasCL N=1 C=16 L=7`）；新增位置/批次广播正例最大误差 ≤ 0.011019。全部 < 2e-2。
- 误差来源：conv/BN 输出与偏置的 f16 舍入（单次 store 舍入口径），与基线 Stage B 同量级。

## 6. 限制 / 已知边界

- **仅常量操作数**支持位置/批次广播。动态 `[C,L]`/`[1,C,L]`/`[1,1,L]` 无法成为 ncl1d ready
  （rank-2 NLC → mixed-layout fail）；动态 GAP `[N,C,1]`→`[N,C,L]` 需 strided copy2d scatter
  （`dst_row=L*Cp > copy`，device 未验证）或 stride-0 src（guard 禁止）→ 均 fail-closed。
  任务口径允许「动态难实现可只支持常量」，此处显式 fail-closed 而非静默错算。
- `[1,L]`、rank-1 `[L]`、`[N,1,1]` 不在任务清单 → fail-closed（可后续 trivial 扩展，未做）。
- 物化为完整 hex 常量缓冲（`N*L*Cp` f16），与既有标量/通道偏置广播同口径；超大 `N*L` 时缓冲体积
  线性增长（P1 已知取舍，无 stride-0 TMA）。填充通道 `[C,Cp)` 置零，下游只读 C 通道，语义不受影响。
- 未新增 kernel/ELF/runtime/plan ABI；未改 guard/ELF/kernel/文档同步（集成轮做）。
- 主机/离线验证，**待真机验证**（本任务不触设备）。
- 预存在的 `RuntimeWarning`（dense f32→f16 cast overflow）在基线测试中即出现，非本改动引入。

## 7. 测试证据

新增 `tools/test_xmnpu_onnx_ncl1d_bcast_pos.py`（自包含，独立 numpy fp32 参考 + GC interpret 对拍）：
- **正例 27**：Add/Sub/Mul × `[C,L]`/`[1,C,L]`/`[1,1,L]`/`[N,C,1]` × N=1/2 × C=5/8/16(对齐)/17(非对齐)
  × 奇偶 L（Conv1d 上游）；常量在前（`Add(bias,conv)`、`Sub(bias,conv)`）；链式 Conv1d→Add→Relu、
  Conv1d→BN1d→Add、Conv1d→Add→Pad、Conv1d→Add→Concat；GAP1d→Add[N,C,1] 同 shape 回归；
  回归：标量 Add、`[C,1]`、`[1,C,1]`、双 ncl1d Add。
- **负例 13**：`[1,L]`、rank-1 `[C]`、`[N,1,1]`、`[C,L,1]`、`[C,L+1]`、`[C+1,L]`、rank-4 `[1,C,L,1]`、
  动态 `[N,C,1]`/`[C,L]`/`[1,1,L]`、f64 bias、rank-5、NLC/NCL 混用。
- 结果：**40 passed, 0 failed**；正例最大误差 0.011019（ATOL=2e-2）。

更新 `tools/test_xmnpu_onnx_ncl1d_bcast.py`（Stage B）：移除 4 个现已支持的形状 fail-closed 断言
（`[C,L]`/`[1,C,L]`/`[N,C,1]`/`[1,1,L]`，改指向本测试文件），新增 `[N,1,1]` 负例；**35 passed, 0 failed**。

回归（无退化；lowering 所需 `models/prepared/mnist.onnx`、`models/golden/mnist.npz` 从主仓临时只读
symlink，跑完删除，工作树不留 symlink/tmp/__pycache__/大二进制）：

| 套件 | 结果 |
|---|---|
| test_xmnpu_lowering | 311/311 |
| test_xmnpu_onnx_ncl1d_act | 23/23 |
| test_xmnpu_onnx_ncl1d_bcast | 35/35 |
| test_xmnpu_onnx_ncl1d_bcast_pos | 40/40（新增） |
| test_xmnpu_onnx_bn1d | 41/41 |
| test_xmnpu_onnx_conv1d | 13/13 |
| test_xmnpu_onnx_conv1d_batch | 19/19 |
| test_xmnpu_onnx_conv_batch | 15/15 |
| test_xmnpu_onnx_concat1d | 32/32 |
| test_xmnpu_onnx_pool1d | 144/144 |
| test_xmnpu_onnx_gap1d | 111/111（max_abs_err=0.000464） |
| test_xmnpu_io_ncl1d | 52/52 |

`py_compile` 通过（`tools/xmnpu_lowering.py`、`tools/test_xmnpu_onnx_ncl1d_bcast.py`、
`tools/test_xmnpu_onnx_ncl1d_bcast_pos.py`）。

## 8. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_bcast_pos"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_bcast_pos.py
```

## 9. 未做项 / 后续

- 动态位置/批次广播（需 strided scatter 或 stride-0 TMA，超出 P1 主机 lowering 范围，fail-closed）。
- `[1,L]`/rank-1 `[L]`/`[N,1,1]` 常量广播（不在任务清单，可后续 trivial 扩展）。
- 真机验证（本任务不触设备）。