# P1 ConvTranspose1d（rank-3 NCL）主机 lowering — Stage A（N=1）/ Stage B（N>1）

> 日期：2026-12-26 主机落地 · 实现：Stage A local-qwen4-ct1d（worktree `qwen/ct1d-stage-a`，基线 main `bb9106b`）；
> Stage B local-qwen4-ct1d-b（worktree `qwen/ct1d-stage-b`，基线 `e223119`）。
> 状态：**仅主机本地 PASS（无设备、无 NPU、未上机）**；rank-3 ConvTranspose1d N=1（Stage A）与
> N>1（Stage B）均可 lowering + interpret 数值对拍通过。
> 前置：Conv1d rank-3 NCL Stage A 见 `notes/xmnpu-p1-conv-rank3-batch.md`；2D ConvTranspose 见
> `notes/xmnpu-convtranspose.md`（stride=1）与 `notes/xmnpu-p1-convtranspose-batch.md`（rank-4 N>1 per-batch）。

## 1. 结果

- ONNX **ConvTranspose**（**rank-3 NCL** `[N,C,L]`、**N=1/N>1**（Stage B）、f16 计算、常量权重 `[C, M/group, K]`、
  可选 bias、静态 shape）现在可被 `import_onnx(..., verify=True)` 接收、经
  `xmnpu_lowering.lower_graph` 降到既有 2-D ConvTranspose 路径，并由主机 `interpret` 正确执行。
- 复用 2D CT 已支持的语义：**stride、dilation、非对称 pads、output_padding、group、bias**。
  实现方式：把 rank-3 输出 `(N, M, OL)` 映射为 2D `(N, M, 1, OL)`（H=1），输入 lift 为
  `[N, C, 1, L]`（物理 `[N, 1, L, Cp]`），走既有 zero-insertion 上采样 + 空间翻转等效 Conv 路径。
- 逻辑布局 **NCL**、物理布局 **NHWC `[N,1,L,Cp]`**（与 Conv1d Stage A 的 `ncl1d` 约定一致）。
- **fail-closed（显式 `E_LOWERING`，不静默错误数值）**：
  - rank>3（`output rank=%d unsupported (requires rank-4 NCHW or rank-3 NCL)`）；
  - 动态权重/偏置（非常量 initializer）、直接 IR `auto_pad != NOTSET`、负等效 Conv pads、
    `output_padding >= max(stride,dilation)`（importer `E_ATTR_VALUE`）、负输出空间维（importer `E_SHAPE_INFER`）。
- **rank-3 N>1**：Stage A 曾 fail-closed；**Stage B 现已支持**（per-batch 分解，见 §8）。
- **保持不变**：rank-4 CT N=1/N>1 行为、Conv1d rank-3 行为、guard/preflight/阈值/默认行为/ELF/内核/plan ABI 均未改。

## 2. 映射与数学

ONNX ConvTranspose1d 权重 `[C, M/G, K]`。lowering 将其 lift 为 2D：输入 `(N,C,L) -> (N,C,1,L)`，
输出 `(N,M,OL) -> (N,M,1,OL)`，kernel `KH=1, KW=K`。随后走既有 2D CT 路径：

- **stride>1**：精确 zero-insertion 上采样（每相邻输入间插 `stride-1` 个零），再等效 Conv；
- **等效 Conv pads**（每侧）：`effK - 1 - pad_ct (+ output_padding)`，其中 `effK=(K-1)*dilation+1`；
  任一侧等效 pad `< 0` 拒绝（不静默截断）；
- **权重**：按组 reshape → transpose → 空间翻转（H 轴长度 1，翻转无影响）→ `[OC, ICg, 1, KW]` dense Conv 权重；
- 输出长度 `OL = stride*(L-1) + output_padding + dilation*(K-1) + 1 - pad_left - pad_right`。

参考实现（独立 numpy fp64 scatter-add，用于对拍）：
`out[n, m, ix*s - pl + k*d] += x[n, c, ix] * w[c, m, k]`（按 group）。

## 3. 支持范围与限制

- **支持**：rank-3 NCL、N=1/N>1（Stage B）、f16、静态 shape、常量权重 `[C, M/group, K]`、可选 bias、
  stride≥1、dilation≥1、非对称 pads、output_padding（`0 <= op < max(stride,dilation)`）、group、
  ONNX `auto_pad` SAME_*（由 importer 解析为 pads；直接 IR 要求 `NOTSET`）。
- **限制（未做 / fail-closed）**：
  - **host-only，无设备**：仅主机 `interpret` 数值对拍，未上真机、未生成/验证 ELF、未触 NPU；
  - **rank>3 fail-closed**；
  - 动态 shape / 动态权重不支持；
  - 未改 `P0_LOWERABLE_OPS`/`IR_OPS`/guard/阈值/默认行为。
- **rank-3 N>1**：Stage A 曾 fail-closed；**Stage B 现已支持**（per-batch 分解，见 §8）。

## 4. 精度与误差

- 容差：**f16 `atol=2e-2`**（depthwise `3e-2`），与 CT 2D / Conv1d batch 套件一致；
  对比经 lowered legacy IR `interpret`（f16 路径）vs 独立 numpy fp64 参考。
- **实测最大误差 `max_abs = 4.09e-4`**（`ct1d_bias` case），远低于 2e-2 容差；
  其余 case 误差 `6.6e-5 … 3.7e-4`。累加顺序：scatter-add 按 (batch, group, 输入通道, 输入位置, kernel) 循环。

## 5. 测试与复现

新增 `tools/test_xmnpu_onnx_convtranspose1d.py`（**30/30 PASS**）：
- 11 个正例数值对拍：basic（含 NCL/NHWC 布局断言）、bias、stride=2、stride=2+K=2+bias（非对称等效 pad）、
  dilation=2、非对称 pads、output_padding、group=2、depthwise（DW 容差）、K=1（stock 1×1 路径）、
  stride=2+dilation=2+output_padding 组合；
- 6 个负例 fail-closed：N=2、动态权重、output_padding 越界、负等效 Conv pads、rank=5、直接 IR auto_pad。

复现（worktree 内，主机离线）：
```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_ct1d_stage_a"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_ct1d"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_convtranspose1d.py        # 30/30
```

回归（均通过，未跑全量重型套件）：
| 套件 | 计数 |
|---|---|
| `test_xmnpu_convtranspose.py`（CT 2D） | 33/33 |
| `test_xmnpu_onnx_convtranspose_batch.py`（CT batch） | 24/24 |
| `test_xmnpu_onnx_conv1d.py`（Conv1d） | 13/13 |
| `test_xmnpu_onnx_conv1d_batch.py`（conv1d_batch） | 19/19 |
| `test_xmnpu_onnx_conv_batch.py`（conv_batch） | 15/15 |
| `test_xmnpu_ir.py`（IR） | 36/36 |
| `test_xmnpu_lowering.py`（lowering） | 311/311 |
| `test_xmnpu_p1_conv_diagnostics.py` | 6/6 |

> `test_xmnpu_lowering.py` 需 `models/prepared/mnist.onnx` 与 `models/golden/mnist.npz` fixture；
> 复现时临时只读链接主仓对应文件（二者均被 `.gitignore` 忽略），跑完即删，不入库。

## 6. 改动文件

- `tools/xmnpu_lowering.py`：rank-3 CT N=1 放行（lift H=1 入 2D 路径）；Stage B 移除 rank-3 N>1
  fail-closed 门并复用逐 batch 分解；rank>3 显式 `E_LOWERING`；`_CONVTRANSPOSE_HINT`/`LOWERING_OPS`/不支持算子 hint 文案更新。
- `tools/test_xmnpu_onnx_convtranspose1d.py`：新增（30 检查）。
- 既有测试中 5 处 stale 负例改为正例/更新 needle：`test_xmnpu_convtranspose.py`（diag_rank3）、
  `test_xmnpu_onnx_conv1d.py`（#8）、`test_xmnpu_onnx_conv1d_batch.py`（#10，新增 `_ref_convtranspose1d`）、
  `test_xmnpu_onnx_convtranspose_batch.py`（ct1d N>1 needle）、`test_xmnpu_p1_conv_diagnostics.py`（rank3 CT）。
- 本笔记 `notes/xmnpu-p1-convtranspose1d.md`。

## 7. 未做 / 遗留

- 未上真机（host-only）；未生成/验证 ELF；未触 NPU/设备/adb/su。
- 未改主仓、其他 worktree、README/notes 同步文件、SDK/docs 同步文件；未 push。

## 8. Stage B：rank-3 N>1（N=2/3）逐 batch lowering

> 日期：2026-12-26 主机落地 · 实现：local-qwen4-ct1d-b（worktree `qwen/ct1d-stage-b`，基线 `e223119`）。

### 8.1 结果

- ONNX **ConvTranspose** rank-3 NCL `[N,C,L]` **N>1**（N=2/3）、f16、常量权重/偏置、静态 shape
  现可逐 batch lowering：stride 零插入上采样与等效 Conv 均逐 batch 执行，结果拼回，
  每个 batch 数值与独立 N=1 运行完全一致。
- 复用已验证的逐 batch 分解（copy2d 抽取 → 单图 CT → copy2d 拼装 → 单 bias 广播）于抬升的
  H=1、W=L 几何；**bias 每 batch 只加一次**。
- stride/dilation/非对称 pad/output_padding/group/depthwise 语义与 rank-4 CT 路径共享。
- **fail-closed 不变**：rank>3、动态权重、output_padding 越界、负等效 pads、直接 IR auto_pad
  （仍为 E_LOWERING / E_ATTR_VALUE）。
- **保持不变**：ConvTranspose1d N=1、Conv1d、2D CT N=1/N>1 行为；无新 ELF/ABI/runtime/plan/guard/
  preflight/阈值/默认行为改动。

### 8.2 实现

- `tools/xmnpu_lowering.py:_lower_conv`：移除 rank-3 CT N>1 fail-closed 门（保留 rank>3）。
  既有逐 batch 机制（零插入 `ct_stride` 循环、conv 循环、`_bias_broadcast`、N-aware `_io_entry`/
  graph-input 注册）对抬升 H=1 几何已完全 N-aware，故无需新 lowering 代码路径——仅移除门 +
  更新 `_CONVTRANSPOSE_HINT`/`LOWERING_OPS`/注释文本。
- 逐 batch 偏移（元素单位）：零插入 `vbuf`/`up_buf` `[N, Hs, W*Cp]`，`src_off=n*H*W*Cp`、
  `dst_off=n*Hs*W*Cp`（stride-W pass 为逐通道 `dst_off=n*Hs*Ws*Cp0+c*sw0*Cp0`）；conv 抽取/拼装
  `copy2d` `src_off=n*H*W*Cp`/`dst_off=n*OH*OW*OCp`；bias `rows=N*OH*OW`（物理 NHWC
  `[N,1,OL,OCp]` 展平 `[N*OL,OCp]`，每通道 bias 每空间位置一次）。

### 8.3 精度与误差

- 容差：f16 `atol=2e-2`（depthwise `3e-2`），与 CT 2D / Conv1d batch 套件一致。
- **实测最大误差 `max_abs = 3.84e-4`**（`ct1db_n2_bias` 用例），远低于 2e-2 容差；其余正向用例
  `7.19e-5 … 3.19e-4`。逐 batch 独立性（带 bias）：`e0=0, e1=0`（与独立 N=1 运行逐位一致）。
  累加顺序：按 (batch, group, 输入通道, 输入位置, kernel) scatter-add。

### 8.4 测试与复现

新增 `tools/test_xmnpu_onnx_convtranspose1d_batch.py`（**35/35 PASS**）：

- 13 正向数值对拍（N=2/3）：basic（含 NCL/NHWC 布局断言）、N=3 basic、bias、stride=2、
  stride=2+K=2+bias（非对称等效 pads）、dilation=2、非对称 pads、output_padding、group=2、
  depthwise（DW 容差）、K=1、stride=2+dilation=2+output_padding 组合、N=1 sanity 回归；
- 逐 batch 独立性（带 bias，N=2 输出[n] == 独立 N=1 运行 x[n:n+1]，2 检查）；
- 5 负例 fail-closed：rank=5、动态权重、output_padding 越界、负等效 Conv pads、直接 IR auto_pad。

更新既有测试（过时的 N=2 fail-closed 守卫 → “现已支持”回归守卫）：

- `tools/test_xmnpu_onnx_convtranspose1d.py` #12（N=2 拒绝 → N=2 现已支持；docstring 更新）；
- `tools/test_xmnpu_onnx_convtranspose_batch.py` #11（rank-3 CT N>1 拒绝 → 现已支持；docstring + 移除未用 import）；
- `tools/test_xmnpu_onnx_conv1d_batch.py` / `test_xmnpu_onnx_conv_batch.py` docstring（CT N>1 不再 fail-closed）。

复现（worktree 内，主机离线）：

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_ct1d_stage_b"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_ct1d_b"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_convtranspose1d_batch.py        # 35/35
tools/mlvenv/bin/python tools/test_xmnpu_onnx_convtranspose1d.py             # 30/30（N=1 回归）
```

回归（全部通过，未跑全量重型套件）：

| 套件 | 计数 |
|---|---|
| `test_xmnpu_onnx_convtranspose1d_batch.py`（新 CT1d batch） | 35/35 |
| `test_xmnpu_onnx_convtranspose1d.py`（CT1d Stage A） | 30/30 |
| `test_xmnpu_convtranspose.py`（CT 2D） | 33/33 |
| `test_xmnpu_onnx_convtranspose_batch.py`（CT batch） | 24/24 |
| `test_xmnpu_onnx_conv1d.py`（Conv1d） | 13/13 |
| `test_xmnpu_onnx_conv1d_batch.py`（conv1d_batch） | 19/19 |
| `test_xmnpu_onnx_conv_batch.py`（conv_batch） | 15/15 |
| `test_xmnpu_ir.py`（IR） | 36/36 |
| `test_xmnpu_lowering.py`（lowering） | 311/311 |
| `test_xmnpu_p1_conv_diagnostics.py` | 6/6 |

### 8.5 改动文件

- `tools/xmnpu_lowering.py`：移除 rank-3 CT N>1 fail-closed 门（保留 rank>3）；`_CONVTRANSPOSE_HINT`/
  `LOWERING_OPS`/注释文本更新。
- `tools/test_xmnpu_onnx_convtranspose1d_batch.py`：新增（35 检查）。
- `tools/test_xmnpu_onnx_convtranspose1d.py`（#12 + docstring）、`tools/test_xmnpu_onnx_convtranspose_batch.py`
  （#11 + docstring + import）、`tools/test_xmnpu_onnx_conv1d_batch.py` / `test_xmnpu_onnx_conv_batch.py`
  （docstring）：更新。
- 本笔记 `notes/xmnpu-p1-convtranspose1d.md`（§8）。
