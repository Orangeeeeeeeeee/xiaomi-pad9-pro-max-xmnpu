# XMNPU P1 rank-3 NCL [N,C,L] LayerNormalization 主机 lowering

> 2026-12-28（Q18，local-qwen4-ln1d，接续前序 Qwen 代理 WIP）。
> 目标：为标准 ONNX `LayerNormalization` 的 **rank-3 NCL 布局 `[N,C,L]`**（通道在中）补齐
> importer 分解 + host lowering/interpret 端到端路径。**仅主机/离线**（`--local-only`/interpret/compile），
> **不触设备/adb/su/NPU；不 push；不新建 ELF；不改 guard/preflight/ELF/阈值**。
> 与既有 NLC（channel-last）LayerNorm lowering（`notes/xmnpu-p1-layernorm-lowering.md`）互补：
> 本笔记覆盖 **NCL `[N,C,L]`** 新布局；NLC/rank-4/rank-2 既有行为保持不变。

## Timeline / 范围
- Timeline: `tree=tree-73f5a29c8ac27b1c; tasks=qwen-ln1d`
- Worktree: `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_layernorm_ncl1d`（分支 `qwen/layernorm-ncl1d`，基线 `260e716`）
- 修改文件：`tools/xmnpu_onnx_importer.py`、`tools/xmnpu_lowering.py`、`tools/xmnpu_ops.py`；
  新增测试 `tools/test_xmnpu_onnx_layernorm_ncl1d.py`。

## 语义（ONNX LayerNormalization，opset 13–17，静态 shape）
- 输入 `X` + 必需 `Scale`，可选 `B`；属性 `axis`（默认 -1）、`epsilon`（默认 1e-5，有限且 >0）、
  `stash_type`（默认 1，仅接受 1）。dtype 仅 f16/f32（f64 被拒）；`Scale`/`B` dtype 须与 `X` 一致、shape 可广播到 `X`。
- **归约轴 = `range(axis, rank)` 全部尾轴**（ONNX reference 把 `X` reshape 成 `(row_number, col_number)`，
  `col_number = prod(X_shape[axis:])`，按列归一化）。故 rank-3 `axis=1` 归约 `(C,L)` 两轴，`axis=-1` 归约 `L` 单轴。
- rank-3 NCL `[N,C,L]`：物理 NHWC `[N,1,L,Cp]`，带 `ncl1d` 标记与 `ncl_logical_shape=(N,C,L)`。
- f16 输入先 `Cast X→f32`，stage1（Mean/Sub/Mul/ReduceMean/Add/Sqrt/Div/Mul）全 f32，再 `Cast→X.dtype`，
  `Scale`/`B` 按 `X.dtype` 计算（stash_type=1 语义）。

## 实现
### `tools/xmnpu_onnx_importer.py`（`_op_LayerNormalization`，~3527）
- 动态分解：`ln_axes = list(range(axis, rank))`（修正旧实现只取 `[axis]` 单轴的错误）；
  `mean_shape` 对归约尾轴置 1（`tuple(1 if i >= axis else shape[i] ...)`）；`ReduceMean` 用 `ln_axes`。
- 校验链：单输出（多输出 `E_ATTR_VALUE`）、dtype f16/f32、`Scale`/`B` dtype 一致（`E_DTYPE`）、
  shape 可广播（`E_SHAPE_INFER`）、`stash_type==1`（否则 `E_ATTR_VALUE`）、`epsilon` 有限 >0（`E_ATTR_VALUE`）。
- 常量折叠路径（row_number/col_number reshape）baseline 已正确，本任务不改其语义。

### `tools/xmnpu_lowering.py`
- `_ncl1d_broadcast(src_name, src_r, out_shape, N, C, L, Cp, label, op)`（~2118）：把非恒定 ncl1d 操作数
  `[N,C,1]`/`[1,C,1]`/`[N,1,1]`/`[1,1,1]` 物化到 rank-3 NCL 输出布局（`copy2d`，**无 stride-0 TMA**）。
- `_ncl1d_const_bias_buf`（~2211）：rank-1 `[L]` 位置偏置与 `[N,C,L]` 全形状常量偏置（`times_override=1`）。
- `_lower_elementwise`：允许 ncl1d 广播操作数（`ncl_logical[1] in (C,1)`、`[0] in (N,1)`、`[2]==1`）；
  ncl1d 上下文下 rank-3 输出按 `(N,C,L)` 解释；不支持的组合显式 `E_LOWERING`（带 shape 明细，不静默错算）。
- `Sqrt`/`Div`：增 ncl1d 上下文（LN 的 `var+eps` → `Sqrt` → `Div` 路径，输入可证明为正）。
- reduce：新增 `rank==3 and na in {1,2} and keep==1` 两段归约 `(C,L)→[N,1,1]`
  （stage1 `outer=N, D=L, inner=Cp`；stage2 compact C 后 `outer=N, D=C, inner=1`）。
- `Identity`：透传 ncl1d 标记。

### `tools/xmnpu_ops.py`
- `_reduce_flat_rows`（~492）`D==1` 分支：`copy2d` 的 `dst_row` 步长由 `outer` 改为 `1`。
  旧代码 `dst_row=outer` 会把连续标量散射（仅 `out[k*outer]` 落对），损坏任何 `L=1` 的 reduce；
  现 `out[o]=x[o]` 连续拷贝，修复 `L=1` reduce。

## 兼容性（保持不变）
- rank-2 `axis=1`、rank-3 `axis=-1`：`[axis] == range(axis, rank)`，行为与基线一致。
- NLC（channel-last）/rank-4 既有 lowering 路径不变；`test_xmnpu_ir.py` rank-2 LN lowering 仍 `E_LOWERING` fail-closed。

## fail-closed 不支持组合（清晰诊断，不崩溃/不静默降级）
- 动态 shape、非 f16（f64）、`axis=0`（全轴归约，`E_LOWERING`）、`axis` 越界（`E_ATTR_VALUE`）、
  `Scale[C]` 不可广播（`E_SHAPE_INFER`）、`stash_type != 1`（`E_ATTR_VALUE`）、
  `Scale`/`B` dtype 不一致（`E_DTYPE`）、多输出（`E_ATTR_VALUE`）、`epsilon <= 0` 或非有限（`E_ATTR_VALUE`）。

## 测试
- **新增 `tools/test_xmnpu_onnx_layernorm_ncl1d.py`（82 检查，全过）**：独立 numpy fp64 参考 `_ref_ln`
  （`axes=range(a,rank)`）+ ONNX Runtime 1.32 双参考；`F16_ATOL=F16_RTOL=5e-3`。覆盖：
  - `axis=-1` / `axis=1` 形状扫描（N=1/2, C=5/8/16/17, L=1/3/7/9/12/33）；
  - `Scale`/`B` 广播 `[L]`/`[1,C,1]`/`[C,1]`/`[N,C,L]`；`eps` 1e-5/1e-3/1e-1；f32 输入（内部 f16）；
  - 生产者 Conv1d/BN1d（真 NCL，`io logical_layout=="NCL"`）、消费者 Relu/Add（链式）；
  - 幅度 stress（sigma=40 / 1e-3 / 常量）；6 个 fail-closed 负例（`_expect_reject` 先查 code，再 `except Exception` 报 FAIL，不吞异常）。
- **回归**：`test_xmnpu_lowering.py` 299 过 / 12 败（12 败均为缺失 ELF bundle 的环境问题，见下）；
  `test_xmnpu_ir.py` 36/36；`test_xmnpu_onnx_conv1d.py` 13/0；`test_xmnpu_onnx_bn1d.py` 41/0；
  `test_xmnpu_onnx_gap1d.py` 111/0；`test_xmnpu_onnx_conv1d_batch.py` 19/0；`py_compile` 4 文件 OK。
- LN 相关 lowering 用例全过：`ln_onnx_r2_axis_neg1/axis1`、`ln_onnx_r3_axis_neg1`、
  `layernorm_like_r2/r3_accuracy`、`broadcast_r2/r4` 系列、`reducemean_c` 系列、
  `div_dynamic_nonpositive_rejected`、`sqrt_unknown_sign_rejected`。

## 限制（如实）
- **仅主机 lowering/interpret 验证，未做真机验证**（无 adb/su/NPU）。
- `test_xmnpu_lowering.py` 的 12 个失败（`variadic_max_min_tileir_*`、`hard_activations/hardsigmoid/leakyrelu/negabs/relu/clip_tileir_*`、
  `determinism_*`）为 **worktree 缺失 ELF bundle 夹具**所致：`demo_add_f16_copy.elf`/`convSplitHW.elf`/`elf30_gatherFloat.elf` 等
  存在于主仓 `artifacts/xmnpu/tile/elfs/` 等目录，但 worktree 未检出（未跟踪构建产物）；错误原文
  `[E_BUNDLE] runtime bundle is not runnable: missing ELF(s): ...`。与 LayerNormalization 改动无关。
- `xmnpu_conv_ops.py --check-tpl` 在本 worktree 全部模板 `skip`（`ok=0 bad=0`），同为缺夹具/设备探测布局所致，非回归失败。
- 不支持组合一律 fail-closed（见上），不提供动态 shape / 非 f16 / 其它 axis 的支持。

## 复现命令
```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_layernorm_ncl1d"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="/vol1/1000/DeepSeek 工作区/小米Pad项目/.tmp_qwen_ln"
PY=tools/mlvenv/bin/python
$PY -u tools/test_xmnpu_onnx_layernorm_ncl1d.py     # 82 检查
$PY -u tools/test_xmnpu_ir.py                       # 36/36
$PY -u tools/test_xmnpu_onnx_conv1d.py              # 13/0
$PY -u tools/test_xmnpu_onnx_bn1d.py                # 41/0
$PY -u tools/test_xmnpu_onnx_gap1d.py               # 111/0
$PY -u tools/test_xmnpu_onnx_conv1d_batch.py        # 19/0
# test_xmnpu_lowering.py 需 models/golden/mnist.npz 夹具（主仓有，worktree 缺）；
# 经只读符号链接结构运行（测完清理），299 过 / 12 环境败。
```