# P1 rank-3 NCL Softmax axis=2（长度轴 L）主机 lowering（Q17）

- 分支：`qwen/softmax-ncl-axis2 @260e716`（worktree `qwen_softmax_ncl_axis2`）
- 范围：仅主机 lowering + 测试 + 本笔记；**无设备、无 NPU、无 kernel/ELF/plan ABI/guard/preflight/默认行为改动**。
- 改动文件：`tools/xmnpu_lowering.py`（实现）、`tools/test_xmnpu_onnx_ncl1d_softmax.py`（既有测试补 axis=2 正例）、`tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py`（新增测试）。

## 1. 语义

ONNX opset13 `Softmax`，rank-3 NCL 输入 `[N,C,L]`（Stage A ncl1d 契约，物理 NHWC `[N,1,L,Cp]`），`axis=2` 即末轴 L。对每个 `(n,c)` 通道在 L 上做数值稳定 softmax（max-shift + exp clamp）。输出逻辑仍 `[N,C,L]`，physical `[N,1,L,Cp]`，保持 ncl1d ready/IO 契约。

- axis 归一化：负轴 `+= rank`（`axis=-1` ≡ `axis=2`）。
- `axis=1`（C）走既有 `softmax_f16(rows=N*L, cols=C, cp=Cp)` 路径，**不变**。
- `axis=0`（N）跨 batch 归约：物理布局无 strided-batch 原语，fail-closed。
- NLC（rank-3 linear 未 lift）保持旧语义 `axis=2`（末轴 C），不受本改动影响。
- rank-2 仅 `axis=1`；rank-4 NCHW/NHWC、rank-5 路径不变。

## 2. 实现（`tools/xmnpu_lowering.py`）

物理 NHWC `[N,1,L,Cp]` 中 L 轴以 `Cp` 为步长跨行，`softmax_f16`（连续行归约）无法就地作用，故分三步物化-归约-写回：

1. **物化**：per-`(n,c)` `copy2d`（`rows=L, copy=1, src_row=Cp, dst_row=1`，源以 `Cp` 跨步、目的连续）把通道 `x[n,:,c]` 收到 scratch `[N*C, cpL]`（`cpL=align(L)`）。
2. **归约**：`softmax_f16(rows=N*C, cols=L, cp=cpL, dtype="f16")`，数值稳定；`stats["softmax_ops"] += 1`。
3. **写回**：per-`(n,c)` `copy2d`（`rows=L, copy=1, src_row=1, dst_row=Cp`，源连续、目的以 `Cp` 跨步）把结果 scatter 回 physical `[N,1,L,Cp]`，`out_bytes=N*L*Cp*2` 保证完整输出缓冲尺寸。

新增 helper `_lower_softmax_ncl_axis2(r0, node, out, out_shape)`（`tools/xmnpu_lowering.py`，`_lower_softmax` 之后）；NCL 分支 `axis==2` 分派到该 helper，`axis!=1` 的 fail-closed 提示更新为「支持 axis=1(C)/axis=2(L)，axis=0(N) 无 strided-batch 原语」。

`_copy2d`（`tools/xmnpu_lowering.py:872`）新增可选 `out_bytes: Optional[int]=None`：scatter 最大 `need_dst=(N*L*Cp+C-Cp)*2 < N*L*Cp*2`（当 `C<Cp`），不显式给 `out_bytes` 会低估输出缓冲；`out_bytes` 为**既有** copy2d plan 属性（`xmnpu_layout_ops.py`/`xmnpu_fsr402_*.py`/`xmnpu_reduce_anyd.py` 广泛使用；`xmnpu_graph_compiler.py:690` `add_buf(out, int(nd.get("out_bytes", need_dst)), "zero")` 证实零初始化输出）。**未新增任何 kernel/ELF/plan ABI。**

## 3. padding 与数值稳定

- **L padding 列**（`cpL-L`）：`softmax_f16` 仅 pack `cols=L`，padding 列不被归约读取；写回仅读每行前 `L` 个连续值，padding 列不污染输出。
- **输出通道 padding**（`Cp-C`）：输出缓冲零初始化，写回循环仅 `c in [0,C)`，通道 `C..Cp-1` 不被写，保持全零（测试逐位验证）。
- 极端值/大值：max-shift + exp clamp 保证无 NaN/溢出（conv 输出范围约 `[-556,715]` 用例 sum=1，max|sum-1|≈2.7e-5）。

## 4. fail-closed（结构化诊断，不静默错算）

- `axis=0`（N）→ `E_LOWERING`（无 strided-batch 归约原语）。
- 越界 axis（`axis=3`、`axis=-4`）→ importer/IR axis 校验 `E_ATTR_VALUE`（或 lowering `E_LOWERING`）；与仓库既有约定一致（如 `test_xmnpu_onnx_concat1d.py:564` 接受 `{"E_ATTR_VALUE","E_LOWERING"}`）。
- 非 f16 / 动态 shape / rank-2/5 不支持组合 → 既有路径诊断（不变）。
- 超限：`rows=N*C>60000`（kernel 行限）、`cols=L>65535`（TMA 宽限）、`Cp>65535`（TMA 步长限）、`rows>32768`（axis=2 物化每 (n,c) 需 2 个 copy2d，防节点爆炸）→ `E_LOWERING`。
- `L_phys != L`（物理长度与逻辑不符）→ `E_LOWERING`。

## 5. 测试

新增 `tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py`（双参考：独立 numpy fp32 + ONNX `ReferenceEvaluator`；onnx 1.24 纯 Conv/Softmax 参考正常，err~1e-7；已知 onnx 1.24 BN ReferenceEvaluator 有 bug，BN 链仅用 numpy 参考避开）。

- 正例形状：N=1/2，C=5/8/16/17（Cp 对齐/非对齐），L=1/3/7/33（Conv1d→Softmax(a=2)）。
- 极端值/大值稳定（无 NaN，sum=1）。
- 链式：Conv1d→Softmax(a=2)→Relu / →Add(scalar)；BN1d→Softmax(a=2)（numpy 参考）。
- axis=1 vs axis=2 区分验证（`max|a1-a2|≈0.91`，确证不同轴）。
- 输出 IO 契约：`io_layout` NCL/NHWC、输出通道 padding 全零、`softmax_ops==1`。
- NLC 回归：旧 `axis=2`（末轴 C）语义不变。
- 负例 fail-closed：axis=0、axis=3、axis=-4、rank-2 axis=0、N*C 超限。

**结果：32 passed, 0 failed。最大误差（f16 vs fp32 参考）= 0.001510。**

既有 `tools/test_xmnpu_onnx_ncl1d_softmax.py` 补 axis=2 正例（Conv1d→Softmax(a=2) N=2 C=8 L=6），移除旧「axis=2 fail-closed」负例：**25 passed, 0 failed**。

## 6. 回归（全部通过）

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_lowering.py` | 311/311（mnist.onnx/mnist.npz 临时只读链接，跑后删除） |
| `tools/test_xmnpu_ir.py` | 36/36 |
| `tools/test_xmnpu_onnx_ncl1d_softmax.py` | 25/25 |
| `tools/test_xmnpu_onnx_conv1d.py` | 13/13 |
| `tools/test_xmnpu_p1_lowering_extra.py` | 65/65（embedding_lookup.onnx/.npz 临时只读链接，跑后删除） |
| `tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py`（新） | 32/32 |
| `py_compile`（lowering + 两测试） | OK |

`git status --short` 干净（仅上述 3 文件）。

## 7. 复现（无设备）

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_softmax_ncl_axis2"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_softmax_axis2"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_softmax_axis2.py   # 32/32
tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_softmax.py         # 25/25
```

## 8. 限制 / 未做

- 仅主机 lowering + 仿真验证；**未真机验证**（任务要求无设备）。
- `axis=0`（N）不支持：物理 NHWC 无 strided-batch 归约原语，保留 fail-closed（架构限制，非本任务范围）。
- axis=2 物化每 `(n,c)` 需 2 个 copy2d 节点，`N*C>32768` 时 fail-closed（防节点爆炸）；超大 N*C 需重构图或分批。
- 未新增 kernel/ELF/plan ABI/guard/preflight/默认行为；未改 NCL axis=1、rank4 NCHW/NHWC、NLC/rank2 既有 Softmax。