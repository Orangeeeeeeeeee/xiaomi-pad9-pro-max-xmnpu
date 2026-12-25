# P1 GAP：rank-3 NCL GlobalAveragePool（1-D）host lowering（Stage A，2026-12-26）

## 范围（本提交落地）

- 分支 `qwen/gap1d`（worktree `xmnpu_worktrees/qwen_gap1d`，基线 main `54e2adc`）。**仅主机/离线**，不触设备/adb/su/NPU；不改 guard/preflight/阈值/ELF/内核库/runtime/plan ABI；不做 README/toolchain/acceptance/SDK 同步（集成轮做）；不 push。
- Stage A：ONNX `GlobalAveragePool` rank-3 **NCL** `[N,C,L]`（1-D 全局均值池化）→ 输出 `[N,C,1]` 的 f16 主机 lowering。**N>=1 均支持**（N>1 经现有 N-aware GAP kernel/fallback 逐 batch 验证，见测试）；C 对齐或 padding（`Cp=_align16(C) >= C`）；L>=1；静态 shape；f16。
- 复用现有 GAP kernel/fallback 路径（`gap_f16`，f32 累加；L>1024 走 gather+tile_add fallback，f16 累加）。**无新 ELF/内核/runtime/plan ABI**；**rank-4 GAP 路径逐字节不变**（仅在 `_lower_gap` 头部新增 rank-3 dispatch，rank-4 体未动；回归 `test_xmnpu_lowering.py` 311/311 验证）。
- NCL 边界 `pack_input/unpack_output` 修复在另一分支 `qwen/io-ncl1d`，本基线没有；测试沿用现有 Conv1d/Pool1d 的**手动 staging**（legacy interpret env 字节），不依赖该分支。

## 实现（`tools/xmnpu_lowering.py`，4 处局部 hunk）

1. **`_init_state` rank-3 分支**：检测从 `ncl_conv` 扩为 `ncl_lift`——`nd.op in ("Conv","ConvTranspose","GlobalAveragePool") and nd.inputs[0]==name`。rank-3 float 输入若被这三者消费，按 NCL 视为 1-D 输入，登记 lifted ready `rank=4, N,H=1,W=L,C,Cp, logical_shape=(N,C,1,L), ncl1d=True, ncl_logical_shape=(N,C,L)`，物理 bytes=`N*1*L*Cp*2`（NHWC `[N,1,L,Cp]`）。非这三者消费者的 rank-3 输入保持原 NLC `[N,L,C]` 行为不变（不影响其他 rank-3 算子）。
2. **`_lower_gap` dispatch**：函数头部新增 `if len(out_shape)==3: self._lower_gap_rank3(idx,node,out,out_shape); return`。rank-4 体逐字节不变。
3. **新增 `_lower_gap_rank3(idx,node,out,out_shape)`**（插在 rank-4 view 块与 `_pool_fallback` 之间）。校验链（全部 `_err` 结构化 fail-closed）：
   - `len(xin_shape)!=3` → `E_SHAPE_INFER "requires a rank-3 NCL input"`；
   - `not xr.get("ncl1d")` → `E_LOWERING "must be an NCL [N,C,L] tensor (lifted NCL buffer, physical NHWC [N,1,L,Cp]); NLC rank-3 input is not supported"`（hint: rewrite the graph to NCL）；
   - `ncl != tuple(xin_shape)` → `E_SHAPE_INFER "NCL shape != graph shape"`；
   - `xr` rank!=4 / N/C/H!=1 / W!=L → `E_LOWERING "not a lifted NCL Conv1d buffer"`；
   - `out_shape[0]!=N or out_shape[1]!=C or out_shape[2]!=1` → `E_SHAPE_INFER "output shape %r != [%d,%d,1]"`；
   - 通过则写 view `{"kind":"gap","src","ready":dict(xr),"N","H":1,"W":L,"C","Cp","logical_shape","out_rank":3,"name"}`，复用现有 GAP emit（kernel/fallback）。
   - **无 N>1 门禁**：实测 N>1 兼容（GAP kernel/fallback 逐 batch N-aware），故支持并测试。
4. **`_materialize_gap`**：新增 `elif len(out_shape)==3` 分支 → ready `{"buf","rank":3,"N","H":1,"W":1,"L":1,"C","Cp","logical_shape","ncl1d":True,"ncl_logical_shape":out_shape}`（物理 `[N,1,1,Cp]`）。rank-2/rank-4 分支不变。

## 布局 / io_entry 契约

- 输入（rank-3 NCL `[N,C,L]`）：`logical_layout=NCL, logical_shape=[N,C,L]`；`physical_layout=NHWC, physical_shape=[N,1,L,Cp]`；`channel_pad=Cp, channel_logical=C, dtype=f16`。
- 输出（rank-3 `[N,C,1]`）：`logical_layout=NCL, logical_shape=[N,C,1]`；`physical_layout=NHWC, physical_shape=[N,1,1,Cp]`；`channel_pad=Cp, channel_logical=C, dtype=f16`。仅前 C 个输出通道有意义（padding 通道读回为 0，零 staging 输入下验证）。
- 内部 ready 保留 4D 物理形状 + `ncl1d/ncl_logical_shape` 标记，避免影响其他 rank-3(NLC) 算子。后续边界 IO/消费者可据 `ncl1d` 标记识别。

## 限制 / fail-closed（结构化诊断，不静默）

- rank-5 GAP 输入：输入注册处 `E_LOWERING "graph input 'x' has unsupported rank 5"`。
- NLC rank-3 输入（非 NCL）：`_lower_gap_rank3` 的 `ncl1d` 门禁 `E_LOWERING "...NLC rank-3 input is not supported"`。注：经 ONNX importer，rank-3 常量喂 GAP 会被按 NCL 解释（与 NCL 约定一致）并正确 lowering；仅当 `fold_constants=False` 使常量按 NLC `[N,L,C]` 物化（无 `ncl1d`）时才触发该门禁——这是防御性检查，覆盖非 NCL 源。
- 错误输出 shape `[N,C,2]` / 错误输出通道 `[N,7,1]`：importer shape 推导 `E_SHAPE_INFER "shape inference produced ..."`。
- 非 f16：`lower_graph(precision="f64")` → `E_LOWERING "unsupported lowering precision 'f64'"`；DOUBLE 图输入 → `E_LOWERING "unsupported dtype 'f64'"`；`compile_model(precision="f32")` → `E_DTYPE "P1 lowering computes in f16 only"`；`precision="f64"` → `E_DTYPE "unsupported --precision"`。
- 动态 shape：不在 Stage A 范围（importer 静态 shape 子集）。
- rank-4 GAP 行为逐字节不变（回归验证）。

## 测试与证据（主机/离线，2026-12-26）

新增自包含测试 `tools/test_xmnpu_onnx_gap1d.py`：独立 numpy fp32 参考（显式三重循环对 L 轴求均值，`sum/L`，不依赖 lowering 累加顺序）；与 lowering + GC interpret 对拍（f16 路径）；容差 atol=2e-2, rtol=2e-2（f16 舍入；实测远小于）。手动 staging（NCL logical ↔ NHWC `[N,1,L,Cp]` physical，legacy interpret env 字节，不依赖 io-ncl1d）。

复现（worktree 根，`PYTHONPATH=tools`，`TMPDIR=/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_gap1d`）：

```bash
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_gap1d.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_onnx_gap1d.py
# 回归（需 models/prepared + models/golden 本地只读 symlink 主仓，跑后删，不提交）：
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_ir.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv1d.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv1d_batch.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv_batch.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_p1_conv_diagnostics.py
PYTHONPATH=tools tools/mlvenv/bin/python tools/test_xmnpu_p1_lowering_extra.py
```

覆盖（正例 10 组，均检查 io_entry 字段 + 物理字节布局 `[N,1,1,Cp]` + padding 通道为 0）：
- 直接输入 NCL：N=1 C=5 L=13（不对齐 Cp=16，kernel note）；C=16 L=4（对齐）；C=8 L=1（退化单位均值）；C=3 L=260（多 tap kernel）；N=2 C=5 L=13；N=2 C=7 L=26。
- Conv1d→GAP 链式（独立 staging，Conv k3 pad1）：N=1、N=2（Conv 逐 batch + GAP kernel）。
- fallback 路径 L=1100（>1024，gather+tile_add，f16 累加）：N=1、N=2（note 检查 "gather+tile_add fallback"）。

负例 8 组（结构化 fail-closed）：rank5、nlc_const（fold_constants=False）、wrong_out_shape、wrong_out_channels、f64_precision、f64_input、f32_compile、f64_compile。

### 结果计数

| 测试 | 结果 |
|---|---|
| `test_xmnpu_onnx_gap1d.py`（新） | **111/111 PASS**，max_abs_error=**0.000464**（atol=2e-2） |
| `test_xmnpu_ir.py` | 36/36 |
| `test_xmnpu_lowering.py` | 311/311 |
| `test_xmnpu_onnx_conv1d.py` | 13/13 |
| `test_xmnpu_onnx_conv1d_batch.py` | 19/19 |
| `test_xmnpu_onnx_conv_batch.py` | 15/15 |
| `test_xmnpu_p1_conv_diagnostics.py` | 6/6 |
| `test_xmnpu_p1_lowering_extra.py` | 65/65（需 embedding_lookup/mnist 夹具，临时只读 symlink 主仓，跑后删） |
| `test_xmnpu_onnx_pool1d.py` | 基线未含（无 R82）→ 跳过 |

最大误差 0.000464（f16 路径，远低于 atol=2e-2）。无设备验证（仅主机/离线）。

## 备注

- `tools/xmnpu_dense.py:130 dense_f32_f16` 的 `RuntimeWarning: overflow encountered in cast` 为**预存在**（rank-4 GAP 同样出现），逻辑区输出正确，无害。
- 边界 IO（`pack_input/unpack_output` 的 rank-3 NCL 分支）在 `qwen/io-ncl1d` 分支，本任务不含；集成轮需协调两分支的 rank-3 NCL 边界处理。