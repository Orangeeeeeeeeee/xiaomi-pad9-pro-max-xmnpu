# P1 GlobalMaxPool：rank-4 NCHW + rank-3 NCL 主机 lowering（Stage A/B，2026-12-26）

状态：**Stage A 本地 86/86 PASS**（`tools/test_xmnpu_onnx_globalmaxpool.py`，rank-4 NCHW）；**Stage B 本地 76/76 PASS**（`tools/test_xmnpu_onnx_gmp1d.py`，rank-3 NCL 1D）。两者均主机/离线，f16 计算 vs 独立 numpy fp32 显式 max 参考，**逐位一致，最大绝对误差 0.0**。
**仅主机/离线**，不触设备/adb/su/NPU；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver；不做 README/SDK/docs 同步；不 push。
rank-4 2D 池化基线见 `notes/xmnpu-pooling.md`；rank-3 NCL 1D 池化见 `notes/xmnpu-p1-pool1d.md`；本提交**不改**上述路径，rank-4 MaxPool/AveragePool/GlobalAveragePool/Reduce/Conv 行为逐字节不变。

> **Stage B 增量基线**：本 Stage B 在分支 `qwen/gmp-rank3`（基线 `c5e6d21`，即 Stage A rank-4 提交）之上追加，**不含** main 的 R84 GAP1d / R85 Pool1d B；只动 GMP 最小增量 + 测试 + 本笔记，未 merge/cherry-pick main。集成时 lead 只 cherry-pick `c5e6d21` 之后的增量 commit 到 main（main 已有 R84/R85）。**注意**：`_init_state` rank-3 消费者元组（`:478`）与 main R84/R85 同点修改，cherry-pick 到 main 时该 hunk 或需 trivial 冲突解决（语义一致：把 `GlobalMaxPool` 加入 rank-3 NCL 消费者）。

## 范围（本提交落地）

- worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_globalmaxpool`，分支 `qwen/globalmaxpool`，基线 main `00f008a`。
- **Stage A**：`GlobalMaxPool` rank-4 **NCHW** `[N,C,H,W]` 主机 lowering。约束：**f16 计算、静态 shape、`N>=1`、`C,H,W>=1`**。
- 输入/输出契约：逻辑输入 `NCHW [N,C,H,W]`（或经现有 `Transpose [0,3,1,2]` 零拷贝视图路由的 NHWC 图输入，同 GAP 口径）；逻辑输出 `[N,C,1,1]`，物理 `NHWC [N,1,1,Cp]`，`Cp=align16(C)`（f16 行 16B 对齐，`PAD_ALIGN=16`）。
- **复用而非复制**：GlobalMaxPool 在 lowering 内展开为与 `ReduceMax axes={2,3} keepdims=1` **完全相同**的空间归约原语 `xmnpu_ops.reduce_f16 mode="max"`（`outer=N, D=H*W, inner=Cp`，调用点 `tools/xmnpu_lowering.py:4631`；对照 `_lower_reduce` 的同类调用 `:3231`）。**未引入新 ELF/kernel/runtime/plan ABI**，未复制池化/归约算法。
- 图输入/输出注册与物理布局沿用现有 rank-4 NCHW 契约（`pack_input`/`unpack_output`/`_io_entry`），`channel_pad=Cp`。

### 为何不用 GAP 式实现（决策依据）

- `tools/xmnpu_kernels_pool.py` 的 `POOL_OPS=("maxpool_f16","avgpool_f16","gap_f16")`；`gap_f16` 是**全局平均**专用内核（`parse_pool` 强制 `KH=H,KW=W,sh=sw=1,pads=0,cip=0` 且语义为 mean），**不存在 gap-max 内核**。
- 故选择**立即发射** ReduceMax 归约原语（而非 GAP 式 lazy view，因无 `_materialize_gmp` 内核可用）。NaN/平局语义因此与现有 ReduceMax 路径**逐位一致**（`tile_max_f16 -> np.maximum`）。

## 实现（`tools/xmnpu_lowering.py`，+73/-1）

1. **`LOWERING_OPS` 注册**（`:198`）：`"GlobalMaxPool": {"category": "pool", "strategy": "xmnpu_ops.reduce_f16 max over H*W (rank-4 NCHW f16; same primitive as ReduceMax axes={2,3} keepdims=1; NaN-propagating)"}`。
2. **模块 docstring**（`:49-52`）：新增 GlobalMaxPool 策略说明（reduce_f16 复用 + rank-3/5/NHWC fail-closed）。
3. **新增 `_lower_gmp(idx, node)`**（`:4575-4638`，插在 `_pool_fallback` 之前）：逐项校验后发射 `xops.reduce(self, xr["buf"], out_buf, "max", N, H*W, Cp, dtype="f16")`，`stats["reduce_ops"]+=1`，追加 note，注册 `ready[out]={"buf","rank":4,"N","H":1,"W":1,"C","Cp","logical_shape"}`。
4. **dispatch**（`:6267-6269`）：`GlobalAveragePool` 分支之后新增 `if op == "GlobalMaxPool": self._lower_gmp(idx, node); continue`。
5. **未支持 op 提示**（`:6355`）：池化列表补 `GlobalMaxPool`。

### importer 未改动（语义保持）

- `tools/xmnpu_onnx_importer.py` 的 `_pool_ctx`（`:3944-3969`）已支持 GlobalMaxPool：`check_attrs(())`（**无属性**）、`check_nouts({1})`、`check_inputs(1,1)`、dtype 门禁 `FLOAT_DTYPES`、rank 3..5 shape 推理 `out_shape=(shape[0],shape[1])+(1,)*(rank-2)`、常量折叠 `np.max(a, axis=axes, keepdims=True)`（**NaN 传播**）。
- 本提交**未改 importer 语义**；GlobalMaxPool shape 推理保持原样。lowering 仅在 rank-4 分支落地，rank-3/5 在 lowering 层 fail-closed（见下）。

### fail-closed 门禁（显式结构化错误码，不崩溃/不静默截断/不忽略属性）

`_lower_gmp` 与上游门禁逐项校验，任一不满足即抛 `XmnpuError`：

| 条件 | 错误码 | 触发点 / 消息要点 |
|---|---|---|
| 输入 rank != 4 且 != 3（rank-5 3-D / rank-2 / rank-1） | `E_LOWERING` | `_lower_gmp`：`only rank-4 NCHW and rank-3 NCL input are supported ...`（hint 指向 reshape 到 [N,C,H,W] 或 [N,C,L]）。rank-5 实际在**图输入 rank 门禁**先拒（`graph input 'x' has unsupported rank 5`）。**rank-3 NCL 自 Stage B 起支持**（路由到 `_lower_gmp_rank3`，见下文） |
| 输出 shape 非 `[N,C,1,1]`（rank!=4 或 H/W!=1） | `E_SHAPE_INFER` | `_lower_gmp`：`output shape %r not [N,C,1,1]`；上游 shape 推理对错误声明输出报 `E_SHAPE_INFER`（`declares shape ... but shape inference produced ...`） |
| 输入非正维度（N/C/H/W<=0） | `E_SHAPE_INFER` | `_lower_gmp`：`non-positive input shape` |
| NHWC 逻辑视图输入 | `E_LOWERING` | `_lower_gmp`：`NHWC logical input view is not supported; transpose the input to NCHW first (perm [0,3,1,2])`（需经 Transpose 视图，同 GAP） |
| 输入 buffer 布局不匹配（rank/N/H/W/C/Cp 不一致） | `E_LOWERING` | `_lower_gmp`：`input buffer layout mismatch` |
| 输出 N/C 与输入不一致 | `E_SHAPE_INFER` | `_lower_gmp`：`output shape != [N,C,1,1]` |
| `Cp > MAX_DIM`（65535，`xmnpu_ops.py:80`） | `E_LOWERING` | `_lower_gmp`：`channel pad Cp=%d exceeds MAX_DIM=%d` |
| 图输入 dtype 非支持（如 f64） | `E_LOWERING` | 图输入 dtype 门禁：`graph input 'x' has unsupported dtype 'f64'` |
| 动态（未解析）shape | `E_DYNAMIC_SHAPE` | importer：`graph input 'x' has unresolved dynamic dimension(s)` |
| 携带任意属性（GlobalMaxPool 无 ONNX 属性） | `E_ATTR_VALUE` | importer `check_attrs(())`：`attribute(s) not supported in v1`（绕过 ONNX checker 构造带属性节点可触达） |

> 无任何静默截断/忽略属性/半成品扩展；所有不支持分支均结构化 fail-closed。

## 语义与数值

- **max 语义**：对每个 `(n,c)` 取 `H*W` 窗口最大值；平局取首个（`np.maximum`/`tile_max_f16` 语义，与 ReduceMax 一致）。
- **NaN 传播**：窗口内存在 NaN → 输出 NaN（`np.maximum` 传播 NaN；importer 折叠用 `np.max` 亦传播 NaN）。测试验证 NaN 位置与参考逐位一致、非 NaN 通道逐位一致。
- **精度**：f16 计算。**max 在 f16 下逐位精确**（结果是输入值之一，无累加/舍入），故与 fp32 显式参考**最大绝对误差 0.0**（非 1–2 ULP 级别，而是 bit-exact）。
- **边界转换**：图 f32 输入在 staging（`pack_input`）时转 f16；输出 buffer 恒 f16，host 读回（`unpack_output`）f16→fp32 对拍；参考为 f16 舍入后输入的 max。
- **物理布局**：输出物理 `NHWC [N,1,1,Cp]`，`Cp>C` 时 padding 槽为 0（逻辑读回仅取前 C 通道）。

## 限制（Stage A 明确不支持，fail-closed）

- **rank-3 NCL GlobalMaxPool**：Stage A 仅 rank-4（`E_LOWERING`）；**Stage B 已落地 rank-3 NCL 支持**（见下文 Stage B 节，复用 ReduceMax 归约原语，非 GAP1d 升维路径）。
- **rank-5 3-D global pooling**：图输入 rank 门禁拒绝。
- **f64 图输入**：dtype 门禁拒绝（P1 内部计算恒 f16；f32 图输入经 staging 转 f16 支持）。
- **动态 shape**：importer `E_DYNAMIC_SHAPE` 拒绝（P1 仅静态 shape）。
- **NHWC 逻辑视图直接输入**：`E_LOWERING` 拒绝；需经 `Transpose [0,3,1,2]` 零拷贝视图路由（同 GAP 口径）。
- **错误输出 shape**：`E_SHAPE_INFER` 拒绝。
- **设备验证（Stage B）**：本提交仅主机/离线；真机 NPU 执行不在本 Stage（不触设备）。

## 测试与证据（主机/离线，2026-12-26）

- 命令：`tools/mlvenv/bin/python tools/test_xmnpu_onnx_globalmaxpool.py` → **86/86 PASS**。
- 参考：测试内 `_ref_gmp` 为**独立显式 numpy max**（`reshape(N,C,H*W).max(axis=2)`，fp32），非编译器归约捷径。
- 全链路：`import_onnx -> lower_graph(f16) -> compile_graph -> interpret`，输入经 `pack_input` staging、输出经 `unpack_output` 读回，并断言 io_entry 逻辑/物理布局与 `channel_pad`。

### 覆盖矩阵（86 断言全 PASS）

- **正例 shape/几何**：N=1/2/3；C 对齐（Cp==C，如 C=16/32）与 padding（Cp>C，如 C=3/5/7）；非方 H/W（3x4、5x6、7x7）；H=1（1x8）；W=1；`H=W=1`（D=1 归约快路径）；`D=49` 归约树。
- **数值**：负值/混合值/零/极值（±3.0e4）；全负/全正/全零扫描；f16 逐位一致（误差 0.0）。
- **布局路由**：NCHW 图输入（物理 NHWC）；NHWC 图输入经 `Transpose [0,3,1,2]` → NCHW 视图（误差 0.0）。
- **NaN**：输入 NaN → 输出 NaN（位置与参考一致），非 NaN 通道逐位一致。
- **f32 图输入**：staging 转 f16，参考为 f16 舍入后 max（误差 0.0）。
- **链式**：`GlobalMaxPool -> GlobalMaxPool`（[N,C,1,1] 上幂等，D=1）误差 0.0。
- **io 契约**：每例断言输入 `logical_layout∈{NCHW,NHWC}`/`physical_layout=NHWC`、输出 `logical_layout=NCHW`/`physical_layout=NHWC`、`channel_pad=align16(C)`、输入 staging 成功。
- **负例（结构化错误码）**：rank5→`E_LOWERING`；rank3→`E_LOWERING`；f64→`E_LOWERING`；动态→`E_DYNAMIC_SHAPE`；错误输出 shape（[N,C,2,2] / [N,C]）→`E_SHAPE_INFER`；带属性→`E_ATTR_VALUE`；NHWC 逻辑视图→`E_LOWERING`。
- **lowering 表**：`GlobalMaxPool ∈ LOWERING_OPS`、`category=pool`、`∈ lowering_supported_ops()`。

### 数值最大误差

- **0.0（逐位一致）**：max 在 f16 下精确（无累加），所有正例与 fp32 显式参考 bit-exact。无 1–2 ULP 容差需求。

## 回归结论（基线 00f008a，全部不退化）

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_ir.py` | 36/36 |
| `tools/test_xmnpu_lowering.py` | 311/311 |
| `tools/test_xmnpu_onnx_pool1d.py` | 92/92 |
| `tools/test_xmnpu_io_ncl1d.py` | 52/52 |
| `tools/test_xmnpu_onnx_conv1d.py` | 13/13 |
| `tools/test_xmnpu_onnx_conv1d_batch.py` | 19/19 |
| `tools/test_xmnpu_onnx_conv_batch.py` | 15/15 |
| `tools/test_xmnpu_p1_conv_diagnostics.py`（conv_diag） | 6/6 |
| `py_compile`（`xmnpu_lowering.py` + 新测试） | OK |

- **fixture 说明**：`models/prepared` 与 `models/golden/mnist.npz` 为临时只读 symlink（指向主仓），**均被 `models/.gitignore` 忽略（`prepared/`、`golden/*`），不入库**。`tools/test_xmnpu_lowering.py:896` 的 `np.load(GOLDEN)` **无 skip 守卫、依赖该 golden**，故保留 symlink 以维持 311/311 可复现；`tools/test_xmnpu_ir.py` 的 prepared 测试在无 symlink 时优雅 SKIP。未提交 symlink/tmp/`__pycache__`（`__pycache__/`、`*.pyc` 均 gitignore）。

---

# Stage B：rank-3 NCL 1D GlobalMaxPool（本提交落地，2026-12-26）

状态：**本地 76/76 PASS**（`tools/test_xmnpu_onnx_gmp1d.py`，主机/离线，f16 计算 vs 独立 numpy fp32 显式 max 参考，**逐位一致，最大绝对误差 0.0**）。仅主机/离线；不触设备/adb/su/NPU；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver；不做 README/SDK/docs 同步；不 push。

## Stage B 范围（落地）

- 分支 `qwen/gmp-rank3`，基线 `c5e6d21`（Stage A rank-4）。**Stage B**：`GlobalMaxPool` rank-3 **NCL** `[N,C,L]` 主机 lowering。约束：**f16 计算、静态 shape、`N>=1`、`C,L>=1`**。
- 输入/输出契约：逻辑输入 `NCL [N,C,L]`（rank-3 NCL 图输入经现有 ncl1d lift 为物理 `NHWC [N,1,L,Cp]`）；逻辑输出 `[N,C,1]`，物理 `NHWC [N,1,1,Cp]`，`Cp=align16(C)`。io_entry 符合现有 ncl1d 约定（`logical_shape [N,C,L]` / `physical [N,1,L,Cp]`，输出 `[N,C,1]` / `[N,1,1,Cp]`）。
- **复用而非复制**：与 rank-4 路径同一归约原语 `xmnpu_ops.reduce_f16 mode="max"`（`outer=N, D=L, inner=Cp`，调用点 `tools/xmnpu_lowering.py:4691`）——即 `ReduceMax axes={2,3} keepdims=1` 在 `[N,1,L,Cp]` 上的同一展开。**未引入新 ELF/kernel/runtime/plan ABI**，未复制池化/归约算法，未新增 GAP1d/`_pool_common_1d` 依赖（避免与 main R84/R85 冲突）。
- pack/unpack 复用现有 Stage C（`pack_input`/`unpack_output` 的 ncl1d 分支），未新增边界 helper。

## Stage B 实现（`tools/xmnpu_lowering.py`，+83/-22）

1. **`_init_state` rank-3 消费者元组**（`:478`）：把 `"GlobalMaxPool"` 加入 rank-3 NCL 消费者（原 `("Conv","ConvTranspose","MaxPool","AveragePool")`）→ GMP 消费的 rank-3 图输入触发 ncl1d lift（ready 条目 `rank=4, ncl1d=True, H=1, W=L, C, Cp, logical_shape (N,C,1,L)`）。
2. **`_lower_gmp` dispatch**（`:4601-4603`）：`len(in_shape)==3` 时路由到新增 `_lower_gmp_rank3`；rank!=4 错误消息改为 "only rank-4 NCHW and rank-3 NCL input are supported ... rank-5 3-D global max pooling is not lowered yet"，hint 改 "[N,C,H,W] or [N,C,L]"。**rank-4 路径其余逐字节不变**。
3. **新增 `_lower_gmp_rank3(node, in_shape)`**（`:4647-4698`，插在 `_lower_gmp` 与 `_pool_fallback` 之间）：校验输出 shape `[N,C,1]`（否则 `E_SHAPE_INFER`）；`N,C,L>=1`（否则 `E_SHAPE_INFER`）；`_ensure_ready(xin)`；**`if not xr.get("ncl1d") or xr.get("rank")!=4 or xr.get("H")!=1: raise E_LOWERING`**（plain NLC rank-3 buffer fail-closed）；`(N,W,C,Cp)!=(N,L,C,Cp)`→`E_LOWERING` layout mismatch；输出 N/C 不一致→`E_SHAPE_INFER`；`Cp>MAX_DIM`→`E_LOWERING`；发射 `xops.reduce(self, xr["buf"], out_buf, "max", N, L, Cp, dtype="f16")`；`stats["reduce_ops"]+=1`；注册 `ready[out]={"buf","rank":4,"N","H":1,"W":1,"C","Cp","logical_shape":(N,C,1,1),"ncl1d":True,"ncl_logical_shape":(N,C,1)}`（`ncl1d=True` 使 io_entry/pack/unpack 走 NCL 约定）。
4. **`LOWERING_OPS`**（`:199`）与**模块 docstring**（`:49`）：strategy 更新为 "rank-4 NCHW and rank-3 NCL f16"。
5. **dispatch 表**（`:6328-6329`）与未支持 op 提示：Stage A 已含 `GlobalMaxPool`，本 Stage 不变。

### Stage B importer 未改动（语义保持）

- `tools/xmnpu_onnx_importer.py` 的 `_pool_ctx`（`:3944-3969`）已支持 GlobalMaxPool rank 3..5 shape 推理与常量折叠 `np.max`（NaN 传播）；本 Stage **未改 importer**。rank-3 NCL 的图输入/输出 io_entry 由 lowering 层 ncl1d 约定处理。

### Stage B fail-closed 门禁（新增/收紧，结构化错误码）

| 条件 | 错误码 | 触发点 / 消息要点 |
|---|---|---|
| rank-3 输入非 ncl1d lift buffer（plain NLC rank-3 / const NLC） | `E_LOWERING` | `_lower_gmp_rank3`：`rank-3 input %r must be the NCL [N,C,L] lifted buffer (physical NHWC [N,1,L,Cp]); plain NLC rank-3 buffers are not supported` |
| rank-3 输入 buffer 布局不匹配（N/W/C/Cp 不一致） | `E_LOWERING` | `_lower_gmp_rank3`：`input buffer layout mismatch` |
| rank-3 输出 shape 非 `[N,C,1]`（rank!=3 或 L!=1） | `E_SHAPE_INFER` | `_lower_gmp_rank3`：`output shape %r not [N,C,1]`；上游 shape 推理对错误声明输出报 `E_SHAPE_INFER` |
| rank-3 输出 N/C 与输入不一致 | `E_SHAPE_INFER` | `_lower_gmp_rank3`：`output shape != [N,C,1]` |
| rank-3 输入非正维度（N/C/L<=0） | `E_SHAPE_INFER` | `_lower_gmp_rank3`：`non-positive input shape` |
| rank-3 `Cp > MAX_DIM`（65535） | `E_LOWERING` | `_lower_gmp_rank3`：`channel pad Cp=%d exceeds MAX_DIM=%d` |
| rank!=3 且 rank!=4（rank-5 3-D / rank-2 / rank-1） | `E_LOWERING` | `_lower_gmp`：`only rank-4 NCHW and rank-3 NCL input are supported ...`（rank-5 实际在图输入 rank 门禁先拒） |

> rank-4 既有门禁（NHWC 逻辑视图、布局不匹配、输出 shape、非正维度、Cp>MAX_DIM、f64、动态 shape、属性）逐字节保留，见 Stage A 表。无任何静默截断/忽略属性。

## Stage B 语义与数值

- **max 语义**：对每个 `(n,c)` 取 `L` 窗口最大值；平局取首个（`np.maximum`/`tile_max_f16` 语义，与 ReduceMax 一致）。
- **NaN 传播**：窗口内存在 NaN → 输出 NaN（`tile_max_f16 -> np.maximum` 传播 NaN；importer 折叠用 `np.max` 亦传播 NaN）。测试验证 NaN 位置与参考逐位一致、非 NaN 通道逐位一致。
- **精度**：f16 计算。**max 在 f16 下逐位精确**（结果是输入值之一，无累加/舍入），与 fp32 显式参考**最大绝对误差 0.0**（bit-exact）。
- **reduce 树**：`_reduce_rows_inner`（`tools/xmnpu_ops.py:481-542`）对 `D=L` 做对成树归约；`L=1` 走 `D==1` copy2d 快路径；奇数 `L` 有 tail 行；`inner=Cp` 需 `Cp%8==0` 且 `Cp<=MAX_DIM`（`Cp=align16(C)` 恒满足 `%8==0`）。
- **边界转换**：图 f32 输入 staging（`pack_input`）转 f16；输出 buffer 恒 f16，host 读回（`unpack_output`）f16→fp32 对拍；参考为 f16 舍入后输入的 max。
- **物理布局**：输出物理 `NHWC [N,1,1,Cp]`，`Cp>C` 时 padding 槽为 0（逻辑读回仅取前 C 通道）。

## Stage B 限制（明确不支持，fail-closed）

- **plain NLC rank-3 buffer / const NLC rank-3 buffer → GMP**：`E_LOWERING`（需 ncl1d lift buffer；const 在 `fold_constants=True` 下被 importer 常量折叠，`fold_constants=False` 下到达 lowering 并被本门禁拒）。
- **rank-5 3-D global pooling**：图输入 rank 门禁拒绝（`E_LOWERING`）。
- **f64 图输入**：dtype 门禁拒绝（P1 内部计算恒 f16；f32 图输入经 staging 转 f16 支持）。
- **动态 shape**：importer `E_DYNAMIC_SHAPE` 拒绝。
- **rank-3 通道交换视图（Transpose [0,2,1]）**：`E_LOWERING`（transpose 门禁仅 `p[2]==2`）。
- **错误输出 shape**：`E_SHAPE_INFER` 拒绝。
- **设备验证（Stage B）**：仅主机/离线；真机 NPU 执行不在本 Stage（不触设备）。reduce_f16 max 原语已在 ReduceMax 路径真机验证（同原语），预期无需新内核。

## Stage B 测试与证据（主机/离线，2026-12-26）

- 命令：`tools/mlvenv/bin/python tools/test_xmnpu_onnx_gmp1d.py` → **76/76 PASS**。
- 参考：测试内 `_ref_gmp1d` 为**独立显式 numpy fp32 max**（per-(n,c) 循环 over L，无 reshape/axis 捷径），NaN 语义：任一 NaN→NaN，否则取大；平局保留。`_ref_gmp4` 为 rank-4 spot-check 参考。
- 全链路：`import_onnx -> lower_graph(f16) -> compile_graph -> interpret`，输入经 `pack_input` staging（NCL→NHWC `[N,1,L,Cp]` f16）、输出经 `unpack_output` 读回（→逻辑 NCL `[N,C,1]` f32），并断言 io_entry 逻辑/物理布局与 `channel_pad`（Stage C ncl1d 边界）。

### Stage B 覆盖矩阵（76 断言全 PASS）

- **正例 shape/几何**：N=1/2/3；C 对齐（Cp==C，C=16/32）与 padding（Cp>C，C=3/5/6/7）；`L=1`（D=1 快路径）；非 2 的幂 L（12）；奇数 L（49，归约树 tail 行）；长 L=520（深归约树，多 band）；`L=8/64`（2 的幂）。
- **数值**：负值/混合值/零/极值（±3.0e4）；全负/全正/全零扫描；f16 逐位一致（误差 0.0）。
- **NaN**：输入 NaN → 输出 NaN（位置与参考一致），非 NaN 通道逐位一致。
- **f32 图输入**：staging 转 f16，参考为 f16 舍入后 max（误差 0.0）。
- **链式**：`GlobalMaxPool -> GlobalMaxPool`（[N,C,1] 上幂等，D=1）误差 0.0。
- **rank-4 回归 spot-check**：NCHW `[N,C,H,W]`（2x5x3x4、1x16x1x1）io 布局 + 数值（误差 0.0），Stage A 行为不变。
- **io 契约**：每例断言输入 `logical_layout=NCL`/`physical_layout=NHWC`/`logical_shape [N,C,L]`/`physical [N,1,L,Cp]`/`channel_pad=align16(C)`/`channel_logical=C`、输出 `logical_shape [N,C,1]`/`physical [N,1,1,Cp]`/`channel_pad`、输入 staging 成功。
- **负例（结构化错误码）**：rank5→`E_LOWERING`；f64→`E_LOWERING`；动态→`E_DYNAMIC_SHAPE`；错误输出 shape（[N,C,2] / [N,C]）→`E_SHAPE_INFER`；rank-3 通道交换视图（Transpose [0,2,1]）→`E_LOWERING`；const NLC buffer（fold_constants=False）→`E_LOWERING`。
- **lowering 表**：`GlobalMaxPool ∈ LOWERING_OPS`、`category=pool`、`∈ lowering_supported_ops()`。

### Stage B 数值最大误差

- **0.0（逐位一致）**：max 在 f16 下精确（无累加），所有正例与 fp32 显式参考 bit-exact。无 1–2 ULP 容差需求。

## Stage B 回归结论（基线 c5e6d21，全部不退化）

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_onnx_gmp1d.py`（新增，Stage B） | 76/76 |
| `tools/test_xmnpu_onnx_globalmaxpool.py`（Stage A rank-4） | 86/86 |
| `tools/test_xmnpu_ir.py` | 36/36 |
| `tools/test_xmnpu_lowering.py` | 311/311 |
| `tools/test_xmnpu_onnx_pool1d.py` | 92/92 |
| `tools/test_xmnpu_io_ncl1d.py` | 52/52 |
| `tools/test_xmnpu_onnx_conv1d.py` | 13/13 |
| `tools/test_xmnpu_onnx_conv1d_batch.py` | 19/19 |
| `tools/test_xmnpu_onnx_conv_batch.py` | 15/15 |
| `tools/test_xmnpu_p1_conv_diagnostics.py`（conv_diag） | 6/6 |
| `py_compile`（`xmnpu_lowering.py` + 新测试 + Stage A 测试） | OK |

- **fixture 说明**：`models/prepared/mnist.onnx` 与 `models/golden/mnist.npz` 为临时只读 symlink（指向主仓），跑完即删；`models/.gitignore` 忽略 `prepared/`、`golden/*`，不入库。未提交 symlink/tmp/`__pycache__`。

---

## 遗留 / 后续（非本 Stage）

- ~~rank-3 NCL GlobalMaxPool~~：**本 Stage B 已落地**（复用 ReduceMax 归约原语，非 GAP1d/`_pool_common_1d` 升维路径；避免与 main R84/R85 冲突）。
- rank-5 3-D global pooling：需图输入 rank 门禁 + 3-D 归约原语扩展。
- NHWC 直接逻辑视图：需 `_materialize`/布局感知归约（当前经 Transpose 视图支持）。
- Stage B 真机 NPU 验证：reduce_f16 max 原语已在 ReduceMax 路径真机验证过（同原语），本 op 复用该原语，预期无需新内核；待 lead 排期真机最小用例（持锁/超时）。