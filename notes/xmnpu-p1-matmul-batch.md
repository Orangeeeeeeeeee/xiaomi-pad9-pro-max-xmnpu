# P1 MatMul 主机 lowering（batched rank-3 [B,M,K] + rank-2 materialized M>1）

日期：2026-12-26。分支 `qwen/matmul-batch`（基线 main `e9b0ab9`，Round71）实现 batched rank-3；
分支 `qwen/matmul-rank2-m`（基线 `645e458`）扩展 rank-2 materialized A（M>1），见文末「扩展」节；
分支 `qwen/gemm-rank2-m`（基线 `c2adf39`，已含 matmul-rank2-m）扩展 **Gemm rank-2 materialized A（M>1）**，
见文末「扩展：Gemm rank-2」节。
分支 `qwen/gemm-full-c`（基线 `ea2496e`，已含 gemm-rank2-m）扩展 **Gemm rank-2 M>1 完整
[M,N] 矩阵 C 与 [M,1] 行广播 C**，见文末「扩展：Gemm 完整 C / 行广播 C」节；
见文末「扩展：Gemm rank-2」节；
分支 `qwen/matmul-b-rank3`（基线 `ea2496e`，Round74，已含 Gemm M>1）扩展 **batched MatMul 常量 rank-3 B
`[B,K,N]`（逐 batch 权重）+ 可选 A rank-2 广播**，见文末「扩展：常量 rank-3 B」节；
分支 `qwen/matmul-b-broadcast`（基线 `a0f0c8e`，已含常量 rank-3 B）扩展 **rank-3 batch 维广播（batch=1）**：
A `[1,M,K]`×B `[B,K,N]` 与 A `[B,M,K]`×B `[1,K,N]` 两方向，见文末「扩展：batch 维广播（batch=1）」节。
分支 `qwen/gemm-transa`（基线 main `69212df`，已含 R97）扩展 **Gemm rank-2 `transA=1` 常量 A**：
常量 A `[K,M]` 转置物化为物理 NLC `[M,K]` f16 后复用现有 rank-2 Gemm/MatMul 路径，
见文末「扩展：Gemm transA=1 常量 A」节。
分支 `qwen/gemm-transa-dyn`（基线 main `cacf090`，已含 R99 常量 transA=1）扩展 **Gemm rank-2 `transA=1` 动态 A**：
动态 A（图输入/上游 op 输出）`[K,M]` f16 在 lowering 中经每输出行一个 copy2d 节点转置物化为物理
`[M, Cp=_align(K)]` f16 后复用现有 rank-2 Gemm 1x1-conv GEMM 路径，见文末「扩展：Gemm transA=1 动态 A」节。
**仅主机/离线**：不触设备/adb/su/NPU；不改 guard/preflight/ELF/内核库/plan ABI；不 push；
不改变 rank-2 MatMul `M==1`/Gemm `M==1` 现有行为；不引入新默认行为/阈值。

## 目标

ONNX `MatMul` 的 **A rank-3 `[B,M,K]` × B 常量 rank-2 `[K,N]` → 输出 rank-3 `[B,M,N]`**
的主机 lowering（f16、静态 shape）。保持现有 f16 数据/布局约定与数值语义；与独立 numpy
参考数值一致、batch 之间无污染、rank-2 现有行为不变。未支持组合继续清晰 fail-closed。

## 现状（基线 e9b0ab9）

- `_lower_gemm`（`tools/xmnpu_lowering.py:5269`）对 `len(out_shape) != 2` 一律 `E_LOWERING`
  （`batched/rank-%d MatMul is not supported in P1 lowering`，:5276-5278），即 batched/rank-d
  MatMul 未支持；B 必须常量 initializer。
- rank-2 路径：A 物化 rank-2 `[1,Cp]` 且 `M==1` 时走单图 1x1 conv GEMM；`M!=1` 报
  `E_LOWERING`（`A materialized rank-2 matmul with M=%d > 1 is unsupported`，:5412-5413）。
- rank-3 图输入（非 Conv/ConvTranspose 消费）注册为 NLC 线性 ready
  `{"rank":3,"N":N,"L":L,"C":C,"Cp":_align(C)}`（`tools/xmnpu_lowering.py:482-488`），
  IO 层 `_io_entry` rank-3 非 ncl1d → `logical/physical_layout="linear"`、
  `physical_shape=[N,L,Cp]`（:6137-6147）。MatMul 的 A 保持该 NLC rank-3 布局。

## 设计与实现（逐 batch 分解，复用现有单图 GEMM，无新 ABI/内核）

每个 batch `b` 就是一次标准的单图 1x1 conv GEMM，host `interpret` 顺序执行；新增的只有
batch 维的 copy2d 抽取/拼装。核心恒等式：1x1 conv 计算
`out[b,h,oc] = Σ_{k<K} A[b,h,k]·W[k,oc]`，kernel 在 `c>=K` / `oc>=N` 处置零以吸收通道 padding，
与 f16 NLC 布局约定一致。

1. **分发**（`tools/xmnpu_lowering.py:5272-5275`）：`_lower_gemm` 开头
   `if len(out_shape)==3: self._lower_matmul_batch(...); return`，在既有 `len!=2` 检查之前；
   rank-2 路径（:5279+）完全未动。
2. **`_lower_matmul_batch`**（`tools/xmnpu_lowering.py:5449-5534`）：
   - 校验链（全部 fail-closed，见下）→ `W_mat = _const_array(B).astype(f32).reshape(K,N)`。
   - A 必须是物化 rank-3 NLC `[B,M,Cp]`：`ar=_ensure_ready(A)`，要求 `ar["rank"]==3 且
     ar["N"]==B 且 ar["L"]==M 且 ar["C"]==K 且 ar["Cp"]==_align(K)`（:5496-5505）。
   - 1x1 conv 权重 `Wconv[oc,0,0,c]=W[c,oc]`（`Wconv[:N,0,0,:K]=W_mat.T`，:5510-5511），转 f16。
   - 逐 batch：`copy2d(A_buf → xin_scratch, rows=M, copy=Cp, src_off=b*M*Cp)` 抽取
     `A[b]`（:5517-5518）→ `_emit_stock_conv(xin, w16, H=M, W=1, C=Cp, OC=OCp, KH=KW=1, pad=0)`
     到 `bout_scratch`（:5521）→ `copy2d(bout → out_buf, rows=M, copy=OCp, dst_off=b*M*OCp)`
     拼装（:5528-5529）。
   - 输出 ready：`{"rank":3,"N":B,"L":M,"C":N,"Cp":OCp,"logical_shape":out_shape}`（:5533-5534），
     与 `_io_entry`/`unpack_output` 的 rank-3 线性约定一致（`phys[:,:,:N]`）。
3. **缓冲定尺寸 batch-aware**：copy2d 输出 `need_dst=(dst_off+(rows-1)*dst_row+copy)*elem`
   （`tools/xmnpu_graph_compiler.py:681,690-694`），末 batch 拼装把输出缓冲增长到
   `B*M*OCp*2`；`_finish` 对写图输出的最后 copy2d 设 `out_bytes=2*B*M*OCp`（rank-3 分支，
   `tools/xmnpu_lowering.py:5916-5917`）。GC `add_buf` 取 max（`graph_compiler:535`），无需改动。

## 支持范围

- `MatMul`，A rank-3 `[B,M,K]`（B≥1），B 常量 rank-2 `[K,N]` initializer，输出 `[B,M,N]`，f16，静态 shape。
- 覆盖 B=1/2/3、M=1/2/4/5、K=3/4/8/16、N=3/4/6/16（含通道对齐与非对齐 padding 组合）。
- 输出可作图输出或中间值（缓冲定尺寸由 copy2d `dst_off` 决定，与是否图输出无关）。

## 限制 / fail-closed（均给出清晰诊断，不静默降级）

- **B 非常量**（图输入/动态权重）→ `E_LOWERING`「B operand must be a constant initializer」(:5473-5475)。
- **B rank-3 / broadcast** → `E_SHAPE_INFER`「batched MatMul B weight shape … unsupported (need rank-2 [K,N])」(:5477-5479)。本任务不要求 broadcast B。
- **batched Gemm**（rank-3 输出）→ 由 importer 拒绝 `E_SHAPE_INFER`「Gemm requires 2-D A and B (use MatMul for batched inputs)」(`tools/xmnpu_onnx_importer.py:3163`)；不要求 batched Gemm。
- **A rank>3**（如 rank-4）→ 落回 `len!=2/!=3` 分支 `E_LOWERING`「batched/rank-%d MatMul is not supported」(:5276-5278)。
- **A 非 NLC/物化 rank-3**（flatten 视图、rank-2/rank-4 操作数）→ `E_LOWERING` 带 hint(:5497-5503)。
- **A/B 形状不兼容**（K/N 不匹配、A batch/M 与输出不符）→ `E_SHAPE_INFER`(:5486-5492)。
- **单 batch GEMM 超 stock conv smem** → `_NeedConvGen` 转 `E_LOWERING`「batched MatMul per-batch GEMM … exceeds stock conv smem and xmnpu_convgen batched GEMM is not wired」(:5522-5527)。convgen batched GEMM 未接入本 lowering，属后续工作；实测 M≲512（Cp=OCp=16）在 smem 0x80000 内。
- **rank-2 MatMul `M==1`/Gemm 行为不变**：rank-2 `M==1` 仍走原路径；Gemm `M>1` 仍 `E_LOWERING`。
  （rank-2 MatMul `M>1` 已在 `qwen/matmul-rank2-m` 扩展中支持，见文末「扩展」节。）

## 数值与误差

- 参考：独立 numpy fp64 累加、显式 batch/row/col/k 循环的 MatMul（不调用 `numpy.matmul`）。
- 对拍路径：`import_onnx → L.lower_graph(f16) → pack 物理 [B,M,Cp] → GC.compile_graph/interpret → unpack [:,:,:N]`。
- 容差：atol=rtol=2e-2（与 conv1d/conv2d batch 套件一致）。f16 误差来源为操作数与累加结果的
  f16 舍入；K 保持 modest 使累加误差远小于该界。**实测最大误差 0.0064**（B=2,M=2,K=16,N=16），
  其余 ≤0.0037，全部 << 2e-2。

## 测试

新增 `tools/test_xmnpu_onnx_matmul_batch.py`（自包含，19 项）：
- 正例 7 组形状（B=2/3/1，M=1/2/4/5，K=3/4/8/16，N=3/4/6/16）各含 shape/layout + numeric 断言。
- 负例 5 项：非常量 B、batched Gemm、B rank-3、A rank-4、rank-2 M>1（均断言错误码与关键消息）。
- rank-2 回归 2 项：rank-2 `M==1` 数值通过；rank-2 `M>1` 仍 fail-closed。
- **结果：19 passed, 0 failed。**

回归（主机）：
- `tools/test_xmnpu_lowering.py`：**311/311**（需临时只读链接 `models/prepared/mnist.onnx` +
  `models/golden/mnist.npz` 夹具，跑完删除；`models/.gitignore` 忽略 prepared//golden/*，夹具不入库）。
- `tools/test_xmnpu_ir.py`：**36/36**（`models/prepared` 不存在时 `test_real_models_prepared` 跳过；
  与夹具删除后的干净工作树一致）。
- `tools/test_xmnpu_model_lib.py`：6/8，2 项失败为环境性（工作树缺 `models/onnx/super_resolution.onnx`、
  `models/golden/mobilenetv2_int8.npz` 下载夹具，主仓存在），与本改动无关；MatMul/Gemm 回归在通过的 6 项内。
- `py_compile`：`xmnpu_lowering.py`、`test_xmnpu_onnx_matmul_batch.py` 均通过。

## 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_matmul_batch"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_matmul"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_batch.py     # 19/19
tools/mlvenv/bin/python tools/test_xmnpu_ir.py                    # 36/36（prepared 缺失则跳过）
# lowering 311/311 需夹具（跑完删除）：
MAIN="/vol1/1000/DeepSeek 工作区/小米Pad项目"
mkdir -p models/prepared models/golden
ln -sf "$MAIN/models/prepared/mnist.onnx" models/prepared/mnist.onnx
ln -sf "$MAIN/models/golden/mnist.npz"    models/golden/mnist.npz
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py              # 311/311
rm -f models/prepared/mnist.onnx models/golden/mnist.npz; rmdir models/prepared
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_matmul_batch.py
```

## 改动文件

- `tools/xmnpu_lowering.py`：+91 行（rank-3 分发 :5272-5275 + `_lower_matmul_batch` :5449-5534）。
- `tools/test_xmnpu_onnx_matmul_batch.py`：新增（19 项自包含测试）。
- `notes/xmnpu-p1-matmul-batch.md`：本笔记。

**host-only / 无设备**：全部验证经 GC `interpret` 对拍独立 numpy 参考完成；未触设备/NPU，
真机验证待后续（仅本地通过）。

## 扩展：rank-2 materialized A（M>1）— 分支 `qwen/matmul-rank2-m`（基线 `645e458`）

> 本节为 `qwen/matmul-rank2-m` 分支对 rank-2 materialized A（M>1）的扩展。上文「限制」节中
> 「rank-2 MatMul `M>1` 仍 `E_LOWERING`」描述的是基线 `qwen/matmul-batch`（`645e458` 之前）行为；
> 本分支已将 rank-2 MatMul `M>1` 纳入支持（Gemm 与 `M==1` 行为不变）。

### 范围

- ONNX `MatMul`，A rank-2 `[M,K]`（**物化**，M>1）× B 常量 rank-2 `[K,N]` → 输出 rank-2 `[M,N]`，
  f16，静态 shape。
- `M==1` 保持原单行路径（`conv_H=1`，字节一致）；`Gemm` rank-2 M>1 仍 fail-closed
  （bias/alpha/beta 语义不变；batched/rank-2 Gemm M>1 不在范围）。

### 实现（复用现有单图 1x1 conv GEMM，无新 ELF/内核/运行时/逐 batch copy2d）

A `[M,K]` 物化为物理 `[M,Cp]` row-major（ready rank2 `N=M`、`Cp=_align(K)`）；现有单图
1x1 conv GEMM 将其读作 `[H=M, W=1, C=Cp]`，**一次 conv 产生 M 行**。核心恒等式
`out[h,oc] = Σ_{k<K} A[h,k]·W[k,oc]`，kernel 在 `c>=K`/`oc>=N` 处置零吸收通道 padding，
与 f16 NC 布局约定一致。改动点（`tools/xmnpu_lowering.py`，rank-2 分支）：

- fail-closed 条件改为 `if M != 1 and node.op != "MatMul"`（:5415-5418）——`Gemm` M>1 仍拒绝，
  `MatMul` M>1 放行。
- `conv_H = M`（:5423）：`M==1` → `conv_H=1`（原路径字节一致）；`M>1` → `conv_H=M` 行，
  输出 `[M,OCp]` == rank-2 NC 物理 `[N=M, Cp=OCp]`。
- `_emit_stock_conv` 抛 `_NeedConvGen` 且 `M>1` → 显式 `E_LOWERING`「rank-2 MatMul [M,K,N]
  exceeds stock conv smem and convgen rank-2 M>1 lowering is not wired」（:5428-5434）；
  `M==1` 仍走 convgen 回退（不变）。

改动文件：`tools/xmnpu_lowering.py`（rank-2 分支 +18/-2）、`tools/test_xmnpu_onnx_matmul_batch.py`
（第 13 项行为变更）、`tools/test_xmnpu_onnx_matmul_rank2_m.py`（新增）、本笔记。

### 测试

- 新增 `tools/test_xmnpu_onnx_matmul_rank2_m.py`（自包含，**24 项**）：
  - 正例 8 组形状（M=2/3/4/5，K=3/4/5/7/8/16，N=3/4/5/6/8/16，含通道对齐与非对齐 padding）
    各含 shape/layout + numeric 断言。
  - 负例 5 项：非常量 B、B rank-3/broadcast、A rank-4、Gemm M>1、K 不匹配（断言错误码与关键消息）。
  - 回归 2 项：rank-2 MatMul `M==1` 数值通过；rank-2 Gemm `M==1` 数值通过（bias/alpha/beta 不变）。
- 旧 `tools/test_xmnpu_onnx_matmul_batch.py` 第 13 项由「rank-2 M>1 fail-closed」改为
  「rank-2 M>1 supported numeric」（**行为变更**：该能力现已支持，非为变绿而改）。
- **结果：新测试 24 passed, 0 failed；旧测试 19 passed, 0 failed。**

### 数值与误差

- 参考：独立 numpy fp64 累加、显式 row/col/k 循环的 MatMul（**不调用 `numpy.matmul`**），
  并与 `numpy.matmul` 交叉验证参考自身（ref self-check）。
- 对拍路径：`import_onnx → L.lower_graph(f16) → pack 物理 [M,Cp] → GC.compile_graph/interpret
  → unpack [:,:N]`。
- 容差：atol=rtol=2e-2。**实测最大误差 0.007284**（M=5,K=16,N=8），次大 0.004892（M=2,K=16,N=16），
  其余 ≤0.0029，全部 << 2e-2。

### 限制 / fail-closed（均结构化诊断，不静默降级）

- `Gemm` rank-2 M>1 → 仍 `E_LOWERING`「A materialized rank-2 matmul with M=%d > 1 is unsupported」
  （:5415-5418）；bias/alpha/beta 语义不变。
- stock conv smem 不足且 `M>1` → `E_LOWERING`「convgen rank-2 M>1 lowering is not wired」
  （:5428-5434）；convgen rank-2 M>1 未接入本 lowering，属后续工作。
- B 非常量 / B rank-3 broadcast / A rank>3 / K 不匹配 → 均 `E_LOWERING` / `E_SHAPE_INFER` 结构化拒绝。

### host-only / 无设备（扩展部分）

仅主机/离线：全部验证经 GC `interpret` 对拍独立 numpy 参考完成；未触设备/adb/su/NPU；
不改 guard/preflight/ELF/内核库/plan ABI；真机验证待后续（仅本地通过）。

## 扩展：Gemm rank-2 materialized A（M>1）— 分支 `qwen/gemm-rank2-m`（基线 `c2adf39`）

> 本节为 `qwen/gemm-rank2-m` 分支对 **Gemm rank-2 materialized A（M>1）** 的扩展，建立在
> `qwen/matmul-rank2-m`（rank-2 MatMul M>1）之上。上文「扩展：rank-2 materialized A」节中
> 「`Gemm` rank-2 M>1 仍 fail-closed / `E_LOWERING`」描述的是 `qwen/matmul-rank2-m` 当时行为；
> 本分支已将 **Gemm rank-2 M>1 纳入支持**（`M==1` Gemm 行为字节不变；batched/rank-3 Gemm 不变）。

### 范围

- ONNX `Gemm`，A rank-2 `[M,K]`（**物化**，M>1）× B 常量 rank-2，`transA` 仅 0。
  `transB=0`：B `[K,N]`；`transB=1`：B `[N,K]`（W 转置为 `[K,N]`）。输出 rank-2 `[M,N]`，f16，静态 shape。
- 语义严格 ONNX Gemm：`Y = alpha * A' @ B' + beta * C`；`alpha`/`beta` 默认 1.0，均支持任意有限值
  （实测组合 1/1、0.5/2、2/1）。
- 复用 rank-2 MatMul 的 1x1 conv GEMM 路径（`conv_H=M`）：**一次 conv 产生 M 行**，无新 ELF/内核/运行时，
  无逐 batch copy2d。

### 实现（`tools/xmnpu_lowering.py` rank-2 分支，3 处改动）

- **alpha 作用在权重上**：`W_mat = W_mat * alpha`（:5322，既有逻辑）在 `Wconv` 填充**之前**完成，
  `Wconv[:N,0,0,:K]=W_mat.T` 填充到对齐 OCp/Cp 时 padding 保持零，**不漏缩放**（alpha 只作用于有效 K×N 区）。
- **C 处理按 M 分流**（:5330-5358）：
  - `M==1`：**字节一致保留旧逻辑**（`carr.size==N` → 列 bias；其余 `E_SHAPE_INFER`）。
    注：M==1 时 `M*N==N`，旧 `elif carr.size==M*N: bias=None` 为死分支（首支已捕获），保留以保字节一致。
  - `M>1`：**仅列广播 C**——标量（`carr.size==1`）→ `bias=np.full(N, beta*scalar)`；
    `[N]` 或 `[1,N]` → `bias=beta*carr.reshape(N)`；**其它形状（含完整 `[M,N]` 矩阵、`[M,1]` 行广播）
    → 结构化 `E_SHAPE_INFER`**「C shape … unsupported for rank-2 M=%d lowering (supported: omitted,
    scalar, [N], [1,N] column broadcast; full [M,N] matrix C is not wired)」。
    **修复旧代码静默 `bias=None` 缺陷**：旧实现对完整 `[M,N]` C 置 `bias=None` 会丢弃 `beta*C` 给出错误数值；
    现改为显式拒绝。`[M,1]`（行广播，非列广播）亦保守拒绝。
- **fail-closed 条件**（:5433-5441）：`if M != 1 and node.op != "MatMul"` →
  `if M != 1 and node.op not in ("MatMul", "Gemm")`——放行 Gemm M>1；其余 op M>1 仍拒绝。
- **bias 组合**：`beta*C` 经 `_bias_broadcast(conv_out, bp, rows=M, OCp, out_buf)`（:5479+）以
  `tile_add_f16` 逐行加列广播 bias（每行同一 bias，rows=M 复制 M 次），与 `alpha*A@B` 结果相加。
- **_NeedConvGen M>1 消息**（:5451-5457）：`rank-2 MatMul` → `rank-2 %s`（带 `node.op`），
  MatMul 输出字节一致，Gemm 消息准确。

### C 支持范围（保守，仅列广播）

| C 形状 | M>1 处理 |
|---|---|
| 省略 | bias=None（仅 `alpha*A@B`） |
| 标量（size 1 / 0-d） | `bias=full(N, beta*scalar)` |
| `[N]` | `bias=beta*carr`（列广播） |
| `[1,N]` | `bias=beta*carr.reshape(N)`（列广播） |
| 完整 `[M,N]` 矩阵 | **结构化 `E_SHAPE_INFER` 拒绝**（未接线；不静默置 None） |
| `[M,1]` 行广播 | **结构化拒绝**（非列广播，保守） |

`M==1` 时 C 处理与旧代码字节一致（`[N]`/标量列 bias；完整 `[M,N]` 在 M==1 退化为 `[N]` 由首支捕获）。

### 测试

新增 `tools/test_xmnpu_onnx_gemm_rank2_m.py`（自包含，**30 项**）：
- 参考自检 1 项：显式循环 fp64 Gemm == numpy-matmul Gemm（验证参考自身，跨 transB/alpha/beta/C）。
- 正例 10 组（M=2/3/4/5，K=3/4/5/6/7/8/16，N=3/4/5/6/8/16，含通道对齐与非对齐 padding；
  transB=0/1；alpha/beta ∈ {1/1, 0.5/2, 2/1}；C ∈ {omit, scalar, [N], [1,N]}）各含 shape/layout + numeric。
- 负例 7 项：C 完整 `[M,N]`（结构化 `E_SHAPE_INFER`「not wired」）、B 非常量（`E_LOWERING`）、
  B rank-3（importer `E_SHAPE_INFER`「2-D」）、transA=1（`E_LOWERING`）、A rank-3（importer「2-D」）、
  A rank-4（importer「2-D」）、K 不匹配（importer `E_SHAPE_INFER`）。
- 回归 2 项：Gemm rank-2 `M==1`（含 C，alpha=0.5/beta=2）数值通过；Gemm rank-2 `M==1` 无 C 数值通过。
- **结果：30 passed, 0 failed。**

旧 `tools/test_xmnpu_onnx_matmul_rank2_m.py` 第 4 项（原「Gemm M>1 fail-closed」负例）改为
「Gemm M>1 supported numeric」正例（alpha=beta=1 无 C 时 Gemm==MatMul，对拍 `_ref_matmul2`）——
**行为变更**：该能力现已支持，非为变绿而改；docstring 同步更新。仍 **24/24**。

### 数值与误差

- 参考：独立 numpy fp64 累加、显式 row/col/k 循环的 Gemm（**不调用 `numpy.matmul`**；transA/transB 先转置
  再循环；C 经 `np.broadcast_to(cf,(M,N))` + beta），并与 numpy-matmul Gemm 交叉验证参考自身。
- 对拍路径：`import_onnx → L.lower_graph(f16) → pack 物理 [M,Cp] → GC.compile_graph/interpret
  → unpack [:,:N]`。
- 容差：atol=rtol=2e-2。**实测最大误差 0.0126**（M=5,K=4,N=3,transB=0,alpha=2,beta=1,C=[N]），
  次大 0.008935（M=2,K=16,N=16），其余 ≤0.0064，全部 << 2e-2。M==1 回归 ≤0.00068。

### 限制 / fail-closed（均结构化诊断，不静默降级）

- **完整 `[M,N]` 矩阵 C（M>1）** → `E_SHAPE_INFER`「full [M,N] matrix C is not wired」（:5349-5356）。
  未实现完整矩阵 C 的逐行 bias（需 per-row tile，非 `_bias_broadcast` 列广播语义）；保守拒绝。
- **`[M,1]` 行广播 C（M>1）** → 同上 `E_SHAPE_INFER` 拒绝（非列广播）。
- **transA=1** → `E_LOWERING`「transA=1 unsupported」（:5294-5296，不变）。
- **B 非常量 / B rank-3 / A rank>2（非 flatten）/ batched Gemm（rank-3 输出）** → importer 或 lowering
  结构化拒绝（`E_SHAPE_INFER`「Gemm requires 2-D A and B」/ `E_LOWERING`）。
- **stock conv smem 不足且 M>1** → `E_LOWERING`「convgen rank-2 M>1 lowering is not wired」（:5451-5457）；
  convgen rank-2 M>1 未接入，属后续工作。
- **K/N 不匹配** → importer `E_SHAPE_INFER`「Gemm inner dimensions do not match」。

### 回归（主机）

- `tools/test_xmnpu_onnx_gemm_rank2_m.py`：**30/30**（新增）。
- `tools/test_xmnpu_onnx_matmul_rank2_m.py`：**24/24**（第 4 项行为变更）。
- `tools/test_xmnpu_onnx_matmul_batch.py`：**19/19**（batched Gemm rank-3 由 importer 拒绝，不变）。
- `tools/test_xmnpu_lowering.py`：**311/311**（需临时只读链接 `models/prepared/mnist.onnx` +
  `models/golden/mnist.npz` 夹具，跑完删除；其 Gemm 测试为 flatten `M==1` gap_gemm/gemm_oc_chunk，不受影响）。
- `tools/test_xmnpu_ir.py`：**36/36**（Gemm 测试为 importer shape 推导，不变）。
- `py_compile`：`xmnpu_lowering.py`、`test_xmnpu_onnx_gemm_rank2_m.py`、`test_xmnpu_onnx_matmul_rank2_m.py` 均通过。

### 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_gemm_rank2_m"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_gemm_r2m"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_gemm_rank2_m.py        # 30/30
tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_rank2_m.py      # 24/24
tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_batch.py        # 19/19
tools/mlvenv/bin/python tools/test_xmnpu_ir.py                       # 36/36
# lowering 311/311 需夹具（跑完删除）：
MAIN="/vol1/1000/DeepSeek 工作区/小米Pad项目"
mkdir -p models/prepared
ln -sf "$MAIN/models/prepared/mnist.onnx" models/prepared/mnist.onnx
ln -sf "$MAIN/models/golden/mnist.npz"    models/golden/mnist.npz
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py                 # 311/311
rm -f models/prepared/mnist.onnx models/golden/mnist.npz; rmdir models/prepared
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_gemm_rank2_m.py
```

### 改动文件

- `tools/xmnpu_lowering.py`：rank-2 分支 3 处（C 处理 M 分流 :5330-5358、fail-closed 条件 :5433-5441、
  _NeedConvGen 消息 :5451-5457）。
- `tools/test_xmnpu_onnx_gemm_rank2_m.py`：新增（30 项自包含测试）。
- `tools/test_xmnpu_onnx_matmul_rank2_m.py`：第 4 项行为变更 + docstring 同步（仍 24 项）。
- `notes/xmnpu-p1-matmul-batch.md`：本节 + 头部分支列表。

### host-only / 无设备（Gemm 扩展部分）

仅主机/离线：全部验证经 GC `interpret` 对拍独立 numpy fp64 参考完成；未触设备/adb/su/NPU；
不改 guard/preflight/ELF/内核库/plan ABI；无新默认行为/阈值；真机验证待后续（仅本地通过）。

## 扩展：Gemm rank-2 M>1 完整 [M,N] 矩阵 C 与 [M,1] 行广播 C — 分支 `qwen/gemm-full-c`（基线 `ea2496e`）

> 本节是 `qwen/gemm-full-c` 分支对 **Gemm rank-2 M>1 完整 C 支持**的扩展，构建于
> `qwen/gemm-rank2-m`（Gemm rank-2 M>1 列广播 C）之上。前文「扩展：Gemm rank-2」节的
> 「C 支持范围（保守，仅列广播）」表描述的是当时行为；本分支把 **完整 [M,N] 矩阵 C 与
> [M,1] 行广播 C 纳入支持**（列广播 C / M==1 / MatMul 行为逐字节不变）。

### 范围

- ONNX `Gemm`，A rank-2 `[M,K]`（materialized，**M>1**）× B 常量 rank-2，`transA` 仅 0，
  `transB=0/1`；C 为常量 initializer，形状 `[M,N]`（完整矩阵）或 `[M,1]`（每行标量行广播）。
- 语义严格按 ONNX Gemm：`Y = alpha * A' @ B' + beta * C`；实测 alpha/beta 组合 1/1、0.5/2、2/1。
- 复用 rank-2 MatMul/Gemm 的 1x1 conv GEMM 路径（`conv_H=M`，一次 conv 产出 M 行）；唯一新增是
  逐行 bias 矩阵常量缓冲 `[M,OCp]` f16 + `tile_add_f16`（既有 tile op，**无新 ELF/kernel/runtime/plan ABI**）。

### 实现（`tools/xmnpu_lowering.py` rank-2 分支 3 处 hunk）

- **C 分流（M>1）**（:5323-5377）：`OCp = _align(N)` 前移至 bias 块之前（:5323）；新增
  `elif csh == (M, N) or csh == (M, 1)` 分支：`row_bias = np.zeros((M, OCp), dtype=np.float32)`，
  `row_bias[:, :N] = beta * carr.reshape(M, -1)`（`[M,1]` 经 numpy 赋值广播到 N 列）。
  其余形状仍结构化 fail-closed（消息更新为 "supported: omitted, scalar, [N], [1,N] column
  broadcast, full [M,N] matrix, [M,1] row broadcast"）。
- **scratch 判定**（:5370）：`elif row_bias is not None and np.any(row_bias.astype(F16))` →
  conv 写 scratch（与列广播 bias 判定一致；全零 bias 仍直写 out_buf）。
- **逐行 bias 相加**（:5493-5500）：`elif row_bias is not None and np.any(row_bias.astype(F16))`：
  `bfull = self._const_f16_buf(row_bias.astype(F16))` 物化 `[M,OCp]` f16 常量缓冲（按 hex 缓存），
  `self._emit("tile_add_f16", [conv_out, bfull], out_buf, len=M * OCp)` 逐元素相加
  （f16 加法，与 `_bias_broadcast` 列广播相同的第二次舍入语义）；`stats["gemm_row_bias"]` 计数。
- **M==1** C 处理、MatMul（无 C）、flatten 全窗口融合路径、transA=1 / B 非常量 / B rank-3 /
  A rank>3 / batched Gemm fail-closed 全部不变。

### C 支持范围（M>1，更新后）

| C shape | 处理 |
|---|---|
| 省略 | bias=None（仅 `alpha*A@B`） |
| 标量（size 1 / 0-d） | 列 bias `full(N, beta*scalar)`（不变） |
| `[N]` / `[1,N]` | 列 bias `_bias_broadcast(rows=M)`（不变） |
| 完整 `[M,N]` 矩阵 | **逐行 bias 矩阵 `[M,OCp]` + `tile_add_f16`（新增）** |
| `[M,1]` 行广播 | **逐行 bias 矩阵（广播到 N 列）+ `tile_add_f16`（新增）** |
| 其他（不可广播） | importer `E_SHAPE_INFER` "not broadcastable"（不变） |

### 测试

`tools/test_xmnpu_onnx_gemm_rank2_m.py` 扩展至 **46 项**（原 30）：

- 参考自检 1 项：新增完整 `[M,N]` 与 `[M,1]` C 组合（显式循环 fp64 == numpy-matmul Gemm）。
- 正例 18 组（原 10 + 新 8）：新增 8 组覆盖完整 C（M=2/3/4/5，K=3/4/7，N=3/4/5，transB=0/1，
  alpha/beta 1/1、0.5/2、2/1）与 `[M,1]` 行广播（M=2/3/5，K=5/16，N=4/6/8，transB=0/1）。
- 负例 7 项：原「C 完整 [M,N] 被拒」负例改为 **importer 不可广播 C 负例**（`[2,4]` vs 输出
  `[3,5]` → `E_SHAPE_INFER` "not broadcastable"）——行为变更：完整 C 现已支持，不可广播 C 仍拒绝；
  其余 6 项负例（transA=1、B 非常量、B rank-3、A rank-3/4、K 不匹配）不变。
- 回归 2 项：Gemm rank-2 `M==1`（带 C，alpha=0.5/beta=2）与无 C 数值通过。
- **结果：46 passed, 0 failed。**

### 数值与误差

- 参考：独立 numpy fp64 累加、显式行/列/k 循环 Gemm（**不调用 `numpy.matmul`**），
  C 经 `np.broadcast_to(cf,(M,N))` + beta；另与 numpy-matmul Gemm 交叉验证参考自检。
- 对比路径：`import_onnx → L.lower_graph(f16) → pack 物理 [M,Cp] → GC.compile_graph/interpret
  → unpack [:,:N]`。
- 容差：atol=rtol=2e-2。**实测最大误差 0.007977**（18 组正例全集），新增 full/rowm 组最大
  0.005055（M=5,K=4,N=3,完整 C,alpha=2），全部 << 2e-2；M==1 回归 ≤0.00041。

### 限制 / fail-closed（全部结构化诊断，无静默降级）

- **不可广播 C**（如 `[2,4]` vs `[3,5]`）→ importer `E_SHAPE_INFER` "not broadcastable"。
- **transA=1** → `E_LOWERING` "transA=1 unsupported"（不变）。
- **B 非常量 / B rank-3 / A rank>2（非 flatten）/ batched Gemm（rank-3 输出）** → importer 或
  lowering 结构化拒绝（不变）。
- **stock conv smem 不足且 M>1** → `E_LOWERING` "convgen rank-2 M>1 lowering is not wired"（不变）；
  大 M/K/N 完整 C 仍受此限制（逐行 bias 本身不增加 smem 负担，仅 `M*OCp*2` 字节常量缓冲）。
- **C 非常量** → `E_LOWERING` "C operand must be constant or omitted"（不变）。

### 回归（主机）

- `tools/test_xmnpu_onnx_gemm_rank2_m.py`：**46/46**（扩展）。
- `tools/test_xmnpu_onnx_matmul_rank2_m.py`：**24/24**（不变）。
- `tools/test_xmnpu_onnx_matmul_batch.py`：**19/19**（不变）。
- `tools/test_xmnpu_lowering.py`：**311/311**（需临时只读链接 `models/prepared/mnist.onnx` +
  `models/golden/mnist.npz` 夹具，跑后删除）。
- `tools/test_xmnpu_ir.py`：**36/36**。
- `py_compile`：`xmnpu_lowering.py`、`test_xmnpu_onnx_gemm_rank2_m.py` 均通过。

## 扩展：batched MatMul 常量 rank-3 B `[B,K,N]`（逐 batch 权重）— 分支 `qwen/matmul-b-rank3`（基线 `ea2496e`）

> 本节为 `qwen/matmul-b-rank3` 分支对 **batched MatMul 常量 rank-3 B `[B,K,N]`** 的扩展，建立在
> `qwen/gemm-rank2-m`（已含 batched rank-3、rank-2 MatMul M>1、Gemm M>1）之上。上文「限制」节中
> 「B rank-3 / broadcast → `E_SHAPE_INFER` unsupported」描述的是基线行为；本分支已将 **B 常量 rank-3
> `[B,K,N]`（逐 batch 不同权重）纳入支持**（rank-2 B 共享权重路径字节不变；rank-2 MatMul/Gemm 不变）。

### 范围

- ONNX `MatMul`，A rank-3 `[B,M,K]`（B≥1）× B 常量 rank-3 `[B,K,N]`（**每 batch 不同权重**）→ 输出
  rank-3 `[B,M,N]`，f16，静态 shape。
- **可选广播**：A rank-2 `[M,K]` × B 常量 rank-3 `[B,K,N]` → 输出 `[B,M,N]`（A 跨 B batch 维广播）。
- rank-2 B `[K,N]` 共享权重路径**字节不变**（`w16_shared` 复用，与基线一致）。

### 实现（`tools/xmnpu_lowering.py` `_lower_matmul_batch` :5509-5671，Round79 集成后 main 行号；无新 ELF/内核/运行时/plan ABI）

逐 batch 分解不变：每个 batch `b` 仍是一次单图 1x1 conv GEMM（`H=M, W=1, C=Cp, OC=OCp, KH=KW=1,
pad=0`）+ copy2d 抽取/拼装。新增的只有 **B 的逐 batch 权重常量缓冲**：

- **B rank 校验**（:5543-5548）：`b_rank3 = len(b_shape)==3`；rank 不在 (2,3) → `E_SHAPE_INFER`
  「need rank-2 [K,N] shared or rank-3 [B,K,N] per-batch weights」。
- **B 常量**（:5539-5541）：`_is_const(b_name)` 否则 `E_LOWERING`「B operand must be a constant
  initializer」（不变）。
- **B batch/K/N 校验**（:5603-5623）：`B_b<=0` → `E_SHAPE_INFER`「B batch dim %d must be >= 1」；
  非广播时 `B_b != B` → `E_SHAPE_INFER`「B batch dim %d != A batch dim %d」；`K_b!=K 或 N_b!=N` →
  `E_SHAPE_INFER`。`B_raw = _const_array(B).astype(f32)`（`[B_b,K,N]`）。
- **逐 batch 权重缓冲**（:5626-5631）：`_wconv_b(b)` 构造 `Wconv_b[oc,0,0,c] = B[b][c,oc]`
  （`w[:N,0,0,:K] = B_raw[b].T`，`[K,N]→w[oc,0,0,k]`），padding 区置零，转 f16。rank-2 B 仍用单一
  `w16_shared`（:5632-5635，字节不变）。
- **A 分流**（:5556-5602）：rank-3 A → 逐 batch `copy2d` 抽取 `A[b]`（`a_off=M*Cp`，`src_off=b*M*Cp`）；
  rank-2 A（广播）→ 要求 `b_rank3`，`a_shared=True`，同一 `[M,Cp]` 缓冲直接喂每个 batch（无抽取 copy2d，
  :5640-5641）。
- **逐 batch 循环**（:5637-5656）：`w16 = _wconv_b(b) if b_rank3 else w16_shared`；`_emit_stock_conv`
  到 `bout_scratch`；`copy2d(bout → out_buf, dst_off=b*M*OCp)` 拼装。`_NeedConvGen` → `E_LOWERING`
  「exceeds stock conv smem and xmnpu_convgen batched GEMM is not wired」（:5649-5654）。
- **输出 ready**（:5669-5671）：`{"rank":3,"N":B,"L":M,"C":N,"Cp":OCp,"logical_shape":out_shape}`（不变）。
- **notes**（:5657-5668）：rank-3 B / 广播 A / 共享 B 三种 lowering 说明分别记录。

### 支持范围

- `MatMul`，A rank-3 `[B,M,K]`（B≥1）或 rank-2 `[M,K]`（广播）× B 常量 rank-2 `[K,N]` 或 rank-3 `[B,K,N]`，
  输出 `[B,M,N]`，f16，静态 shape。
- 覆盖 B=1/2/3、M=1/2/3/4/5、K=3/4/5/7/8/16、N=3/4/5/6/7/16（含通道对齐与非对齐 padding 组合）。
- rank-3 B 要求 B batch 维与 A batch 维相等（rank-3 A）或 ≥1（rank-2 A 广播）。

### 数值与误差

- 参考：独立 numpy fp64 累加、显式 batch/row/col/k 循环的 MatMul（**不调用 `numpy.matmul`**；
  `_ref_b3`/`_ref_bcast`），并与 `numpy.matmul` 交叉验证参考自身（ref self-check）。
- 对拍路径：`import_onnx → L.lower_graph(f16) → pack 物理 [B,M,Cp]（rank-3 A）或 [M,Cp]（rank-2 A，
  NC 布局）→ GC.compile_graph/interpret → unpack [:,:,:N]`。
- 容差：atol=rtol=2e-2。**实测最大误差 0.00341**（广播 A=[3,4]×B=[2,4,5]），rank-3 A 次大 0.003273
  （B=2,M=2,K=16,N=16），其余 ≤0.0032，全部 << 2e-2。rank-2 B 共享权重回归 ≤0.001395。

### 限制 / fail-closed（均结构化诊断，不静默降级）

- **B 非常量** → `E_LOWERING`「B operand must be a constant initializer」（:5539-5541，不变）。
- **B batch 维 <=0** → `E_SHAPE_INFER`「B batch dim %d must be >= 1」（:5606-5608）。
- **B batch 维与 A batch 不匹配**（rank-3 A）→ `E_SHAPE_INFER`「B batch dim %d != A batch dim %d」
  （:5609-5612）。注：`B_b=1` vs `A batch=2` 在 importer 广播通过，由本检查拒绝；`B_b=3` vs `A batch=2`
  由 importer `E_SHAPE_INFER`「batch dims are not broadcastable」拒绝。
- **B rank>3 / rank<2** → importer shape-inference 或 lowering `E_SHAPE_INFER`「need rank-2 [K,N] shared
  or rank-3 [B,K,N]」（:5543-5548）。
- **A rank>3** → `E_LOWERING`「batched/rank-4 MatMul is not supported」（`_lower_gemm` rank 检查，不变）。
- **A 非 NLC/物化**（flatten 视图、rank-2/rank-4 操作数）→ `E_LOWERING` 带 hint（:5563-5570 / :5590-5597）。
- **单 batch GEMM 超 stock conv smem** → `E_LOWERING`「exceeds stock conv smem and xmnpu_convgen batched
  GEMM is not wired」（:5649-5654）。convgen batched GEMM 未接入，属后续工作。
- **batched Gemm**（rank-3 输出）→ importer `E_SHAPE_INFER`「Gemm requires 2-D A and B」（不变）。
- **rank-2 MatMul `M==1`/`M>1`、Gemm `M==1`/`M>1`、rank-2 B 共享权重行为均不变**。

### 测试

新增 `tools/test_xmnpu_onnx_matmul_b3.py`（自包含，**30 项**）：
- 参考自检 2 项：`_ref_b3`/`_ref_bcast` == numpy.matmul（验证参考自身）。
- 正例 A rank-3 × B rank-3 共 9 组（B=1/2/3，M=1/2/4/5，K=3/4/8/16，N=3/4/6/16；含混合量级/符号、
  不同随机种子 20261226/777）各含 shape/layout + numeric 断言。
- 正例 A rank-2 广播 × B rank-3 共 3 组（A=[3,4]/[2,3]/[1,3]，B=[2,4,5]/[3,3,4]/[2,3,4]）numeric。
- 负例 7 项：B 非常量、B batch 不匹配（B_b=1 / B_b=3）、B rank-4、A rank-4、batched Gemm、B rank-1
  （均断言错误码与关键消息）。
- 回归 3 项：A rank-3 × B rank-2 共享权重数值通过；A rank-2 × B rank-2 rank-2 路径 lowers；
  Gemm rank-2 `M==1` lowers。
- **结果：30 passed, 0 failed。**

旧 `tools/test_xmnpu_onnx_matmul_batch.py` 第 10 项（原「B rank-3 rejected」负例）改为
「B rank-3 supported numeric」正例（B=2,M=2,K=3,N=4，对拍显式循环 fp64 参考）——**行为变更**：
该能力现已支持，非为变绿而改；docstring 同步更新。仍 **19/19**。

### 回归（主机）

- `tools/test_xmnpu_onnx_matmul_b3.py`：**30/30**（新增）。
- `tools/test_xmnpu_onnx_matmul_batch.py`：**19/19**（第 10 项行为变更）。
- `tools/test_xmnpu_onnx_matmul_rank2_m.py`：**24/24**（不变）。
- `tools/test_xmnpu_onnx_gemm_rank2_m.py`：**46/46**（Round78 完整 C/行广播 C 后；Round79 集成回归仍 46/46）。
- `tools/test_xmnpu_lowering.py`：**311/311**（需临时只读链接 `models/prepared/mnist.onnx` +
  `models/golden/mnist.npz` 夹具，跑完删除）。
- `tools/test_xmnpu_ir.py`：**36/36**（不变）。
- `py_compile`：`xmnpu_lowering.py`、`test_xmnpu_onnx_matmul_b3.py`、`test_xmnpu_onnx_matmul_batch.py` 均通过。

### 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/flash_integration_r79"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_flash_r79"
# rank-3 B（Round79）
tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_b3.py          # 30/30
# 共享回归
tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_batch.py       # 19/19
tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_rank2_m.py     # 24/24
tools/mlvenv/bin/python tools/test_xmnpu_onnx_gemm_rank2_m.py       # 46/46
tools/mlvenv/bin/python tools/test_xmnpu_ir.py                      # 36/36
# lowering 311/311 需夹具（跑完删除）：
MAIN="/vol1/1000/DeepSeek 工作区/小米Pad项目"
mkdir -p models/prepared
ln -sf "$MAIN/models/prepared/mnist.onnx" models/prepared/mnist.onnx
ln -sf "$MAIN/models/golden/mnist.npz"    models/golden/mnist.npz
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py                # 311/311
rm -f models/prepared/mnist.onnx models/golden/mnist.npz; rmdir models/prepared
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_matmul_b3.py tools/test_xmnpu_onnx_matmul_batch.py
```

### 改动文件

- `tools/xmnpu_lowering.py`：rank-2 分支 3 处（C 分流 +row_bias、scratch 判定、逐行 bias 相加；Round78）。
- `tools/test_xmnpu_onnx_gemm_rank2_m.py`：扩展（30 → 46 项；Round78）。
- `tools/xmnpu_lowering.py`：`_lower_matmul_batch` :5509-5671（B rank-3 校验 :5543-5548/:5603-5623、
  逐 batch 权重缓冲 `_wconv_b` :5626-5631、A rank-2 广播分流 :5556-5602/:5640-5641、notes :5657-5668）。
- `tools/test_xmnpu_onnx_matmul_b3.py`：新增（30 项自包含测试）。
- `tools/test_xmnpu_onnx_matmul_batch.py`：第 10 项行为变更 + docstring 同步（仍 19 项）。
- `notes/xmnpu-p1-matmul-batch.md`：两个扩展节 + 头部分支列表。

### Round79 集成记录

- Round79 集成分支 `flash/integrate-r79` 以 main `1a47bbd`（Round78：含 CT1d、CumSum、Gemm 完整 C/行广播 C）
  为基线 cherry-pick `43c5a8c` + `a0f0c8e`；`xmnpu_lowering.py` 自动合并无冲突，无冲突语义变更；
  Round78 的 rank-2 分支完整 C/行广播 C 行（C 分流、`row_bias`、`tile_add_f16`、scratch 判定）全部保留。
  `notes/xmnpu-p1-matmul-batch.md` 头部与尾部冲突按保留 Round78「Gemm 完整 C」节 + 新增 rank-3 B 节解决；
  rank-2 B 共享权重路径与 rank-2 MatMul/Gemm 路径未改。

### host-only / 无设备（完整 C 与 rank-3 B 扩展部分）

仅主机/离线：全部验证经 GC `interpret` 对拍独立 numpy fp64 参考完成；未触设备/adb/su/NPU；
不改 guard/preflight/ELF/内核库/plan ABI；无新默认行为/阈值；真机验证待后续（仅本地通过）。

---

## 扩展：batch 维广播（batch=1）— 分支 `qwen/matmul-b-broadcast`（基线 `a0f0c8e`）

### 范围

补齐 ONNX `MatMul` 的 **rank-3 batch 维广播（batch=1）** 主机 lowering（f16、静态 shape、B 常量），
两个方向：

1. **A `[1,M,K]` × B `[B,K,N]` → `[B,M,N]`**：A 的 batch=1 切片广播到 B 的每个 batch。A 物化为
   物理 `[1,M,Cp]`，单一 `[M,Cp]` 切片位于偏移 0，直接喂给每个 batch 的 1x1 conv（**无抽取 copy2d**，
   与 rank-2 A 广播路径同构）。
2. **A `[B,M,K]` × B `[1,K,N]` → `[B,M,N]`**：B 权重 batch=1 广播。复用 rank-2 共享权重路径——
   **仅一个权重常量缓冲**（由 `B_raw[0]` 构建），逐 batch 不重复权重缓冲。
3. **A/B batch 维都为 1** → 输出 batch=1，保持既有行为。

已支持的 A rank-2 × B rank-3（含 B=1）、A rank-3 × B rank-2（共享权重）、A rank-3 × B rank-3
（逐 batch 权重）均不变；N=1 与既有路径行为不变。

### 实现（`tools/xmnpu_lowering.py`，`_lower_matmul_batch` :5486）

- **importer 无需改动**：`_op_MatMul`（`tools/xmnpu_onnx_importer.py:3103`）已用 `_broadcast_shapes`
  （:231，跳过维 1）推导 batch，两方向输出 shape 均正确（:3123-3127）。
- **A rank-3 分流**（:5565-5581）：`Ab=a_shape[0]`。`Ab==1` → `a_shared=True`、`a_off=0`，要求
  `ar["N"]==1`（否则 `E_LOWERING`「physical batch dim %d != 1 for batch=1 broadcast」:5570-5572）；
  否则要求 `ar["N"]==B`，`a_shared=False`、`a_off=M*Cp`（逐 batch 切片）。A 形状不匹配 →
  `E_SHAPE_INFER`「A shape %r incompatible with batched output %r」（:5549/:5594）。
- **B rank-3 校验**（:5609-5624）：`B_b!=1 且 B_b!=B` → `E_SHAPE_INFER`「B batch dim %d incompatible
  with output batch %d (rank-3 B needs batch dim 1 for broadcast or %d to match)」（:5615-5619，
  替换旧「B batch dim %d != A batch dim %d」）；`b_shared_w=(B_b==1)`（:5624）。rank-2 B：
  `b_shared_w=False`（:5631，不变）。
- **权重构建**（:5635-5648）：仅当 `b_rank3 且 not b_shared_w` 用逐 batch `_wconv_b(b)`；否则共享
  `src = B_raw[0] if b_rank3 else W_mat`，`Wconv[:N,0,0,:K]=src.T`，单一 `w16_shared`。
- **逐 batch 循环**（:5651）：`w16 = _wconv_b(b) if (b_rank3 and not b_shared_w) else w16_shared`。
- **notes 四分支**（:5670-5684）：逐 batch rank-3 B / 广播 rank-3 B `[1,K,N]` 共享权重 /
  广播 A（rank-2 `[M,K]` 或 rank-3 `[1,M,K]`）+ 共享 rank-2 B / 共享 rank-2 B。
- 无新 ELF/kernel/runtime/plan ABI；rank-2 MatMul/Gemm、逐 batch rank-3 B、共享 rank-2 B 路径字节不变。

### 支持范围

- `MatMul`，f16，静态 shape，B 常量 initializer。
- 方向 1：A `[1,M,K]`（M=1/2/4/5，K=3/4/5/8/16）× B `[B,K,N]`（B=2/3，N=2/3/4/6/7/16）→ `[B,M,N]`。
- 方向 2：A `[B,M,K]`（B=2/3，M=1/2/4/5，K=3/4/8/16）× B `[1,K,N]`（N=2/3/4/6/16）→ `[B,M,N]`。
- 双 batch=1：A `[1,M,K]` × B `[1,K,N]` → `[1,M,N]`（M=2/4）。
- 含混合量级/符号、不同随机种子（20261226/777）、K/N 对齐（16）与非对齐（3/4/5/7）组合。

### 数值与误差

- 参考：独立 numpy fp64 累加显式循环（batch/row/col/k），**不用 numpy.matmul**；参考自检 == numpy.matmul。
- 对拍经 lowered legacy xkg IR + GC `interpret`（f16）。容差 atol/rtol 2e-2。
- **最大误差 0.00553**（方向 2，B=2,M=2,K=16,N=16），远低于 2e-2；混合量级用例误差 0。
- 结构验证：方向 2 三 batch 共享**一个**权重缓冲（distinct=1）；逐 batch 用**三个不同**缓冲（distinct=3）。

### 限制 / fail-closed（不变项）

- **A batch>1 且 B batch>1 且不等** → importer `E_SHAPE_INFER`「MatMul batch dims are not broadcastable」。
- **B 非常量** → `E_LOWERING`「constant initializer」。
- **B rank>3 / A rank>4** → importer/lowering 结构化拒绝（`E_SHAPE_INFER`/`E_LOWERING`/`E_LIMIT`）。
- **batched Gemm**（rank-3 输出）→ importer 拒绝（Gemm 需 2-D）。
- **K 不匹配** → importer `E_SHAPE_INFER`「inner dimensions do not match」。
- **convgen smem 超限**、**batched Gemm** 继续显式拒绝；N=1 与既有路径行为不变。

### 测试

新增 `tools/test_xmnpu_onnx_matmul_bcast.py`（自包含，**37 项**）：
- 参考自检 2 项：`_ref_a_bcast`/`_ref_b_bcast` == numpy.matmul。
- 方向 1 正例 9 项（d1 含 lowers+numeric，d2-d8 numeric；B=2/3，M=1/2/4/5，K=3/4/5/8/16，N=2/3/4/6/7/16）。
- 方向 2 正例 8 项（e1 含 lowers+numeric，e2-e7 numeric）。
- 双 batch=1 正例 2 项（f1/f2）。
- 结构 2 项：方向 2 共享单权重缓冲；逐 batch 三不同缓冲。
- 负例 7 项：A batch=2×B batch=3、A batch=3×B batch=2、B 非常量、B rank-4、A rank-4、batched Gemm、K 不匹配。
- 回归 7 项：逐 batch、广播 A、共享 A3×B2、A[1,2,3]×B[3,4]、A[3,4]×B[1,4,5]、rank-2 lowers、Gemm M==1 lowers。
- **结果：37 passed, 0 failed。**

`tools/test_xmnpu_onnx_matmul_b3.py` 第 14 项（原「B batch dim 1 != A batch dim 2」负例）**改为正例**
numeric（B_b=1 广播现已支持）——**行为变更**，非为变绿而改；docstring 同步更新。仍 **30/30**。

### 回归（主机）

- `tools/test_xmnpu_onnx_matmul_bcast.py`：**37/37**（新增）。
- `tools/test_xmnpu_onnx_matmul_b3.py`：**30/30**（第 14 项行为变更）。
- `tools/test_xmnpu_onnx_matmul_batch.py`：**19/19**（不变）。
- `tools/test_xmnpu_onnx_matmul_rank2_m.py`：**24/24**（不变）。
- `tools/test_xmnpu_onnx_gemm_rank2_m.py`：**30/30**（不变）。
- `tools/test_xmnpu_ir.py`：**36/36**（不变）。
- `tools/test_xmnpu_lowering.py`：**311/311**（需临时只读链接 `models/prepared/mnist.onnx` +
  `models/golden/mnist.npz` 夹具，跑完删除）。
- `py_compile`：`xmnpu_lowering.py`、`test_xmnpu_onnx_matmul_bcast.py`、`test_xmnpu_onnx_matmul_b3.py` 均通过。

### 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_matmul_b_broadcast"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_matmul_bcast"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_bcast.py          # 37/37
tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_b3.py             # 30/30
tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_batch.py          # 19/19
tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_rank2_m.py        # 24/24
tools/mlvenv/bin/python tools/test_xmnpu_onnx_gemm_rank2_m.py          # 30/30
tools/mlvenv/bin/python tools/test_xmnpu_ir.py                         # 36/36
# lowering 311/311 需夹具（跑完删除）：
MAIN="/vol1/1000/DeepSeek 工作区/小米Pad项目"
mkdir -p models/prepared
ln -sf "$MAIN/models/prepared/mnist.onnx" models/prepared/mnist.onnx
ln -sf "$MAIN/models/golden/mnist.npz"    models/golden/mnist.npz
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py                   # 311/311
rm -f models/prepared/mnist.onnx models/golden/mnist.npz; rmdir models/prepared
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_matmul_bcast.py tools/test_xmnpu_onnx_matmul_b3.py
```

### 改动文件

- `tools/xmnpu_lowering.py`：`_lower_matmul_batch` :5486-5690（A rank-3 batch=1 分流 :5565-5581、
  B batch 校验 :5609-5624、共享/逐 batch 权重构建 :5635-5651、notes :5670-5684）。
- `tools/test_xmnpu_onnx_matmul_bcast.py`：新增（37 项自包含测试）。
- `tools/test_xmnpu_onnx_matmul_b3.py`：第 14 项负例→正例 + docstring 同步（仍 30 项）。
- `notes/xmnpu-p1-matmul-batch.md`：本节 + 头部分支列表。

### host-only / 无设备（batch 广播扩展部分）

仅主机/离线：全部验证经 GC `interpret` 对拍独立 numpy fp64 参考完成；未触设备/adb/su/NPU；
不改 guard/preflight/ELF/内核库/plan ABI；无新默认行为/阈值；真机验证待后续（仅本地通过）。

---

### Round80 集成记录

- Round80 集成分支 `flash/integrate-r80` 以 main `b5fc081`（Round79：含常量 rank-3 B 与 A rank-2 广播）为基线
  cherry-pick `qwen/matmul-b-broadcast` 三提交 `9d2f868` + `0f6a21a` + `c6a0874`（base `a0f0c8e`；4 files **+890/-40**）。
  `tools/xmnpu_lowering.py` 自动合并无冲突；Round79 的 rank-2 B 共享权重（`w16_shared`）、逐 batch rank-3 B、
  rank-2 MatMul/Gemm 路径完整保留。`notes/xmnpu-p1-matmul-batch.md` 尾部（EOF）冲突按保留 Round79 全部内容 +
  追加本「扩展：batch 维广播（batch=1）」节解决。
- 行号校准（集成后 main）：`_lower_matmul_batch` **:5509-5710**；A rank-3 分流（`Ab==1` 广播）:5588-5604；
  B rank-3 校验 :5632-5648；共享/逐 batch 权重构建 :5652-5672；逐 batch 循环 :5674-5693；
  notes 四分支 :5695-5708；输出 ready :5709-5710。上文「实现」节行号以 Qwen 分支为基准，仅供参考。
- 测试：新增 `tools/test_xmnpu_onnx_matmul_bcast.py` **37/37**（实测 max_abs **0.00553**）；
  `tools/test_xmnpu_onnx_matmul_b3.py` 第 14 项负例→正例（行为变更），仍 **30/30**；
  `gemm_rank2_m` 46/46、`matmul_rank2_m` 24/24、`matmul_batch` 19/19。全量主机回归见
  `notes/xmnpu-p3-sdk-sync-20261226-r80.md`。
- 未触设备/adb/su/NPU；不 push；不改 guard/preflight/阈值/默认行为/ELF/内核库/QA/waiver。

---

## 扩展：Gemm transA=1 常量 A（物化 A^T，复用 rank-2 路径）

日期：2026-12-28。分支 `qwen/gemm-transa`（基线 main `69212df`，已含 R97）。
**仅主机/离线**：不触设备/adb/su/NPU；不改 guard/preflight/ELF/内核库/plan ABI；不 push；
不引入新 kernel/ELF/ABI/默认行为/阈值；`transA=0` 与 MatMul 路径字节级不变。

### 目标与语义

ONNX `Gemm`（rank-2）`transA=1` 且 **A 为常量**（initializer / Constant 节点 / 常量折叠子图）的主机 lowering。
语义严格 ONNX Gemm：`Y = alpha * A^T * B' + beta * C`，`transA=1` 时 A 存储为 `[K,M]`、`A^T` 为 `[M,K]`；
`B'` 由 `transB` 决定（`transB=0`：B `[K,N]`；`transB=1`：B `[N,K]`）。常量 A `[K,M]` 被转置并物化为物理
NLC rank-2 f16 `[M, Cp=_align(K)]`（通道零填充），随后**复用现有 rank-2 Gemm 1x1-conv GEMM 路径**
（`_lower_gemm` 的 A-source else 分支）——不引入新 kernel/ELF/ABI，不触设备路径。alpha 作用在权重上
（`W_mat *= alpha`），因 `alpha*(A^T@B') == A^T@(alpha*B')`，与 `transA=0` 路径的 f16 舍入语义一致；
beta*C 的 bias 支持与 `transA=0` 完全相同。

### 支持矩阵（与 transA=0 对齐）

- A：常量 `[K,M]`（initializer / Constant 节点 / 常量折叠子图）；动态 A + transA=1 → fail-closed。
- B：常量 rank-2 `[K,N]`（transB=0）或 `[N,K]`（transB=1）；非常量 B → fail-closed（既有约束不变）。
- M：1/2/3/4/5（含 K=1、N=1 边界）。
- C：omit / scalar / [N] / [1,N] / [M,N] / [M,1]（M==1 仅列 bias [N]/[1,N]，scalar 拒绝；M>1 全支持）——与 transA=0 相同。
- alpha/beta：任意浮点（alpha 作用权重，beta 作用 C）。
- transA：仅 0/1；其他值 → importer E_ATTR_VALUE（lowering `_attr_bool01` 防御）。

### 失败诊断（fail-closed，结构化）

- 动态 A + transA=1 → `E_LOWERING` "transA=1 requires A to be a constant initializer (dynamic A with
  transA=1 is unsupported)" + hint "constant-fold a host-side Transpose of A, or supply A as [M,K] with transA=0"。
- 常量 A 非 rank-2 → `E_SHAPE_INFER` "transA=1 constant A must be rank-2 [K,M], got shape ..."（防御；ONNX
  importer 已先拒绝 rank≠2 的 Gemm 操作数）。
- 常量 A shape 与输出不兼容（K/M 不符）→ `E_SHAPE_INFER` "transA=1 constant A shape ... incompatible with
  output ... (need A [K=.., M=..])"（防御；importer 已先做内维一致性检查）。
- 非法 transA（非 0/1）→ importer `E_ATTR_VALUE` "Gemm attribute 'transA' must be 0 or 1 (boolean int), got .."；
  lowering `_attr_bool01` 对手构 IR 同样拒绝（绝不静默把 transA=1 当 0）。
- 非常量 B / 动态 C / 不可广播 C → 既有 E_LOWERING / E_SHAPE_INFER（与 transA=0 相同）。

### 实现（改动文件）

- `tools/xmnpu_lowering.py`：
  - 新增 `_attr_bool01(attrs, key, node, out)` :233 —— 严格布尔整型属性读取（仅 False/True/0/1），其他值抛
    `E_ATTR_VALUE`（手构 IR 防御；ONNX importer 已先拒绝）。
  - `_lower_gemm` :6404：Gemm 分支用 `_attr_bool01` 读 transA/transB :6431-6432（MatMul 仍强制 transA=transB=0，
    路径不变）。transA=1：要求 `_is_const(a)` 否则 E_LOWERING :6442；`_const_array(a)` 后校验 rank-2 :6449；
    B-shape/K 计算后校验 A shape==(K,M) :6481；物化 A^T：`Cp_a=_align(K)`、`phys_a=zeros((M,Cp_a),f16)`、
    `phys_a[:,:K]=ascontiguousarray(a_raw.T).astype(f16)`、`transA_mat={"buf":_hex_buf(...),"rank":2,"N":M,
    "H":1,"W":1,"C":K,"Cp":Cp_a,"logical_shape":(M,K)}` :6485-6491。A-source else 分支：transA_mat 非 None 时
    `ar=transA_mat`（跳过 `_ensure_ready` 与 a_shape/Cp/C 检查）:6598；否则原代码不变。
  - `LOWERING_OPS["Gemm"]` strategy 更新（提及 transA=1 常量 A 物化）。
- `tools/test_xmnpu_onnx_gemm_transa.py`：新增（63 项自包含测试，见下）。
- `notes/xmnpu-p1-matmul-batch.md`：本节 + 头部分支列表。

### 测试（仅主机，GC interpret 对拍独立参考）

`tools/test_xmnpu_onnx_gemm_transa.py` **63/63**（实测最大误差 **0.01023**，atol/rtol 2e-2）：
- 参考自校验：显式 row/col/k fp64 循环 Gemm(transA=1) == numpy-matmul == onnx.reference.ReferenceEvaluator
  （worst numpy=0，worst refeval=4.768e-07）。
- 正例 26 组（每项 shape/layout + numeric 两检）：M=1/2/3/4/5、K/N 变化（含 K=16 对齐、K=1、N=1 边界）、
  transB=0/1、alpha/beta ∈ {1/1, 0.5/2, 2/1}、C ∈ {omit, scalar, [N], [1,N], full [M,N], [M,1]}、
  A ∈ {initializer, Constant 节点, 常量折叠子图}。
- 负例 9 组：动态 A transA=1（E_LOWERING）、transA=2/-1（E_ATTR_VALUE）、非常量 B（E_LOWERING）、
  常量 A rank-3（E_SHAPE_INFER）、K 不匹配（E_SHAPE_INFER）、M==1 scalar C（E_SHAPE_INFER）、
  不可广播 C（E_SHAPE_INFER）、动态 C（E_LOWERING）。
- 单元：`_attr_bool01` 接受 0/1/False/True、拒绝 2/-1/1.0/"1"/None/元组/列表、缺省 0。

回归（全部通过）：`test_xmnpu_onnx_gemm_rank2_m.py` 46/46、`test_xmnpu_onnx_matmul_rank2_m.py` 24/24、
`test_xmnpu_onnx_matmul_batch.py` 19/19、`test_xmnpu_ir.py` 36/36（test_real_models_prepared 因工作树无
models/prepared 而 SKIP）、`test_xmnpu_lowering.py` 311/311（需临时链接 mnist 夹具，跑完删除）、py_compile。
**字节级不变性**：transA=0 Gemm 与 MatMul 模型经主仓（基线）与工作树 lowering 得到的 legacy IR 逐字节一致
（5 模型 JSON diff 为空），确认 transA=0/MatMul 路径未变。

### 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_gemm_transa"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_gemm_transa"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_gemm_transa.py            # 63/63
# lowering 311 需夹具（跑完删除）：
MAIN="/vol1/1000/DeepSeek 工作区/小米Pad项目"
mkdir -p models/prepared
ln -sf "$MAIN/models/prepared/mnist.onnx" models/prepared/mnist.onnx
ln -sf "$MAIN/models/golden/mnist.npz"    models/golden/mnist.npz
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py                    # 311/311
rm -f models/prepared/mnist.onnx models/golden/mnist.npz; rmdir models/prepared
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_gemm_transa.py
```

### 限制 / 未做项

- 仅 rank-2 Gemm；rank-3/batched Gemm 仍 fail-closed（MatMul only，既有行为）。
- A 必须常量；动态 A + transA=1 不支持（hint 建议主机侧 Transpose 常量折叠或以 [M,K]/transA=0 供给）。
- 物化 A^T 走现有常量/物理布局规则（`_hex_buf` 内容寻址 + NLC rank-2 f16 + `_align` 通道填充），无新
  kernel/ELF/ABI；未触设备，真机验证待后续（仅本地通过）。
- 未改 guard/preflight/阈值/默认行为/文档同步文件；未 push。

### Round99 集成记录（2026-12-28，flash/integrate-r99）

- 源分支 `qwen/gemm-transa` @ `064c664`；仅 cherry-pick `2a0ee21`（lowering）与 `064c664`（本测试 63 项 + 本笔记 transA 节）到 `flash/integrate-r99`（基线 `c626990` = Round 98 校准；含 Q5 Pool1d `b136f42` 与 R98 `2fff8d9`），提交 `9a5803e` → `6509f04`；**未带源分支基线历史**；两提交无冲突；保留 R98 Pool1d 改动与 `LOWERING_OPS["Pool"]` 全部内容。
- diff vs `c626990`：3 files +656/-20（`tools/xmnpu_lowering.py` +79/-20、`tools/test_xmnpu_onnx_gemm_transa.py` 477 行新建、本笔记 +100/-0）；`xmnpu_ir.py`/importer/registry/内核库/ELF/guard/preflight 未改；IR registry 87、`LOWERING_OPS` 49 不变。
- 复审：仅 rank-2 Gemm、A 必须常量、物化 A^T 后复用现有 Gemm/1x1 conv 路径（`stats["gemm_fused_conv"] >= 1`、输出 NC）；动态 A + transA=1 → `E_LOWERING`；常量 A rank-3 / K 不匹配 / 不可广播 C → `E_SHAPE_INFER`；rank-3 batched Gemm（transA=1 与 0）在 importer 即 `E_SHAPE_INFER`（`Gemm requires 2-D A and B (use MatMul for batched inputs)`，附加探针确认）；`_attr_bool01` 仅 0/1（bool/False/True 接受，2/-1/1.0/"1"/None/tuple/list → `E_ATTR_VALUE`，缺省 0）；importer 已先拒绝 transA/transB 非 0/1（`E_ATTR_VALUE`）。
- 字节级不变性：worktree 与主仓基线 `c626990` 的 `lower_graph(precision="f16").legacy_ir` 对 `mlp_tabular`、`mnist`、`mobilenetv2`、`googlenet`、`efficientnet_lite4` 5 模型逐字节一致（JSON canonical cmp 相同；sha256 见 `notes/xmnpu-p3-sdk-sync-20261228-r99.md` §4）。
- 主机回归（全部 RC=0）：gemm_transa **63/63**（max_abs 0.01023，参考自校验 worst 4.768e-07）、gemm_rank2_m 46、matmul_rank2_m 24、matmul_batch 19、lowering 311、IR 36、passes 35、guard 209、preflight 65、runner_preflight 14、frame_manifest 13、QA 26/26、softmax 25、resize 36、ncl1d_act 23、conv1d 13、conv1d_batch 19、conv_batch 15、convtranspose 33、convtranspose_batch 24、convtranspose1d 30、convtranspose1d_batch 35、pool1d_ext 139、pool1d 148、gap1d 111、gmp1d 76、globalmaxpool 86、bn1d 41、io_ncl1d 52、slice1d 38、split1d 33、slice 8、bcast 35、bcast_pos 40、concat1d 32、pad1d 65、layout_ops 30、compile 32、robustness 40、ops_kernels 8、p4_evidence 8、ulp_report 23/23、e2e_registry 5、e2e_model 29；另加 `test_xmnpu_bcast.py` 16/16。
- 限制：**仅主机/离线**，未触设备/adb/su/NPU/重启，不 push，不得写 device proven；仅 rank-2 Gemm、A 必须常量；动态 A transA=1 fail-closed；rank-3 batched Gemm transA=1 fail-closed；transA=0 Gemm/MatMul 不变；无新 ELF/kernel/runtime/ABI/guard/preflight/阈值/默认行为/验收口径变更。
- 文档/SDK 同步见 `notes/xmnpu-p3-sdk-sync-20261228-r99.md`。

## 扩展：Gemm transA=1 动态 A（运行时 copy2d 转置物化，复用 rank-2 路径）

日期：2026-12-28。分支 `qwen/gemm-transa-dyn`（基线 main `cacf090`，已含 R99 常量 transA=1）。
**仅主机/离线**：不触设备/adb/su/NPU；不改 guard/preflight/ELF/内核库/plan ABI；不 push；
不引入新 kernel/ELF/ABI/默认行为/阈值；`transA=0`、MatMul、常量 transA=1 路径行为/字节保持不变。

### 目标与语义

ONNX `Gemm`（rank-2）`transA=1` 且 **A 为动态张量**（图输入或上游 op 输出，逻辑 shape `[K,M]`、
f16、静态、rank-2）的主机 lowering。语义严格 ONNX Gemm：`Y = alpha * A^T * B' + beta * C`。
动态 A 的 ready rank-2 buffer `[N=K, Cp=_align(M)]` 在 lowering 中经**每输出行一个 copy2d 节点**
转置为物理 NLC rank-2 f16 `[M, Cp=_align(K)]`（通道零填充，零初始化 scratch 保证 padding 为零），
随后**复用现有 rank-2 Gemm 1x1-conv GEMM 路径**（`_lower_gemm` 的 A-source else 分支，与常量
transA=1 相同的 `transA_mat` 布局）——不引入新 kernel/ELF/ABI。alpha/beta/C 广播规则与
transA=0 / 常量 transA=1 完全一致。

### 实现（改动文件）

- `tools/xmnpu_lowering.py` `_lower_gemm`：
  - transA=1 门：常量 A → 原路径不变（`_is_const` → `_const_array` → rank-2 校验）；动态 A →
    `dyn_a=True`，fail-closed 校验：`_shape_of(a)` 必须 rank-2（否则 `E_LOWERING`
    "transA=1 dynamic A must be rank-2 [K,M]"）；`self.views.get(a)` 非 None → `E_LOWERING`
    （view 操作数，动态 transA=1 需物化 rank-2 buffer）；`graph.values[a].dtype != "f16"` →
    `E_LOWERING` "transA=1 dynamic A must be f16 (got dtype ..); supply a constant A [K,M] or an
    f16 dynamic A [K,M]"（消息含 "transA=1" 与 "constant"，兼容既有负例）。
  - 物化块：K 已知后，动态 A 取 `a_shape` 的 Ka/Ma，K/M 不符 → `E_SHAPE_INFER`（常量消息字节不变，
    动态用 "dynamic" 措辞）；`_ensure_ready(a)` 后校验 ready 记录 rank==2 且 N==K 且 C==M 且
    Cp==_align(M) 且 logical_shape==(K,M)，否则 `E_LOWERING`；`at_buf=_scratch("gemm_at_..")`；
    对 m in range(M) 发 `self._copy2d(ar_src["buf"], at_buf, rows=K, copy=1, src_row=ar_src["Cp"],
    dst_row=1, src_off=m, dst_off=m*Cp_a)`（A^T[m,k]=A[k,m]：dst[m*Cp_a+r]=src[r*Cp_src+m]）；
    循环后 `self.nodes[-1]["out_bytes"]=M*Cp_a*2`（补全 padded 尺寸，供 conv 读完整 [M,Cp_a]）；
    `transA_mat={"buf":at_buf,"rank":2,"N":M,"H":1,"W":1,"C":K,"Cp":Cp_a,"logical_shape":(M,K)}`；
    notes 记录 copy2d 节点数。常量分支不变。
- `tools/test_xmnpu_onnx_gemm_transa_dynamic.py`：新增（23 项自包含测试，见下）。
- `notes/xmnpu-p1-matmul-batch.md`：本节 + 头部分支列表。

### 支持矩阵（与常量 transA=1 / transA=0 对齐）

- A：动态 `[K,M]` f16 rank-2（图输入 / 上游 Add/Mul 等 op 输出）；常量 A 走原路径；非 rank2 / 非 f16 /
  view 操作数 → fail-closed。
- B：常量 rank-2 `[K,N]`（transB=0）或 `[N,K]`（transB=1）；动态 B → fail-closed（既有约束不变）。
- M：1/2/3/4/5（含 K=1、N=1、K=16 对齐边界）。
- C：omit / scalar / [N] / [1,N] / [M,N] / [M,1]（M==1 仅列 bias [N]/[1,N]，scalar 拒绝；M>1 全支持）。
- alpha/beta：任意浮点；transA：仅 0/1。

### 失败诊断（fail-closed，结构化）

- 动态 A 非 rank-2 → `E_LOWERING` "transA=1 dynamic A must be rank-2 [K,M], got shape .."。
- 动态 A 非 f16（f32/f64）→ `E_LOWERING` "transA=1 dynamic A must be f16 (got dtype ..); supply a
  constant A [K,M] or an f16 dynamic A [K,M]"。
- 动态 A 为 view 操作数 → `E_LOWERING` "... has view kind ..; dynamic transA=1 requires a
  materialized rank-2 [K,M] f16 buffer"。
- 动态 A ready 记录布局不符 → `E_LOWERING` "... is not a materialized rank-2 [K=.., M=..] f16 buffer"。
- 动态 A shape 与输出不兼容 → `E_SHAPE_INFER` "transA=1 dynamic A shape .. incompatible with output .."。
- 非法 transA / 动态 B / 非法 C / rank-3/4 动态 A → 既有 E_ATTR_VALUE / E_LOWERING / E_SHAPE_INFER
  （importer 先拒绝 rank≠2 与 transA∉{0,1}）。绝不静默把 transA=1 当 0。

### 测试（仅主机，GC interpret 对拍独立参考）

`tools/test_xmnpu_onnx_gemm_transa_dynamic.py` **23/23**（实测最大正例误差 **0.006886**，atol/rtol 2e-2）：
- 参考自校验：显式 row/col/k fp64 循环 Gemm(transA=1, f16 操作数) == numpy-matmul ==
  onnx.reference.ReferenceEvaluator（worst numpy=0，worst refeval=0.002327，f16 累加舍入）。
- 正例 14 组：M=1/2/3/4/5、K=1/3/16（含对齐与 K=1 边界）、N=1/4/16、transB=0/1、
  alpha/beta ∈ {1/1, 0.5/2, 2/1}、C ∈ {omit, scalar, [N], [1,N], full [M,N], [M,1]}（遵守 M==1 限制）、
  A ∈ {图输入, 上游 Add(x,y), 上游 Mul(x,常量)}（上游 op 参考按 f16 算术复现中间值）。
- 负例 8 组：A rank-3 / rank-4（E_SHAPE_INFER "2-D"）、动态 B（E_LOWERING "constant"）、
  transA=2/-1（E_ATTR_VALUE）、非法 C（E_SHAPE_INFER）、f32 动态 A（E_LOWERING，含 "transA=1"+"constant"）、
  MatMul+transA 属性（E_ATTR_VALUE）。

回归（全部通过）：`test_xmnpu_onnx_gemm_transa.py` 63/63、`test_xmnpu_onnx_gemm_rank2_m.py` 46/46、
`test_xmnpu_onnx_matmul_rank2_m.py` 24/24、`test_xmnpu_onnx_matmul_batch.py` 19/19、
`test_xmnpu_ir.py` 36/36、`test_xmnpu_lowering.py` 311/311（需临时链接 mnist 夹具，跑完删除）、py_compile。

### 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_gemm_transa_dyn"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_gemm_transa_dyn"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_gemm_transa_dynamic.py          # 23/23
tools/mlvenv/bin/python tools/test_xmnpu_onnx_gemm_transa.py                  # 63/63（常量路径回归）
# lowering 311 需夹具（跑完删除）：
MAIN="/vol1/1000/DeepSeek 工作区/小米Pad项目"
mkdir -p models/prepared
ln -sf "$MAIN/models/prepared/mnist.onnx" models/prepared/mnist.onnx
ln -sf "$MAIN/models/golden/mnist.npz"    models/golden/mnist.npz
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py                          # 311/311
rm -f models/prepared/mnist.onnx models/golden/mnist.npz; rmdir models/prepared
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_onnx_gemm_transa_dynamic.py
```

### 限制 / 未做项

- 仅 rank-2 Gemm；rank-3/batched Gemm 仍 fail-closed（MatMul only，既有行为）。
- 动态 A 必须 f16 rank-2 物化 buffer；f32/f64 动态 A、view 操作数（如 Transpose 视图）fail-closed。
- 转置走每输出行一个 copy2d 节点（O(M) 节点，复用现有 copy2d 原语，无新 kernel/ELF/ABI）；
  未触设备，真机验证待后续（仅本地通过）。
- 未改 guard/preflight/阈值/默认行为/文档同步文件；未 push。
