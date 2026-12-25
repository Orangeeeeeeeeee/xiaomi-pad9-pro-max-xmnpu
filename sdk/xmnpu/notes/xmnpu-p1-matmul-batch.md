# P1 MatMul 主机 lowering（batched rank-3 [B,M,K] + rank-2 materialized M>1）

日期：2026-12-26。分支 `qwen/matmul-batch`（基线 main `e9b0ab9`，Round71）实现 batched rank-3；
分支 `qwen/matmul-rank2-m`（基线 `645e458`）扩展 rank-2 materialized A（M>1），见文末「扩展」节；
分支 `qwen/gemm-rank2-m`（基线 `c2adf39`，已含 matmul-rank2-m）扩展 **Gemm rank-2 materialized A（M>1）**，
见文末「扩展：Gemm rank-2」节。
分支 `qwen/gemm-full-c`（基线 `ea2496e`，已含 gemm-rank2-m）扩展 **Gemm rank-2 M>1 完整
[M,N] 矩阵 C 与 [M,1] 行广播 C**，见文末「扩展：Gemm 完整 C / 行广播 C」节；
见文末「扩展：Gemm rank-2」节；
分支 `qwen/matmul-b-rank3`（基线 `ea2496e`，Round74，已含 Gemm M>1）扩展 **batched MatMul 常量 rank-3 B
`[B,K,N]`（逐 batch 权重）+ 可选 A rank-2 广播**，见文末「扩展：常量 rank-3 B」节。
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
