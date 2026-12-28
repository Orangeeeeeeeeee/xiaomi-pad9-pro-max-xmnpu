# P1 rank-3 NCL（1-D）Slice 与 Split 主机 lowering 补齐

> 分支 `qwen/slice-split`，基线 `52b9ddb`（main）。仅主机/离线，不触设备/adb/su/NPU，不 push。
> 本文记录范围、实现、语义、精度、限制与测试证据。属 1-D NCL 链（Conv1d/Relu/Concat/Pad/IO）的后续能力，
> 使 Slice/Split 能消费并产出 `ncl1d` lifted 表示（物理 NHWC `[N,1,L,Cp]`，逻辑 `[N,C,L]`）。

## 1. 背景与问题

rank-3 NCL 图上的 Conv1d / CT1d / Pool1d / GAP1d / BN1d / Relu / Concat / Pad 输出 ready 是 `ncl1d`
lifted 表示（物理 rank-4 `[N,1,L,Cp]`，逻辑 `[N,C,L]`，`Cp=_align(C)`）。此前 `_lower_slice` / `_lower_split`
只认 NHWC（rank-4 `[N,H,W,C]`）与 NLC（rank-3 `[N,L,C]`）布局，**对 `ncl1d` 输入直接 fail-closed**
（`_ensure_ready` 后 `r.get("nhwc") or r["rank"] != rank` 抛错，或落到错误布局分支静默错算）。本任务补齐
该缺口：Slice/Split 在 rank-3 NCL 输入上按 NCL 轴语义做纯拷贝 lowering，输出保持 `ncl1d` lifted 约定，
可作后续 Conv1d/Relu/Concat/Pad 的输入，也能作图输出经 IO 正确写出。

## 2. 范围

- **Slice 1-D NCL（已完成）**：f16 rank-3 NCL 输入，常量 `starts/ends/axes/steps`。覆盖 axes N(0)/C(1)/L(2)
  常用组合、负 indices/负 axes 归一化（importer 已归一化，lowering 幂等）、正向 step。
  - N 轴：step==1 整段拷贝；step>1 逐 batch 拷贝（`length ≤ 4096` 上限）。
  - L 轴：step==1 逐 batch 段拷贝；step>1 逐 (batch, 位置) 拷贝（`N*length ≤ 4096` 上限）。
  - C 轴：step==1 逐 (batch, 位置) 行拷贝 `copy=length`（`src_row=Cp`，`dst_row=Cp_o`）。
    **C 轴 step>1 显式 fail-closed**（`E_LOWERING` + hint），因当前架构无通道步长拷贝展开；负 step 全局拒绝。
- **Split 1-D NCL（已完成）**：沿 N/C/L 轴拆分为 1-D NCL 多输出。支持显式 `split` 非均匀段与等分
  （importer 归一化后的 `attrs["split"]`）、2/3 输出、负 axis。通道拆分逐段拷贝、`Cp` 逐段对齐
  （`dst_row=_align(part)`），pad 区不覆盖相邻段。
- **不做**：不改 guard/preflight/阈值/默认行为/ELF/runtime/kernel/plan ABI；不写 main；不改 docs/SDK 同步
  文件（集成轮做）；保持 NLC/rank4/rank2 既有行为不变；负 step、C 轴 step>1、零尺寸输出、多轴 Slice、
  split 段和≠轴维、axis 越界均 fail-closed 并写明诊断。

## 3. 实现（`tools/xmnpu_lowering.py`）

### 3.1 `_lower_slice`（插入 ncl1d 分支）
- 把 `r = self._ensure_ready(xin)` 从原 out_shape 检查之后**提前**到 axis 范围检查之后（既有测试输入均已
  materialize，提前安全；基线 311/311 验证）。
- 既有通道 step 检查（`rank==3 and axis==2`，把 NLC 的 C 轴当通道轴拒 step>1）加 `and not r.get("ncl1d")`
  守卫——NCL 的 axis==2 是 L 轴，不应被当作通道轴拒绝。
- out_shape 检查后插：`if r.get("ncl1d") and rank == 3: self._lower_slice_ncl1d(...); stats["slice_ops"]+=1; return`。

### 3.2 `_lower_split`（插入 ncl1d 分支）
- `len(split) != len(outs)` 检查后插：`if r.get("ncl1d") and rank == 3: self._lower_split_ncl1d(...);
  stats["split_ops"]+=1; return`（在 rank4/rank3 布局分支之前）。

### 3.3 新增 helper（`_lower_slice` 之后、`_lower_pad` 之前）
- **`_ncl1d_geom(r, in_shape, label, op) -> (N, C, L, Cp, L_phys)`**：校验 `ncl_logical_shape == in_shape`；
  rank-4 须 `H==1, N==N, C==C, W==L`（lifted `[N,1,L,Cp]`）；rank-3 须 `H==1, W==1, L==1`（GAP `[N,1,1,Cp]`）；
  `Cp == _align(C)`；`L_phys = r["W"]`（lifted=L，GAP=1）。任一不符抛 `E_LOWERING`，绝不静默错拷。
- **`_lower_slice_ncl1d(node, out, out_shape, in_shape, axis, st, en, step, length, r)`**：
  - `batch_stride = L_phys * Cp`；输出 buf 经 `_out_buf(out)`。
  - axis0（N）：step==1 → `copy2d(rows=length*L_phys, copy=Cp, src_row=Cp, dst_row=Cp, src_off=st*batch_stride,
    dst_off=0)`，`rows>65535` 拒；step>1 → 逐 i `src_n=st+i*step`，`rows=L_phys`，`length≤4096` cap。
  - axis1（C）：step==1 → `copy2d(rows=N*L_phys, copy=length, src_row=Cp, dst_row=Cp_o, src_off=st, dst_off=0)`；
    **step>1 → `E_LOWERING` fail-closed**（hint：改写为通道轴 Gather 或逐通道 Slice 链）。
  - axis2（L）：step==1 → 逐 n `copy2d(rows=length, copy=Cp, src_off=(n*L_phys+st)*Cp, dst_off=n*length*Cp)`；
    step>1 → 逐 (n,i) `rows=1`，`src_l=st+i*step`，`N*length≤4096` cap。
  - 输出恒写 rank-4 lifted ncl1d ready：`{"buf","rank":4,"N":N_o,"H":1,"W":L_o,"C":C_o,"Cp":Cp_o,
    "logical_shape":(N_o,C_o,1,L_o),"ncl1d":True,"ncl_logical_shape":(N_o,C_o,L_o)}`，`Cp_o=_align(C_o)`。
- **`_lower_split_ncl1d(node, outs, in_shape, axis, split, r)`**：
  - `sum(split) != dim` → `E_SHAPE_INFER`；`part<=0` → 拒（零尺寸）。
  - axis0（N）：逐段 `copy2d(rows=part*L_phys, copy=Cp, src_off=off*batch_stride, dst_off=0)`，`rows>65535` 拒。
  - axis1（C）：逐段 `copy2d(rows=N*L_phys, copy=part, src_row=Cp, dst_row=_align(part), src_off=off, dst_off=0)`
    —— 只拷逻辑通道段，`Cp_out` 对齐行距，pad 区不覆盖相邻段。
  - axis2（L）：逐 (n,段) `copy2d(rows=part, copy=Cp, src_off=(n*L_phys+off)*Cp, dst_off=n*part*Cp)`。
  - 每输出恒写 rank-4 lifted ncl1d ready（`Cp_o=_align(C_o)`）。

### 3.4 语义与布局约定
- Slice/Split 是**纯拷贝/重排**（无算术），f16 精确整数输入下最大误差为 0（逐位）。
- 输出逻辑 shape/物理布局与 `ncl1d` 约定一致：逻辑 `[N_o,C_o,L_o]`、物理 `[N_o,1,L_o,Cp_o]`，
  `ncl_logical_shape=(N_o,C_o,L_o)`，可被下游 Conv1d/Relu/Concat/Pad 与边界 IO 消费。
- 通道拆分（Split axis1 / Slice axis1）输出 `Cp_o=_align(C_o)` 可能 > `C_o`；pad 区 `[C_o,Cp_o)` 为垃圾，
  但下游只读逻辑 C 通道，Concat ncl1d 校验 `Cpi==_align(Ci)` 一致，不静默错算。

## 4. 测试

新增独立 numpy 参考对拍 GC `interpret` 的测试（仅主机）：

- **`tools/test_xmnpu_onnx_slice1d.py`**：38 项。覆盖 axis N/C/L、负 axis（-1/-2/-3）、负 indices、
  step（N/L step>1）、C 非 8 对齐、L 奇偶、N=1/2、多段中间切片、图输出 IO（`logical_layout=NCL`/
  `physical_layout=NHWC`/`logical_shape`）、链式 `Conv1d→Slice→Relu`（L/C/N 轴）、`Slice→Concat`、
  `Slice→Pad`（L/C）、`Slice→Conv1d`（C/L）。负例：C 轴 step>1（`E_LOWERING`）、负 step（`E_LOWERING`）、
  零尺寸输出（`E_SHAPE_INFER`）、shape 不符（`E_SHAPE_INFER`）、多轴（`E_LOWERING`）。
  **最大误差：纯 Slice 拷贝 = 0；链式算子 = 0.000460885**（容差 `ATOL_CHAIN=2e-2`）。
- **`tools/test_xmnpu_onnx_split1d.py`**：33 项。覆盖 axis N/C/L、负 axis、非均匀 split 段、等分
  （`num_outputs` 推断）、2/3 输出、C 非对齐逐段 `Cp` 对齐、多输出图 IO、链式 `Split→Relu`（每段）、
  `Split→Concat`（拼回原样）、`Conv1d→Split→Relu`。负例：split 段和≠轴维（`E_SHAPE_INFER`）、零尺寸段
  （`E_SHAPE_INFER`）、axis 越界（`E_ATTR_VALUE`）。
  **最大误差：纯 Split 拷贝 = 0；链式算子 = 0.000307381**（容差 `ATOL_CHAIN=2e-2`）。

生产者用 `MaxPool kernel_shape=[1] strides=[1]` 恒等（ncl1d lifted）或 `Conv1d`；输入用 f16 可精确表示的
整数（`-8..8`）使纯拷贝误差为 0。参考实现为独立 numpy fp32（`ref_slice`/`ref_split`/`ref_conv1d`/`ref_relu`/
`ref_concat`/`ref_pad_ncl`）。

## 5. 回归（均不退化）

- `tools/test_xmnpu_lowering.py`：**311/311**。
- `tools/test_xmnpu_onnx_slice.py`：8/8。
- `tools/test_xmnpu_onnx_conv1d.py`：13/13。
- `tools/test_xmnpu_onnx_conv1d_batch.py`：19/19。
- `tools/test_xmnpu_onnx_concat1d.py`：最大误差 0.00096488（容差内）。
- `py_compile`：`xmnpu_lowering.py` + 两个新测试文件均 OK。

## 6. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_slice_split"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_slice_split"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_slice1d.py     # 38 passed, 0 failed
tools/mlvenv/bin/python tools/test_xmnpu_onnx_split1d.py     # 33 passed, 0 failed
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py         # 311 passed, 0 failed
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py \
    tools/test_xmnpu_onnx_slice1d.py tools/test_xmnpu_onnx_split1d.py
```

## 7. 限制与未做项

- **C 轴 step>1 fail-closed**：当前架构无通道步长拷贝展开（copy2d 只能连续行拷贝），显式 `E_LOWERING` +
  hint（改写为通道轴 Gather 或逐通道 Slice 链），不静默错算。负 step 全局拒绝（既有检查）。
- **strided N/L step 上限**：`length≤4096`（N 轴）/ `N*length≤4096`（L 轴），超出 `E_LOWERING`（防 copy2d
  节点爆炸）；batch/H/W 段 `rows≤65535`（copy2d 行循环 16 位）。
- **零尺寸输出/段**：fail-closed（`E_SHAPE_INFER`），不支持。
- **多轴 Slice**：fail-closed（`E_LOWERING`，既有检查）。
- **动态 shape / 非 const starts/ends/axes/steps/split**：不支持（importer 要求常量，既有约束）。
- **真机验证**：未做（仅主机 `interpret` 对拍）；待集成轮真机冒烟。
- **SDK/docs 同步**：未做（集成轮做）。

## 8. 改动文件

- `tools/xmnpu_lowering.py`：`_lower_slice`/`_lower_split` 插 ncl1d 分支 + 通道 step 守卫 + 提前 ensure_ready；
  新增 `_ncl1d_geom`/`_lower_slice_ncl1d`/`_lower_split_ncl1d`。
- `tools/test_xmnpu_onnx_slice1d.py`（新增）、`tools/test_xmnpu_onnx_split1d.py`（新增）。
- `notes/xmnpu-p1-ncl1d-slice-split.md`（本文）。

_最后更新：2026-12-28（Qwen slice-split 子代理，分支 `qwen/slice-split`，基线 `52b9ddb`）。_

---

## 9. Round 95 集成记录（ice/integrate-r95，2026-12-28）

- 基线/分支：`52b9ddb`（Round 94 同步后）/ `ice/integrate-r95`（worktree `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_integration_r95`；TMPDIR `.tmp_ice_r95`）；仅 cherry-pick `qwen/slice-split@613e59e` 单提交（父 `52b9ddb`；4 files +1086/-2：`tools/xmnpu_lowering.py` +166/-2、`tools/test_xmnpu_onnx_slice1d.py` 411 行新建、`tools/test_xmnpu_onnx_split1d.py` 376 行新建、`notes/xmnpu-p1-ncl1d-slice-split.md` 133 行新建），无冲突；提交 `ed78efb`，diff vs `52b9ddb` 为 4 files +1086/-2。
- 保留 R94/R93/R91/R89–R90 全部内容；本轮文档/SDK 同步见 `notes/xmnpu-p3-sdk-sync-20261228-r95.md`。
- 测试：`tools/test_xmnpu_onnx_slice1d.py` **38/38 PASS**；`tools/test_xmnpu_onnx_split1d.py` **33/33 PASS**；`tools/test_xmnpu_lowering.py` **311/311 PASS**；`tools/test_xmnpu_onnx_slice.py` **8/8 PASS**；py_compile 通过；主机全量回归见同步记录 §4（全部 RC=0）。
- 严格限制不变：**仅主机/离线/`interpret` 对拍**，未真机验证（不得写 device proven）、未触设备/adb/su/NPU/重启；C 轴 step>1 与负 step fail-closed、多轴拒绝、strided N/L 上限 4096、零尺寸/段和校验、动态 shape/非常量属性不支持；不改 guard/preflight/阈值/默认行为；无新 ELF/kernel/runtime/plan ABI。

_最后更新：2026-12-28（ice/integrate-r95 cherry-pick 集成，38/38 + 33/33，主机回归全绿）。_
