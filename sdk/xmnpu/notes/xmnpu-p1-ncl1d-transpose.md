# P1 rank-3 Transpose：NCL [N,C,L] ↔ NLC [N,L,C] 置换主机 lowering（Q15）

> 分支 `qwen/transpose-ncl1d`，基线 `e2df43f`（R106 文档/SDK 同步）。
> 仅主机/离线，不触设备/adb/su/NPU，不 push；不改主仓/其他 worktree/README/SDK/docs/阈值/默认行为/ELF/内核库。
> 本文记录语义、支持矩阵、IO、限制、测试与实测误差。

## 1. 背景与问题

rank-3 NCL（1-D）张量在 lowering 中有两种物理表示：
- **NCL [N,C,L]**：`ncl1d` lifted rank-4，物理 NHWC `[N,1,L,Cp]`，逻辑 `[N,C,L]`
  （`ncl_logical_shape=(N,C,L)`）。Conv1d / CT1d / Pool1d / GAP1d / BN1d 输出即此表示。
- **NLC [N,L,C]**：rank-3，物理 `[N,L,Cp]`，逻辑 `[N,L,C]`（通道末轴，`Cp=_align(C)` 零填充）。

此前 rank-3 Transpose 仅支持「通道在末轴」的 NLC 置换（`p[2]==2` 的 NC 转置等），
**NCL↔NLC 的 `perm=[0,2,1]` 被 fail-closed 拒绝**（`test_xmnpu_lowering.py` 原有
`transpose_nlc_nonlast_rejected` 用例锁定该行为）。本任务补齐 NCL→NLC 与 NLC→NCL 两个方向。

## 2. 语义与实现（`tools/xmnpu_lowering.py`，+77/−0）

**核心观察：NCL 物理 NHWC `[N,1,L,Cp]` 与 NLC 物理 `[N,L,Cp]` 是逐字节相同的缓冲**
（均为 `N*L` 行、每行 `Cp` 个 f16、通道 `c` 在行内偏移 `c`、padding 通道为零）。
因此 `perm=[0,2,1]` 在两个方向上都是**零拷贝逻辑重标注**：复用同一 `buf`，不新增
copy2d / layout 原语 / 缓冲 / ELF / kernel / plan ABI。

新增两个助手方法（插在 `_transpose_via_layout` 后、`_lower_transpose` 前）：

- `_transpose_ncl_to_nlc(inp, out_name, r, out_shape, node_label)`：NCL→NLC。
  经 `_ncl1d_geom` fail-closed 校验几何（rank-4 lifted `[N,C,1,L]` 或 rank-3 GAP `[N,C,1]`，
  `Cp==_align(C)`），校验 `out_shape==(N,L,C)`；输出 ready 重标注为 rank-3 NLC
  `{buf, rank:3, N, L, C, Cp, logical_shape:(N,L,C)}`。
- `_transpose_nlc_to_ncl(inp, out_name, r, out_shape, node_label)`：NLC→NCL。
  校验输入逻辑 shape `==(r.N,r.L,r.C)`、`Cp==_align(C)`、`out_shape==(N,C,L)`；
  输出 ready 重标注为 `ncl1d` lifted rank-4
  `{buf, rank:4, N, H:1, W:L, C, Cp, logical_shape:(N,C,1,L), ncl1d:True, ncl_logical_shape:(N,C,L)}`，
  即 Conv1d / BN1d / 1-D pool / Softmax(axis=1) 等 NCL 消费者期望的 lifted-ready 契约。

接线（`_lower_transpose` 三处早退分支）：
- rank-4 分支开头：`r.get("ncl1d") and perm==[0,2,1]` → `_transpose_ncl_to_nlc`。
- rank-3 分支开头：`r.get("ncl1d") and perm==[0,2,1]` → `_transpose_ncl_to_nlc`（GAP rank-3 NCL）。
- rank-3 通道末轴检查后：`perm==[0,2,1] and not r.get("ncl1d")` → `_transpose_nlc_to_ncl`。

两方向均计入 `stats["transpose_ncl_nlc"]` 并写 `notes`。

## 3. 支持矩阵

| 输入布局 | perm | 输出布局 | 状态 |
|---|---|---|---|
| NCL [N,C,L]（ncl1d rank-4 / GAP rank-3） | [0,2,1] | NLC [N,L,C] | ✅ 零拷贝 |
| NLC [N,L,C]（rank-3，通道末轴） | [0,2,1] | NCL [N,C,L] | ✅ 零拷贝 lifted |
| NCL 其它 perm（如 [2,1,0]/[1,2,0]） | — | — | ❌ fail-closed E_LOWERING |
| NLC 其它 perm（非 [0,2,1] 且非既有 NC 转置） | — | — | ❌ fail-closed（既有行为） |
| rank-2 / rank-4 NCHW/NHWC / rank-5 Transpose | — | — | 既有行为，逐字节不变 |
| 动态 shape | — | — | ❌ fail-closed E_DYNAMIC_SHAPE |
| f64 图输入 | — | — | ❌ fail-closed E_LOWERING（仅 f32/f16） |
| rank-4 NHWC 输入 + rank-3 perm（rank 不匹配） | — | — | ❌ fail-closed |

约束：f16、静态 shape、N≥1、C≥1、L≥1。NCL 通道 padding（Cp−C）由 `pack_input` 零填充，
Transpose 零拷贝不污染；输出 NLC 通道 padding 为零；输出 NCL 的 lift 标记 / IO 正确。

## 4. IO 元数据（`_io_entry`）

- NCL 输出：`logical_layout="NCL"`，`physical_layout="NHWC"`，`physical_shape=[N,1,L,Cp]`，
  `channel_pad=Cp`，`channel_logical=C`。
- NLC 输出：`logical_layout="linear"`，`physical_layout="linear"`，`physical_shape=[N,L,Cp]`。
- 图输入 NCL（喂 Conv1d 等）：`logical_layout="NCL"`，`physical_layout="NHWC"`。
- 图输入 NLC（喂 Transpose）：`logical_layout="linear"`，`physical_shape=[N,L,Cp]`。

## 5. 测试（`tools/test_xmnpu_onnx_transpose_ncl1d.py`，新增 78 项，独立 numpy + ONNX ReferenceEvaluator 双参考）

- **NLC→NCL**（图输入 NLC → Transpose → NCL 图输出）：N=1/2、C=5/8/16/17（Cp 对齐/非对齐）、
  L=1/3/7/33；逐例校验精度、输出 NCL/NHWC IO、输入 linear/NLC IO、`pack_input` 通道 padding 全零、
  ONNX ReferenceEvaluator 第二参考。最大误差 **9.7e-4**（≤2e-2）。
- **NCL→NLC**（Conv1d NCL 输出 → Transpose → NLC）：N=1/2、C=5/8/16/17、L=1/3/7/33；
  校验精度、输入 NCL/NHWC IO、输出 linear/NLC IO。最大误差 **1.77e-2**（≤3e-2，含 Conv1d f16 累加）。
- **roundtrip**：NLC→T[0,2,1]→T[0,2,1]→NLC 恒等（误差 7.5e-4 ≤1e-3）；
  NCL(Conv1d)→T→T→回 NCL（误差 5.5e-3 ≤3e-2）。
- **下游链**：NLC→T→NCL→Softmax(axis=1)（4.0e-4）、→Conv1d（4.0e-3）、→Relu（8.6e-4）、→Add（1.5e-3）；
  NCL(Conv)→T→NLC→Relu（2.4e-3）。NCL/NLC 消费者均接受重标注后的 lifted-ready / linear 契约。
- **负例 fail-closed**：NLC perm=[2,1,0]、[1,2,0] 拒绝（E_LOWERING + op=Transpose）；
  f64 输入拒绝（E_LOWERING）；动态 shape 拒绝（E_DYNAMIC_SHAPE）；rank-4 NHWC + rank-3 perm 拒绝。
- **结果：78 passed, 0 failed；全程最大误差 0.017662。**

## 6. 回归（全部不退化）

| 测试 | 结果 |
|---|---|
| `tools/test_xmnpu_lowering.py` | 311/311（`transpose_nlc_nonlast_rejected` 改用 perm=[2,1,0]，[0,2,1] 已由 Q15 支持） |
| `tools/test_xmnpu_ir.py` | 36/36（临时只读链接全部 prepared/golden 模型，跑后删除） |
| `tools/test_xmnpu_onnx_conv1d.py` | 13/13 |
| `tools/test_xmnpu_onnx_ncl1d_softmax.py` | 25/25 |
| `tools/test_xmnpu_onnx_pad1d.py` | 65/65 |
| `tools/test_xmnpu_onnx_bn1d.py` | 41/41 |
| `tools/test_xmnpu_io_ncl1d.py` | 52/52 |
| `tools/test_xmnpu_onnx_slice1d.py` | 38/38 |
| `py_compile`（lowering / 新测试 / lowering 测试） | OK |

rank-4 NCHW/NHWC/NLC、rank-2 Transpose 行为逐字节不变（既有 311/311 回归覆盖）。

## 7. 限制与未做

- 仅支持 f16、静态 shape、`perm=[0,2,1]` 两个方向；其它 perm / rank / 布局 / 动态 / f32/f64 保持既有或 fail-closed。
- 零拷贝重标注依赖「NCL 物理 NHWC 与 NLC 物理逐字节相同」这一缓冲布局不变量；若未来物理布局改变须同步更新。
- 未做真机验证（仅主机/离线）；待真机冒烟。
- 未新增 ELF/kernel/plan ABI，未改 guard/preflight/默认行为。

## 8. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_transpose_ncl1d"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_transpose_ncl1d"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_transpose_ncl1d.py   # 78/78
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py               # 311/311
```
## 9. R108 集成记录（flash/integrate-r108，2026-12-28；仅主机/离线）

- 源提交 `414f3f7`（分支 `qwen/transpose-ncl1d`，基于 `e2df43f` = Round 106 同步提交，未含 R107 同步）cherry-pick 到 `0ffa1d7`（Round 107 同步）之上为 `840a0fb`，4 files +616/-3，无冲突；保留 R107 rank-4 NCHW Pad edge/nonzero、R106 rank-3 NCL Pad 等全部行为；`LOWERING_OPS` 49、IR registry 87 不变；无新 ELF/kernel/runtime/plan ABI 或 guard/preflight/阈值/默认行为改动。
- `tools/test_xmnpu_lowering.py` 的 `transpose_nlc_nonlast_rejected` 已随源提交改为 `perm=[2,1,0]`（原 `[0,2,1]` 现合法），无需额外改动；`lowering` 311/311。
- Round108 测试适配 `480ae98`：`tools/test_xmnpu_onnx_gmp1d.py` 旧负例 `neg rank3 swap view`（x `[1,4,8]` NLC → Transpose `[0,2,1]` → GlobalMaxPool，原断言 `E_LOWERING`）随本功能的零拷贝 NCL 视图失效，改为正例数值校验（与 `x.astype(np.float32).max(axis=1).reshape(1,8,1)` 逐位一致，含 ±3.0e4 极值），仍 76/76。
- 回归：38 测试脚本 + `py_compile` + QA 26/26 全 RC=0（TMPDIR `.tmp_flash_r108`，日志 `.tmp_flash_r108/logs`）；`transpose_ncl1d` 78/78（最大误差 0.017662）、`gmp1d` 76/76；仅主机/离线，未真机验证，不得写 device proven；SDK 镜像见 `notes/xmnpu-p3-sdk-sync-20261228-r108.md`。
