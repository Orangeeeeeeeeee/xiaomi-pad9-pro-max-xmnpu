# P1 — rank-4 NCHW [N,C,H,W] f16 Pad 扩展：mode="edge" 与 constant_value≠0

> 任务 Q14：rank-4 NCHW f16 Pad 扩展 `mode="edge"` 与 `constant_value != 0`（仅空间 H/W 轴、N/C pad=0、正 pad；静态 shape）。
> 分支 `qwen/pad-rank4 @74ab676`，工作树 `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_pad_rank4`。仅主机/离线，未设备验证。
> 改动文件：`tools/xmnpu_lowering.py`（rank-4 edge/非零 constant 分支）、`tools/xmnpu_ops.py`（新增 `pad_edge_f16` 原语）、`tools/test_xmnpu_lowering.py`（诊断测试更新）；新增 `tools/test_xmnpu_onnx_pad_rank4_modes.py`、本笔记。
> **未改** guard/preflight/阈值/默认行为、xmnpu_ir/importer、README/toolchain/acceptance/SDK 同步文档；无新 ELF/kernel/runtime/plan ABI；rank-3 NCL 分支（含 R106 将合入的 edge/nonzero）未触碰。

## 1. 语义与支持范围

rank-4 NCHW 输入/输出 `[N,C,H,W]`、f16、静态 shape。`pads` 为长度 8 的 `[n0,c0,h0,w0,n1,c1,h1,w1]`（NCHW 顺序）。本扩展仅支持**空间 H/W 轴**正 pad，且 **N/C pad 必须为 0**，否则 `E_LOWERING` fail-closed。输出仍为 NCHW：逻辑 shape `[N,C,H',W']`，物理 NHWC `[N,H',W',Cp']`（Cp=align16(C)），保持 lifted-ready 元数据。

### 模式支持矩阵（rank-4 NCHW）

| mode | constant_value | N/C pad | H/W pad | 行为 |
|---|---|---|---|---|
| `constant` | =0 | 允许 | 允许 | 既有行为，逐字节不变（zero-init buffer + copy2d） |
| `constant` | ≠0 | 必须 0 | 允许 | **新增**：spatial 区域填 cv，N/C 区域零 |
| `edge` | — | 必须 0 | 允许 | **新增**：空间边界复制 |
| `reflect` | — | 必须 0 | 允许 | 既有行为，不变（仅 L/H/W 空间） |
| 其他 | — | — | — | `E_LOWERING` "constant/reflect/edge only" |

### edge 实现（`tools/xmnpu_lowering.py:4629`）
N/C pad≠0 → `E_LOWERING` "edge mode supports spatial H/W pads only (N/C pads must be 0, pads=%r)"。
空间边界用新原语 `XOPS.pad_edge`（`tools/xmnpu_ops.py:1451`）：`_edge_map(nd,out_len,dim,left)=clamp(o-left,0,dim-1)`（`tools/xmnpu_ops.py:241`）把输出坐标映射到输入边界行/列；`_expand_pad_edge`（`tools/xmnpu_ops.py:388`）展开为逐行 gather/copy。pt/pl/pb/pr 为 H/W 四边 pad，N/C 固定 0。

### 非零 constant 实现（`tools/xmnpu_lowering.py:4644`）
- N/C pad≠0 → `E_LOWERING`（`:4652`）；`cv` 非有限（NaN/Inf）→ `E_LOWERING`（`:4656`）。
- `cv` 来源：input2（scalar const 张量，dtype 须匹配 data）或 legacy `value` 属性。`cvf=float(np.float16(cv))` 归一到 f16。
- 输出 buffer 先以 `self._materialize_scalar(cvf, int(OH)*int(OW)*Cp)`（`:4663`）整体填 cv，再对每个 N 用 copy2d 把输入的 4 个空间边界区域（上/下/左/右条带）拷入，N/C 区域保持 cv。

### constant_value 属性约束（重要）
ONNX opset13–17 的 Pad **不接受 `constant_value` 属性**（onnx 1.24.0 checker 拒绝；importer `check_attrs(("mode","pads","value"))` 亦拒绝）。非零 constant 的正确表达是 **cv 作为 input2**（scalar const 张量）或 legacy `value` 属性。二者均需跳过 `onnx.checker`（`use_checker=False`）才能 import；这是 ONNX 规范/前端限制，非本 lowering 缺陷。

## 2. fail-closed（清晰错误码，不静默截断/错布局）

| 场景 | 行为 | 错误码/消息 |
|---|---|---|
| edge 且 N/C pad≠0 | 拒绝 | `E_LOWERING` "edge mode supports spatial H/W pads only (N/C pads must be 0…)" |
| constant≠0 且 N/C pad≠0 | 拒绝 | `E_LOWERING` "constant_value=%r != 0 supports spatial H/W pads only (N/C pads must be 0…)" |
| constant≠0 且 cv 非有限 | 拒绝 | `E_LOWERING`（NaN/Inf） |
| 负 pads | 拒绝 | `E_ATTR_VALUE`（importer 拦截 "negative pads"） |
| mode=linear/其他 | 拒绝 | importer/lowering "mode" / "constant/reflect/edge only" |
| reflect 且 N/C pad≠0 | 拒绝 | `E_LOWERING` "reflect"（既有） |
| rank-5 | 拒绝 | `E_LOWERING` "rank" |
| 非 f16 / 动态 shape | 拒绝 | dtype/shape 校验 |

N 支持广播（不强制 N=1）；输出布局按 NCHW。rank-3 NCL 现有路径（R106 将合入 edge/nonzero）未在本分支重复实现/改动。

## 3. 测试

新增 `tools/test_xmnpu_onnx_pad_rank4_modes.py`（自包含 numpy f16 对拍，无 ONNX ReferenceEvaluator 依赖）：**49 passed / 0 failed**，实测最大绝对误差 **0.000976562**（链式 Conv2D 的 f16 累加 ULP；纯 pad 用例误差为 0）。容差 TOL_PAD=1e-6、TOL_CHAIN=1e-2。

覆盖：
- **edge**：对称 `[1,1,1,1]`、四边非对称 `[2,1,0,2]`、C=16 对齐、C=17 非对齐、N=2、仅 top-left、仅 bottom-right；N=1/2，C=5/8/16/17，H/W 变化。
- **constant_value≠0**：正 1.5、负 −2.5、小 0.5、f16max 65504、f16min −65504、非精确 0.1、`value` 属性 2.5、非对称负 −3.25。
- **既有回归**：constant0 spatial + all_dims（N/C pad）、reflect spatial。
- **链式**：Conv2D(3x3)→Pad(edge)→Relu、Conv2D(3x3)→Pad(cval2.5)→Add(bias−1.5)。
- **负例**：edge/cval 的 N pad、C pad；负 pad；linear；reflect N pad；rank5；动态 shape。

回归（全部通过）：
- `tools/test_xmnpu_lowering.py` **311/311**（pad_edge_diag/pad_cval_diag 已更新为测试新 fail-closed：N/C pad≠0 拒绝）。
- `tools/test_xmnpu_ir.py` **36/36**。
- `tools/test_xmnpu_onnx_conv.py --local-only` **9/9**。
- `tools/test_xmnpu_p1_lowering_extra.py` **65/0**。
- `tools/test_xmnpu_onnx_pad1d.py` **65/0**（最大误差 0.011920，rank-3 NCL 不受影响）。
- `py_compile` 新测试 OK。

复现：
```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/qwen_pad_rank4"
tools/mlvenv/bin/python tools/test_xmnpu_onnx_pad_rank4_modes.py
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
tools/mlvenv/bin/python tools/test_xmnpu_ir.py
tools/mlvenv/bin/python tools/test_xmnpu_onnx_conv.py --local-only
tools/mlvenv/bin/python tools/test_xmnpu_p1_lowering_extra.py
tools/mlvenv/bin/python tools/test_xmnpu_onnx_pad1d.py
```

## 4. 限制 / 未做

- **无设备验证**：仅主机 lowering/interpret，未真机。
- **constant_value 属性**：ONNX opset13–17 不接受该属性；非零 constant 须用 cv 输入或 legacy `value` 属性，且需跳过 onnx.checker。若上游模型用 `constant_value` 属性，importer 会拒绝（既有前端行为，未改）。
- **rank-3 NCL edge/nonzero**：本分支未实现（属 R106，独立合入），rank-3 路径保持 74ab676 基线行为。
- **N/C pad≠0 的 edge/非零 constant**：按任务要求 fail-closed，未扩展。
- 无新 kernel/ELF/ABI；`pad_edge_f16` 为主机 interpret 原语（`tools/xmnpu_ops.py`），不进入设备 ELF。
## 5. R107 集成记录（flash/integrate-r107，2026-12-28；仅主机/离线）

- 源提交 `5cf5bbb`（分支 `qwen/pad-rank4`，基于 `74ab676` = Round 105 校准提交，未含 R106 同步）cherry-pick 到 `e2df43f`（Round 106 同步）之上为 `0574cfc`，无冲突；保留 R106 rank-3 NCL edge/nonzero 全部行为；`LOWERING_OPS` 49、IR registry 87 不变；无新 ELF/kernel/runtime/plan ABI 或 guard/preflight/阈值/默认行为改动。
- Round107 测试适配 `216e5f3`：`tools/test_xmnpu_onnx_pad1d_modes.py` 旧 rank-4 edge/nonzero 整体拒绝负例改为 rank-4 N pad（edge）与 C pad（nonzero）两类 fail-closed `E_LOWERING` 负例并修正输出 shape；`pad1d_modes` 120/120、`pad_rank4_modes` 49/49 保持全绿。
- 说明：本笔记 §1 中「rank-3 NCL 现有路径（R106 将合入 edge/nonzero）未在本分支重复实现/改动」为 Q14 分支当时状态；R107 集成基线 `e2df43f` 已含 R106 rank-3 NCL edge/nonzero，二者在 R107 并存。
- 回归：36 测试脚本 + `py_compile` + QA 26/26 全 RC=0（TMPDIR `.tmp_flash_r107`，日志 `.tmp_flash_r107/logs`）；仅主机/离线，未真机验证，不得写 device proven；SDK 镜像见 `notes/xmnpu-p3-sdk-sync-20261228-r107.md`。
