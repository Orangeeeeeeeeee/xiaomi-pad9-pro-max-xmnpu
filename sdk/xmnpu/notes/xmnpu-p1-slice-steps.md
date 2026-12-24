# P1 Slice 非通道轴正步长支持（Round 36，仅主机）

- 时间：2026-12-25 04:37–04:56（Asia/Shanghai）
- 基线：`780c8ea`（Round 35，工作树干净）；本轮改动见提交。
- 性质：**仅主机/离线**；未触设备、ADB、guard/preflight 规则或 waiver；未新增 ELF/plan、无新内核；未新增依赖。
  free-beam 只做只读复核（未使用 iceman）。
- 触发：P1 布局覆盖继续向一般 Slice 扩展；此前 `_lower_slice` 只支持单轴 step=1，
  正步长 slice 明确拒绝。

## 1. 结论

`tools/xmnpu_lowering.py::_lower_slice` 新增 **单轴正步长**（step>1）Slice lowering：

- **rank-4 NCHW**（物理 `[N,H,W,Cp]`）：支持 N（axis=0）、H（axis=2）、W（axis=3）；
- **rank-3 NLC**（物理 `[N,L,Cp]`）：支持 N（axis=0）、L（axis=1）；
- **rank-2 NC**（物理 `[N,Cp]`）：支持 N（axis=0）；
- 通道轴（rank-4/3/2 的 C 轴）step 必须为 1（step=1 的通道 slice 行为不变）；
- 负步长、多轴 Slice、NHWC 逻辑视图、空结果、输出 shape 不符仍明确 `E_LOWERING` /
  `E_SHAPE_INFER` 拒绝；新增正步长输出的长度按 `ceil((end-start)/step)` 校验；
- 新生成的正步长 copy2d 调用数须 ≤ **4096**（`_MAX_STRIDED_SLICE_COPIES`，fail-closed），
  避免 `N*length` 级节点爆炸；行步长/行数上限检查沿用既有 65535 约束；`Cp > 65535`
  仍由循环前/全局布局检查拒绝（既有 TMA row-stride 限制）。

测试：`tools/test_xmnpu_lowering.py` 基线 196 → 核心 212 → 加 copy2d 调用上限检查后
**218/218 passed**。主机全量回归全绿（§5）。free-beam 只读复核核心改动 **PASS**
（复核时点 212/212、独立探针 51/51；无阻断 bug；未使用 iceman）。

## 2. 语义与索引

ONNX Slice 的正步长结果为 `x[..., start:end:step]`，start/end 为负时先按维度归一化，
再夹到 `[0,dim]`；输出长度为 `max(0, ceil((end-start)/step))`。lowering 接收的是已导入的
逻辑 NCHW/NLC/NC shape 与单元素 starts/ends/axes/steps。新实现复用 `_copy2d` 逐输出行/列搬运：

| 输入秩 / 轴 | 输出逻辑形状 | 每个 copy2d 的几何 | 调用次数 | 额外限制 |
|---|---|---|---|---|
| rank-4 N（axis=0） | `(N',C,H,W)` | `rows=H*W, copy=Cp, src_row=dst_row=Cp`；`src_off=src_n*H*W*Cp`，`dst_off=i*H*W*Cp` | `length` | `H*W≤65535`、`length≤4096` |
| rank-4 H（axis=2） | `(N,C,H',W)` | `rows=W, copy=Cp, src_row=dst_row=Cp`；按 `(n,i)` 取 `src_h=st+i*step` | `N*length` | `W≤65535`、`N*length≤4096` |
| rank-4 W（axis=3） | `(N,C,H,W')` | `rows=H, copy=Cp, src_row=W*Cp, dst_row=length*Cp`；按 `(n,i)` 取 `src_w=st+i*step` | `N*length` | `W*Cp≤65535`、`length*Cp≤65535`、`N*length≤4096` |
| rank-3 N（axis=0） | `(N',L,C)` | `rows=L, copy=Cp, src_row=dst_row=Cp`；`src_off=src_n*L*Cp`，`dst_off=i*L*Cp` | `length` | `L≤65535`、`length≤4096` |
| rank-3 L（axis=1） | `(N,L',C)` | `rows=1, copy=Cp, src_row=dst_row=Cp`；按 `(n,i)` 取 `src_l=st+i*step` | `N*length` | `N*length≤4096` |
| rank-2 N（axis=0） | `(N',C)` | `rows=1, copy=Cp, src_row=dst_row=Cp`；按 `i` 取 `src_n=st+i*step` | `length` | `length≤4096` |

- 每个 copy2d 都保持本行/批的整个物理通道宽度 `Cp`，padding 列随数据搬运，不改变通道布局；
  `out_shape[axis]` 必须等于归一化后的 `length`，否则 `E_SHAPE_INFER`；其它轴形状由
  importer/graph 校验（见 §6 残余风险）。
- **明确拒绝**：`step < 1`（含 0，先由 importer 捕获，直接 IR 调用时由 lowering 捕获）、
  通道轴 `step > 1`、多轴（importer 限制）、NHWC 逻辑视图、rank 不是 2/3/4、以及
  `step>1` 且生成调用数超 4096。既有 step=1 单轴分支（含 Round 33 修复的 W 轴
  `copy=length*Cp`）保持原语义。
- `copy2d` 的行数/行步长/宽度由 `_copy2d` 与 `xmnpu_ops.copy2d` 的下层约束兜底；
  调用数上限统计的是显式生成的 copy2d 次数，不包含单个 copy2d 内部按行带/512 元素段的展开。

## 3. 实现

只改 `tools/xmnpu_lowering.py` 与 `tools/test_xmnpu_lowering.py`：

- `tools/xmnpu_lowering.py`：
  - 模块常量 `_MAX_STRIDED_SLICE_COPIES = 4096`（line 122）；
    `LOWERING_OPS["Slice"]` 策略说明同步（line 153，含 cap 描述）；
  - `_lower_slice`（line 2383 起）：
    - 保留 axis 归一化、负 start/end 归一化与夹取、空 slice / 多轴 / shape 检查；
    - 将长度改为 `ceil((en-st)/step)`（`step>1`）并在写输出前校验 `out_shape[axis]`；
    - `step>1` 前检查正步长与通道轴：`step<1` 抛 `E_LOWERING`（"only positive steps ..."），
      rank-4 axis=1、rank-3 axis=2、rank-2 axis=1 且 `step>1` 抛 `E_LOWERING`（"channel axis"）；
    - 在上述 N/H/W/L/N 各分支加入 strided copy2d 循环与 `N*length`/`length` ≤ 4096 的
      fail-closed 检查（错误含 `copy2d nodes` 与 `cap` 关键词）；
    - 各分支继续写入 `self.ready[out]` 的 NHWC 布局/逻辑 shape 元数据，并递增 `slice_ops`。
- `tools/test_xmnpu_lowering.py`：
  - 在 Slice step=1 测试之后新增正步长用例（rank-4 `(3,3,5,6)` 的 N/H/W step=2 与
    负 start `-4:-1:2`；rank-3 `(2,5,3)` 的 N/L；rank-2 `(5,3)` 的 N；每例 accuracy +
    `slice_ops` 2 个 check，共 14 checks）；
  - 新增通道轴 step=2 与负 step 的拒绝诊断 2 checks；
  - 新增 6 个 4096 调用上限拒绝用例（rank-4 N/H/W、rank-3 N/L、rank-2 N，共 6 checks），
    覆盖所有已实现正步长分支；
  - 总计 196→212→**218/218 passed**。
- 未改 importer/passes/guard/preflight/图编译器/内核/runner；无新 plan/ELF；未触设备。

## 4. 测试与复核

### 4.1 本机测试

- `tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py`：OK。
- `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py`：**218 passed, 0 failed**。
- 随机差分脚本（仅临时代码，未入库）：rank-4/3/2、N/H/W/L/N 轴、step 2/3、负 start、
  C=17（Cp=32）、非方 H/W 共 32 例，先对输入做 f16 舍入后与 NumPy Slice 参考对比
  **32/32 逐位一致（max diff = 0）**、`slice_ops=1`；初始未舍入 f32 参考的差值约
  5e-4–9e-4 仅为 f16 输入表示误差，不是索引错误。
- 复核前首轮全量日志 `/tmp/round36_regress.log`（lowering 212，EXIT=0）；
  加 cap 后的正式回归见 §5 的 `/tmp/round36_regress2.log`。

### 4.2 free-beam 只读复核

- 任务：Timeline `p1-slice-steps-review`；独立报告 `/tmp/free_eval/beam_r36/review.md`、
  探针 `/tmp/free_eval/beam_r36/probe.py`；未修改仓库。
- 结论：**PASS，无阻断 bug**；复核时点本机 lowering 212/212，独立探针 **51/51**
  （rank-4 axes 0/2/3、rank-3 axes 0/1、rank-2 axis 0、steps 2/3/10、负 start/end、
  C=17 非方 H/W、exact f16、通道轴/负步长/多轴/空切片诊断）；确认 length 公式、
  copy2d rows/copy/src_row/dst_row/src_off/dst_off 以及通道 padding 正确。
- 复核残余风险（Review 记录，未阻断）：
  1. strided H/W/L 每个选中索引生成一个 copy2d（如 W 为 `N*length`），高维输入可能产生大量节点，
     原实现无聚合上限；**本条由 lead 在复核后按 review 建议补了 4096 显式调用上限与
     6 个拒绝测试**（见 §3；该追加改动不在 212/212 复核时点内，此后由本机测试和 §5 全量回归验证）；
  2. 输出 shape 只校验被切轴长度，其余维度依赖 importer/graph 校验；
  3. 经 ONNX 导入的空切片在 importer 被拒（`E_SHAPE_INFER`），直接 IR 调用在 lowering 被拒；
  4. `C` 接近 65535 时 `Cp` 可能触发既有 TMA u16 row-stride 上限（本轮未改变该既有约束）。
- 未使用 iceman（按用户口径）。

## 5. 全量主机回归

命令与顺序（无设备/ADB）：`test_xmnpu_ir.py` → `test_xmnpu_lowering.py` →
`test_xmnpu_passes.py` → `test_xmnpu_compile.py` → `test_xmnpu_guard.py` →
`test_xmnpu_preflight.py` → `test_xmnpu_robustness.py` → `artifacts/xmnpu/qa/run_local_tests.py`；
日志 `/tmp/round36_regress2.log`，**EXIT=0**：

| 套件 | 结果 | 证据 |
|---|---|---|
| IR | 35/35（5.90 s） | `/tmp/round36_regress2.log:40` |
| lowering | **218/218** | `/tmp/round36_regress2.log:271` |
| passes | 29/29（26.25 s） | `/tmp/round36_regress2.log:320` |
| compile | 32/32 | `/tmp/round36_regress2.log:358` |
| guard | 209/209（7.827 s） | `/tmp/round36_regress2.log:661` |
| preflight | 65/65（2.913 s） | `/tmp/round36_regress2.log:749` |
| robustness | 40/40（`--no-write` 语义通过；测试默认会临时写报告） | `/tmp/round36_regress2.log:794` |
| QA | 26/26（34.3 s） | `/tmp/round36_regress2.log:823` |

- `tools/test_xmnpu_robustness.py` 的默认运行会写 `models/reports/p4_robustness.json`；
  本轮回归后已 `git checkout -- models/reports/p4_robustness.json` 恢复，未纳入提交。
- 本轮**未运行设备任务**：无 ADB、无真机、无新 ELF/plan、未改 guard/preflight 规则或 waiver；
  未改变 P2/P3 已冻结项。

## 6. 限制与后续

- 仅支持单轴正步长；不支持负步长、多轴组合、任意 rank/NHWC 逻辑视图、通道轴 step>1。
- 每个选中索引生成 copy2d（H/W/L 为 `N*length` 次），显式调用上限 4096；单次 copy2d
  内部的 row-band/512 元素展开不计入该上限，大行仍受既有 65535/内核限制。
- 输出 shape 仅显式校验被切轴；其余轴由 importer/graph verify 保证；直接 IR 调用者需
  自行保证完整 shape 一致。
- 仅主机/离线验证，未上真机；无新内核，Slice step>1 的设备正确性仍待后续冻结用例。
- 复核后的 4096 cap 为本轮新增自测（6 个拒绝用例 + 全量回归），未再要求第二轮独立复核；
  后续若把该路径用于真机，建议把 cap 与边界样本一并纳入冻结 guard/runner 证据。
