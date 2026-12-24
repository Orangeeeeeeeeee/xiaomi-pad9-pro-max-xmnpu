# P1 Reduce rank-3 NLC 轴 1 支持（Round 34，仅主机）

- 时间：2026-12-25 03:58–04:07（Asia/Shanghai）
- 基线：`01c591a`（Round 33，工作树干净）；`HEAD` 现为本轮改动（提交见文末）。
- 性质：**仅主机/离线**；未触设备、ADB、guard/preflight 规则或 waiver；未新增依赖；
  free-beam 只做只读复核。

## 1. 结论

在现有 P1 `ReduceMean/Sum/Max/Min/Prod` lowering 上补齐 **rank-3 NLC** 输入的
**序列轴（axis 1 / -2）** 归约：

- 输入逻辑 shape `(N, L, C)`（NLC；rank-3 物理布局与 P1 Softmax rank-3 输出一致），
  `axes={1}` 或 `{-2}`，`keepdims=1` 输出 `(N, 1, C)`（ready rank 3，`L=1`），
  `keepdims=0` 输出 `(N, C)`（ready rank 2 NC，与 P1 NC 约定一致）；
- 复用现有 `xmnpu_ops.reduce` 内核：`outer=N`、`D=L`、`inner=Cp`（`Cp=align16(C)`）；
  f16 物理缓冲，数值等级/容差与既有 rank-4 路径一致；
- rank-4 NCHW 既有支持集合与语义保持不变；rank-3 其它 axes、rank-2 输入、
  NHWC 逻辑视图、空 axes 非 noop 的全轴归约仍明确拒绝；
- 顺带修复：`axes=[]` 且 `noop_with_empty_axes=0` 时旧实现把全轴集合写死为
  `set(range(4))`（rank-3 会引入不存在的轴 3），现改为 `set(range(rank))`；
  `noop_with_empty_axes=1` 的身份视图语义不变。

`tools/test_xmnpu_lowering.py` 172→**179/179**（新增 7 个 check）；全量主机回归全绿
（见 §5）。free-beam 独立复核 PASS（见 §6）。

## 2. 语义与物理布局

- ONNX Reduce 系列对 rank-3 输入 `(N,L,C)`、`axes=[1]`（或 `[-2]`）的语义是按每个
  `(n,c)` 对 L 个元素归约；`keepdims=1` 保留维度为 `(N,1,C)`，`keepdims=0` 为 `(N,C)`。
- P1 内部 NLC 物理缓冲为 `[N, L, Cp]`（每行 `Cp` 个 f16 元素，末尾 `Cp-C` 为 padding）。
  归约按行带：每个 `(n, l)` 是连续的 `Cp` 元素，`xmnpu_ops.reduce(outer=N, D=L, inner=Cp)`；
  所有 `(n,c)` 独立归约，padding 通道随之被计算但不进入输出逻辑 shape。
- `reduce` 的 rank-3 `keepdims=1` ready 元数据：
  `{"rank":3, "N":N, "L":1, "H":1, "W":1, "C":C, "Cp":Cp}`；
  `keepdims=0`：
  `{"rank":2, "N":N, "H":1, "W":1, "C":C, "Cp":Cp}`。
  输出 shape 与元数据均与既有 `_lower_softmax` 的 rank-3 NLC 约定兼容
  （Softmax axis=2 → ReduceSum axis=1 链式已实测，见 §4/§6）。
- 保留既有 rank-4 路径公式：
  - axes `{2,3}`：`outer=N, D=H*W, inner=Cp`，keepdims 0/1（输出 `(N,C)` 或 `(N,C,1,1)`）；
  - axes `{2}` / `{3}` 且 keepdims=1：`outer=N,D=H,inner=W*Cp` /
    `outer=N*H,D=W,inner=Cp`；单轴 keepdims=0 仍拒绝（输出会变成 rank-3 但不是 NLC 约定）。

## 3. 实现

仅改 `tools/xmnpu_lowering.py` 与 `tools/test_xmnpu_lowering.py`：

- `_lower_reduce`（约 line 1873）：
  - 允许输入 rank 3 或 4；其它 rank 直接 `E_LOWERING`（诊断文案：
    `only rank-4 NCHW / rank-3 NLC input reduce supported`）；
  - rank-3 解析 `N,L,C`；检查 `L>0`、`C>0` 等；
  - axes 归一化按实际 rank 取模（`-rank <= a < rank`，负轴 `a+rank`），越界 `E_ATTR_VALUE`；
  - `axes=[]` 且 `noop_with_empty_axes=0` 时全轴集合改为 `range(rank)`；
  - rank-4 分支保持原有支持矩阵与错误文案；rank-3 分支要求 `na == {1}`，
    否则报明确 `E_LOWERING`；
  - 输出 shape 用 `(N,1,C)`（keep）或 `(N,C)`（不 keep）校验，不匹配 `E_SHAPE_INFER`；
  - 输入 ready 校验 `rank==3`、`L`、`N`、`C`、`Cp`；之后沿用现有
    `inner > MAX_DIM` 与 `out_buf` 检查及 `xops.reduce(... dtype="f16")`。
- `LOWERING_OPS` 的 5 个 Reduce 条目策略文本、unsupported hint 与模块 docstring 同步；
- 未改 parser/importer/passes/guard/preflight/graph compiler/内核/runner；无新 ELF/plan。

## 4. 测试

`tools/test_xmnpu_lowering.py` 在 rank-4 ReduceProd 用例之后新增 rank-3 段落
（约 lines 1076–1135），共 **7** 个 check：

1. `reduce_sum_nlc_axis1_accuracy` / `reduce_sum_nlc_axis1_stats`：
   `ReduceSum` axes input `[1]`、keepdims=1，`(2,5,3)` NLC；误差门限 `2e-2`、`reduce_ops=1`；
2. `reduce_mean_nlc_axis1_nokeep_accuracy` / `reduce_mean_nlc_axis1_nokeep_stats`：
   `ReduceMean` attr `axes=[-2]`、keepdims=0，输出 `(2,3)` rank-2；
3. `reduce_sum_nlc_noop_identity`：`axes=[]` + `noop_with_empty_axes=1`，输出与输入一致，
   `reduce_noop=1`、`reduce_ops=0`；
4. `reduce_nlc_empty_axes_diag`：`ReduceSum` 空 axes、noop=0 → `E_LOWERING`（全轴归约拒绝）；
5. `reduce_nlc_axis0_diag`：rank-3 `ReduceMax` axis=0 → `E_LOWERING`（明确说明 rank-3 仅 axis 1）。

全量 lowering：**179 passed, 0 failed**。lead 另外用临时脚本（未入库）自检：
rank-3 `ReduceMax/Min/Prod` + `ReduceSum`（C=5、keepdims 0/1、N=2）与 NumPy 参考误差
4.1e-4–7.3e-3；rank-3 Softmax(axis=2) → ReduceSum(axis=1) keepdims 0/1 误差约 6.6e-4；
rank-3 multi-axis/axis0/空 axes/rank-2 输入均按预期拒绝。

## 5. 回归（仅主机/离线）

时间 2026-12-25 04:02–04:04，日志 `/tmp/round34_regress.log`，EXIT=0：

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_ir.py` | 35/35 PASS（5.88 s） |
| `tools/test_xmnpu_lowering.py` | **179/179 PASS** |
| `tools/test_xmnpu_passes.py` | 29/29 PASS（27.34 s） |
| `tools/test_xmnpu_compile.py` | 32/32 PASS |
| `tools/test_xmnpu_guard.py` | 209/209 PASS（7.787 s） |
| `tools/test_xmnpu_preflight.py` | 65/65 PASS（3.044 s） |
| `tools/test_xmnpu_robustness.py --no-write` | 40/40 PASS（未写报告 JSON） |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS（36.6 s） |

未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver；
仅主机/离线证据，**未真机验证**。

## 6. 独立复核（free-beam，只读）

- 任务：Timeline `p1-reduce-nlc-review`（tree `tree-0660ddd2eb4d0074`）；工作目录
  `/tmp/free_eval/beam_r34/`，报告 `review.md`，探针 `probe.py`；未改仓库文件。
- 结论：**PASS**，未发现阻断性 bug；rank-3 axis 1/-2、keepdims 0/1、ready 元数据、
  empty/omitted axes、noop identity、OOB、rank-4 兼容性、Softmax rank-3 →
  ReduceSum 链均核对通过。
- 证据：`tools/test_xmnpu_lowering.py` **179/179**（6.304 s）；独立探针 **22/22**
  （Max/Min/Prod rank-3 axis 1/-2、keepdims 0/1、C=5、N=2，maxabs ≤ 0.0015；
  Softmax→ReduceSum maxabs ≤ 0.0006；含诊断负例）。
- 残余风险（非阻断）：
  - lowering 未显式校验 `keepdims`/`noop_with_empty_axes` 布尔取值和重复 axes，依赖
    importer 校验（importer 已有 keepdims 解析与 duplicate axes `E_ATTR_VALUE` 拒绝）；
  - 只对 `inner`/`Cp` 比对 `MAX_DIM`，`outer`/`D` 上限依赖 reduce 内核；
  - rank-3 `keepdims=0` 有意输出 rank-2 NC，下游如需 rank-3 需显式 reshape；
  - `axes=[]` 且 noop=0 现按全轴归约 fail-closed 拒绝（符合预期）。
- 按用户指示未使用 iceman。

## 7. 限制与后续

- 新增仅 rank-3 NLC **axis 1（-2）**、keepdims 0/1；rank-3 其它 axes、全轴、
  rank-4 batch/channel、rank-2 输入、NHWC 逻辑视图、rank-4 单轴 keepdims=0 仍拒绝。
- 输出 rank-3 NLC（keepdims=1）和 rank-2 NC（keepdims=0）均为物理 `Cp` 对齐布局；
  未扩展 rank-3 Softmax 其它轴、LayerNorm/BN 或 rank-3 通用 Conv。
- 未真机验证；未新增冻结 plan/ELF；设备状态与红线不变。
- 后续继续 P1 量化/Shape 覆盖、P2 计数循环/TMA/生成内核、P3 runner/融合/内存、
  P4 模型/CI/文档。

## 8. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_lowering.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_ir.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_passes.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_compile.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_guard.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_preflight.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_robustness.py --no-write
PYTHONDONTWRITEBYTECODE=1 $PY artifacts/xmnpu/qa/run_local_tests.py
```

以后补提交信息见 `sdk/xmnpu/CHANGELOG.md` 与同步记录。
