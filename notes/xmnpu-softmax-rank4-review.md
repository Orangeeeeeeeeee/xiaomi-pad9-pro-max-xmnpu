# P1 Softmax rank-4 axis=1 主机 lowering 独立复核（Team task-28）

- 日期：2026-12-24
- 复核者：kc-ir（独立只读；唯一写入本笔记）
- Timeline：`tree=tree-0660ddd2eb4d0074`；Team task `task-28`（rev1→2 claim→complete）
- 基线 HEAD：`a6b039f`（工作区含 lead 未提交的 2 个文件改动）
- 范围：仅主机/离线。未改工具/测试/其它笔记，未触设备/ADB，未 commit，未改 guard/ELF/冻结 plan。

## 结论

**主功能 PASS（NCHW 语义、metadata、测试均通过）；但发现 1 个 MEDIUM 边界缺口：`_lower_softmax` 未拒绝
`ready` 中带 `nhwc=True` 的逻辑输入，特定立方维度+NHWC 启发式输入会静默算错（见下）。建议合并前补一行
`nhwc` guard + 1 个负例；若只按“NCHW 逻辑输入”声明合并，则应把该边界列为已知限制。**
另有 3 个 LOW（测试缺口/既有 harness 不支持 rank3/既有 host padding 警告），不阻断 NCHW 主路径。

## 复核对象（工作区未提交）

| 文件 | sha256 | 说明 |
|---|---|---|
| `tools/xmnpu_lowering.py` | `fbf51177e5f6586702ec4cd265a2ed5470684cf017cdd31584c423f06e7abdfa` | `LOWERING_OPS["Softmax"]` 策略文案 L135；`_lower_softmax` L1626；rank-4 分支 L1646-1658（`axis!=1` → `E_LOWERING` + hint）；`rows=N*H*W, cols=C, cp=_align(C)`；`rows>60000` 拒绝；`softmax_f16` 调用；`rr` metadata L1666-1673（`N=out_shape[0]`、rank-4 设 `H/W`）；rank-3 `L=out_shape[1]` |
| `tools/test_xmnpu_lowering.py` | `abbcca4996c68dffa10a7a54f7b9f1648e1ea00bea17f496517a9841356bb56e` | L673-708：新增 `softmax4` [2,7,3,4] axis=1 精度/形状/stats；`softmax4_negaxis` [1,5,2,2] axis=-3；`softmax4_axis3` 拒绝检查（+4 check） |

- 工作区 diff 快照：`/tmp/kc_sm4_review/reviewed.diff` sha256 `770644f8ae3a4632d1418027a057ad4741d852e68ac49ebf2c2fda4693b5025b`。
- 仅以上 2 个文件被修改（`git status --short` 确认）；本复核未触及它们。

## 实现/语义核对

1. **物理 NLC 与逻辑 shape**：P1 统一把 rank-4 逻辑 NCHW `[N,C,H,W]` 物化为 NHWC `[N,H,W,Cp]`
   （`_align(C)=ceil16(C)`，`softmax_f16` 既有扩展从 `[R,Cp]` 行读取有效 `C` 列并清零 padding）。
   rank-4 分支取 `rows=N*H*W`、`cols=C`、`cp=_align(C)`，每像素对通道 C 归一化，与 ONNX opset13+
   `Softmax(axis=1)` 语义一致（NaN/超大值由既有 f32 max-shift+exp 处理）。`rows>60000` 在 lowering 层先于
   `softmax_f16` 的内置限制拒绝；`cp/cols` 上限仍由 `xmnpu_ops._expand_softmax` 在编译期检查（与 rank2/3 相同）。
2. **ready metadata**：`_operand_ready_same` 校验 `r.rank==4`、`(r.N,r.H,r.W,r.Cp)==(N,H,W,Cp)` 且
   `in_shape==out_shape`；输出 `rr` 显式写 `N/H/W/C/Cp/logical_shape`（不再沿用旧代码的 `H=W=1`），
   下游 Conv/ReduceMean 探测通过（独立 Probe 见下）。`N`/`L` 改动对 rank2/rank3 值与旧 `r["N"]/r["L"]`
   等价（`_operand_ready_same` 已保证 input/output shape 相同）。
3. **诊断**：rank-4 非通道轴（0/2/3、-1）均受控 `E_LOWERING`（“supports channel axis=1 only”）；
   rank-2/3 原诊断未变；rank-4 其他 rank 诊断文案更新为 channel axis 说明；无裸 traceback。
4. **回归与兼容**：rank2 last-axis 数值回归；rank3 last-axis 经手工 NLC pack 数值回归（见下）；
   下游 `Softmax→ReduceMean`、`Softmax→Conv1x1` 数值通过；无新 ELF/guard 项；`test_xmnpu_guard.py`
   209/209 PASS，说明静态守卫未回归。

## 独立命令与结果

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py   # rc=0
tools/mlvenv/bin/python tools/test_xmnpu_lowering.py        # SUMMARY 121 passed, 0 failed
tools/mlvenv/bin/python tools/test_xmnpu_ir.py              # 34/34 passed in 5.69s
tools/mlvenv/bin/python tools/test_xmnpu_guard.py           # 209 passed -> PASS
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py       # 65 OK
tools/mlvenv/bin/python /tmp/kc_sm4_review/probe_softmax4.py     # 17/17 PASS
tools/mlvenv/bin/python /tmp/kc_sm4_review/probe_nhwc_edge.py    # 复现 MEDIUM 边界
```

- 日志 sha256：lowering `4d451c0b504b197fed55cb25629e018df9b4427d59b8fc4da66728f29b8d8f4b`；
  ir `7de47a36ce36c7c6d50b5e55ea923c4fd81e8682d234b5916e4b0b8acc4aa207`；
  guard `1e5ac43ca134b698e522acf879699b08d70a954147787a2d1cb325039ec8d397`；
  preflight `51505bf43e4f5d106f0de5894805b7e9060a67c4fb61e0d8a60748b7e66eb52b`。
- 独立 Probe 脚本 `/tmp/kc_sm4_review/probe_softmax4.py` sha256
  `4b4a56034735af3471f5ef130b00f35bbf3c6923f545e739e4a394b4d289ce90`；日志 sha256
  `e8629dd856ff537bf554be8ccd9fec921f880d59b8e47e1734e71dcdbd7c4ae9`。

### Probe 矩阵（固定 `rng=20261224`；vs numpy f64 参考；max_abs 阈值 2e-2）

| 用例 | 形状 / axis | 结果 | max_abs |
|---|---|---|---|
| r4 C=7 non-aligned | [2,7,3,4] / 1 | PASS shape 正确，softmax_ops=1 | 3.42e-4 |
| r4 C=1 | [1,1,2,2] / -3 | PASS 全 1.0 | 0 |
| r4 C=17 → cp=32 | [1,17,2,3] / 1，值×4 | PASS | 1.34e-3 |
| r4 C=16 aligned | [3,16,1,1] / 1 | PASS | 1.79e-4 |
| r4 axis=-3 C=5 | [1,5,2,2] / -3 | PASS | 2.01e-4 |
| Softmax→ReduceMean | [2,7,3,4] → [2,7,1,1] | PASS（用 H/W/N metadata） | 7.69e-5 |
| Softmax→Conv1x1 | [1,7,3,4] → [1,4,3,4] | PASS（用 C/Cp metadata） | 4.45e-4 |
| rank2 回归 | [2,8] / 1 | PASS softmax_ops=1 | 2.11e-4 |
| rank3 回归 | [2,3,5] / 2（手工 NLC pack） | PASS softmax_ops=1 | 1.47e-4 |
| rank3 axis=1 | [2,3,5] / 1 | PASS 受控 `E_LOWERING` | — |
| rank4 axis 0/2/3/-1 | cube 样例 | PASS 受控 `E_LOWERING` | — |
| rows=60000 | [1,3,200,300] / 1 | probe supported=True | — |
| rows=60200 | [1,3,200,301] / 1 | probe 拒绝 `E_LOWERING`（exceeds kernel row limit 60000） | — |
| metadata | [2,7,3,4] | `rank=4,N=2,H=3,W=4,C=7,Cp=16,logical_shape=(2,7,3,4)` | — |

## 发现（按严重度）

### MEDIUM（建议合并前修）：NHWC 逻辑输入（ready["nhwc"]）未被 rank-4 Softmax 拒绝

- 位置：`tools/xmnpu_lowering.py:1646-1664`。`_lower_softmax` 复用 `_operand_ready_same` 后直接使用
  `r["buf"]`，未像 `_lower_reduce`（L1748）与 InstanceNorm（L1840）那样检查 `r.get("nhwc")`。
- 可复现（合法 ONNX）：输入声明 `[1,8,8,8]`，图中存在 `Transpose x→t perm=[0,3,1,2]`（触发 P1
  `nhwc_input` 启发式，使 `x` 的 ready 带 `nhwc=True`），同时 `Softmax(x, axis=1)` 作为输出。
  因维度为立方（H=W=C，且 `Cp` 两边相同），`_operand_ready_same` 的 `(N,H,W,Cp)` 比较通过；
  NCHW 解释把 axis=1（ONNX NHWC 语义下是 H）当成 C 归一化，且输出 ready 丢 `nhwc`，host 又按 NCHW
  解包，结果静默错误。
- 证据（`/tmp/kc_sm4_review/probe_nhwc_edge.py` sha256
  `5043c83b8e3e63d987fc612f811a6582cf39b28f104ca57d1109dc183b7b2d89`；日志
  `/tmp/kc_sm4_review/probe_nhwc_edge.log` sha256
  `a2e44c24b547f3a227c651e430918ceac243f0b894c67423d41184f8e2b8b99f`）：
  `probe_supported True`；`io_in_layout NHWC io_out_layout NCHW`；
  物理输出 vs ONNX axis=1 参考 max_abs = **0.26595**（错误）；vs axis=3 实现 = 2.96e-4（说明实际是按 C 归一化）；
  host 输出直接对比 axis1=0.61813 / axis3=0.52869（layout 也错）。
- 影响边界：仅当 input 被启发式标成 NHWC、Softmax axis=1 且 H=W=C（立方）时静默错误；非立方会因
  `_operand_ready_same` 的 shape mismatch 报 `E_LOWERING`。常规 NCHW 输入与该 diff 新增测试不受影响。
- 建议修法：`_lower_softmax` 得到 `r` 后加
  `if r.get("nhwc"): raise _err("E_LOWERING", "Softmax ...: NHWC logical input unsupported", ...)`；
  或在 rank-4 分支按 `r["nhwc"]` 显式做 NHWC→NCHW/轴映射；并加一个带 NHWC 启发式输入的负例测试。

### LOW

- **LOW-1（测试缺口）**：diff 的测试覆盖 C=7/C=5/non-aligned、axis=-3、axis=3 拒绝与下游统计，
  但未在仓库测试里固定 `rows > 60000`（rank-4）与 C>MAX_DIM（`cp>65535`）边界；本次独立 probe 已确认
  rows=60000/60200 行为正确。属于覆盖率建议，不是实现错误。
- **LOW-2（既有 harness 限制，非本 diff）**：标准 `run_lowered` 的 `pack_input/unpack_output` 不支持
  rank3（L4049/L4071 `unsupported rank`），因此 rank3 无法走默认 helper；本次用同语义的手工 `[N,L,Cp]`
  NLC pack 实测 rank3 last-axis 数值通过（max_abs 1.47e-4），且代码检查显示 rank3 的 `N/L` metadata
  与新写法等价。无需本 diff 修。
- **LOW-3（既有 host 仿真噪声）**：probe 与既有测试日志出现
  `tools/xmnpu_graph_compiler.py:1295`（overflow/invalid in multiply/subtract）与
  `tools/xmnpu_dense.py:130`（f32→f16 cast overflow）警告，来自 host interpret 对 dense 512 padding
  的 `0x55` 读取（既有路径）；所有数值比较通过，不影响本 diff 结论。
- **LOW-4（设计边界）**：rank-4 默认 `axis=-1` 解析为 3 后被拒绝（按非通道轴），只支持 axis=1/-3；
  这是本任务“非通道轴 E_LOWERING”约定；若未来需要对 H/W 轴 softmax，应按 typo hint 显式转置或扩展。

## 局限

- 仅主机/离线 lowering 与 `GC.interpret`；未验证设备执行、guard 的新 plan、性能。未新增 ELF/guard 条目。
- 结论基于当前未提交工作区（HEAD `a6b039f` + 上述 diff）。若 lead 后续修改同一函数，需重新复核 MEDIUM 修复。
- 测试用固定随机种子；`test_xmnpu_lowering.py` 新增 4 个 check（121 vs 旧 117）与 diff 一致。

---

## Delta 复核（Team task-29，2026-12-24 17:45 CST）：NHWC-flag guard 修复

- 复核范围：lead 在 task-28 MEDIUM 后追加的未提交 delta（仅 `tools/xmnpu_lowering.py`、
  `tools/test_xmnpu_lowering.py`），只读、未改工具/测试/其它文件、未触设备。
- 当前工作区文件 sha256（delta 后）：
  - `tools/xmnpu_lowering.py`：`fb2bcd7ecaec5090d12c6f235c9db49af60442d68d7a5ca625a1b77206a12cab`
  - `tools/test_xmnpu_lowering.py`：`f3f31bf01b939dff5fa26c7a3fa065384794acfcb12a6bb1f15fb265ade91ee3`
- 本 delta 的两文件 diff sha256（`git diff -- tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py | sha256sum`）：
  `ce3f189deab800df8a0747dffde53ef2873719bfb7007a0f0f49c51365a07557`。
  diff stat：`2 files changed, 70 insertions(+), 4 deletions(-)`（相对基线 HEAD `a6b039f`）。

### 修复内容

- `tools/xmnpu_lowering.py:1663-1667`（`_lower_softmax`）：在
  `r = self._operand_ready_same(node, node.inputs[0], out_shape, cp)` 之后增加
  `if r.get("nhwc"): raise _err("E_LOWERING", "Softmax %r: NHWC logical input view is not supported for rank-%d", ...,
  hint="transpose the NHWC-flagged tensor to NCHW logical order before Softmax")`。
- `tools/test_xmnpu_lowering.py:704-720`：新增 `softmax_r4_nhwc_flag_rejected` 负例
  （`[1,8,8,8]` + dead `Transpose perm=[0,3,1,2]` + `Softmax axis=1`，断言 `E_LOWERING` 且消息含
  `NHWC logical input`）。lowering 检查数由 121 增至 **122**。

### Delta 验证

| 命令 | 结果 |
|---|---|
| `tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py` | OK |
| `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py` | **122 passed, 0 failed**（日志 sha `0931b985...`） |
| `tools/mlvenv/bin/python tools/test_xmnpu_ir.py` | **34/34 passed, 0 failed**（5.89s；日志 sha `80f0b31f...`） |
| 独立复现原 task-28 反例（新脚本 `/tmp/kc_sm4_review/probe_nhwc_edge_after.py`） | **通过**：`probe supported=False`，error `E_LOWERING` / `"NHWC logical input view is not supported for rank-4"`；`run_lowered` 抛 `XmnpuError E_LOWERING`，无静默输出；NCHW 正常用例 `[2,7,3,4]` max_abs 2.91e-4、softmax_ops=1 |
| `git status --short` | 仅 `M tools/xmnpu_lowering.py`、`M tools/test_xmnpu_lowering.py` 与本笔记；无其它改动 |

- 原反例现在在 `probe_lowering` 阶段即被拒绝（错误字典含 `code=E_LOWERING`、`node='sm'`、
  `op='Softmax'`、`hint='transpose the NHWC-flagged tensor to NCHW logical order before Softmax'`）。
- 旧版本中该用例 `probe supported=True` 且数值错（见上方 task-28 证据），因此新测试确由该 guard 生效；
  若 guard 被移除，该用例会走成功路径并触发 `check(..., False)`。
- 复核边界：`axis != 1` 在 rank-4 仍在更早处报 `E_LOWERING`；guard 对所有 rank 生效（rank2/3 不会产生
  `nhwc` ready 标志，回归 122/122 通过）；`_operand_ready_same` 之后的 `NHWC` guard 不会误伤 NCHW 输入。
- 结论：**PASS（MEDIUM 已关闭）**。未发现新增阻断问题；仅保留原 LOW 项（仓库测试未固定 rows>60000/
  rank3 harness pack 限制/既有 host padding 警告）。本次 Delta 期间未触设备、未 ADB、未 commit。

### 备注：证据文件 sha256

- `/tmp/kc_sm4_review/probe_nhwc_edge_after.py`：
  `4f6e41c0ff57eb016da557f30cf3882d1a56e4deef401f22b1c6f238ce6072b4`
- `/tmp/kc_sm4_review/probe_nhwc_edge_after.log`：
  `45ebb137865c4bf9a8932a6f14836107e89766cbf6a59258980ea7062dbf13cc`
- `/tmp/kc_sm4_review/lowering_delta.log`：
  `0931b985d1e25fce03ebb238cc1e0d7a6c0d73c7103712bae2150d4644f6ce1a`
- `/tmp/kc_sm4_review/ir_delta.log`：
  `80f0b31fb8eae6f831e453c9cba8b779d1fcf8d8857b8a7ad5603264ae6b5db5`

