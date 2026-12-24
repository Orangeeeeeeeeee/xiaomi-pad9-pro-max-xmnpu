# P1 Reduce batch / rank-2 轴延伸（Round 35，仅主机）

- 时间：2026-12-25 04:16–04:31（Asia/Shanghai）
- 基线：`fa146ee`（Round 34，工作树干净）；本轮改动见提交。
- 性质：**仅主机/离线**；未触设备、ADB、guard/preflight 规则或 waiver；未新增依赖；
  free-beam 只做只读复核（未使用 iceman）。
- 触发：`p1-reduce` 继续扩展一般 axes/rank；Round 34 已支持 rank-3 NLC 轴 1，本轮补
  rank-4/rank-3/rank-2 的 batch 轴及可表示的 batch+外层轴组合。

## 1. 结论

在 P1 `ReduceMean/Sum/Max/Min/Prod` lowering 上新增以下集合（输入仍为 f16 物理缓冲，`Cp=align16(C)`）：

- **rank-4 NCHW**（keepdims=1）：
  - `axes={0}`：batch N；输出 `(1,C,H,W)`；
  - `axes={0,2}`：batch N + H；输出 `(1,C,1,W)`；
  - `axes={0,2,3}`：batch N + H + W；输出 `(1,C,1,1)`。
- **rank-3 NLC**：
  - `axes={0}`，keepdims 0/1：输出 `(1,L,C)` / `(L,C)`（后者为 rank-2 NC）；
  - `axes={0,1}`，keepdims=1：输出 `(1,1,C)`。
- **rank-2 NC 输入**：`axes={0}`，keepdims=1：输出 `(1,C)`。

既有支持集合与语义保持不变：rank-4 `{2,3}` keepdims 0/1、`{2}`/`{3}` keepdims=1；
rank-3 axis 1（-2）keepdims 0/1；空 axes + `noop_with_empty_axes=1` 身份视图。
不支持集合继续明确 `E_LOWERING`：batch 轴 keepdims=0（除 rank-3 `{0}`）、channel 轴、
rank-4 `{0,3}`、rank-3 `{0,2}` 等、rank-2 channel 轴、NHWC 逻辑视图、inner 超过 `MAX_DIM`。

测试：`tools/test_xmnpu_lowering.py` **179→196/196 passed**（新增 17 个 check）；
全量主机回归全绿（§5）。free-beam 独立复核 **PASS**，62/62 独立探针通过（§6）。

## 2. 语义与 outer/D/inner

`xmnpu_ops.reduce` 契约：`inner` 为每行连续元素数，`D` 为每组归约行数，`outer` 为独立组数。
新增集合的公式：

| 输入秩 / 轴集合 | keepdims | 输出逻辑形状 | outer | D | inner | ready 元数据 |
|---|---|---|---|---|---|---|
| rank-4 `{0}` | 1 | `(1,C,H,W)` | 1 | N | `H*W*Cp` | rank4, N=1, H=H, W=W |
| rank-4 `{0,2}` | 1 | `(1,C,1,W)` | 1 | `N*H` | `W*Cp` | rank4, N=1, H=1, W=W |
| rank-4 `{0,2,3}` | 1 | `(1,C,1,1)` | 1 | `N*H*W` | Cp | rank4, N=1, H=1, W=1 |
| rank-3 `{0}` | 1 | `(1,L,C)` | 1 | N | `L*Cp` | rank3, N=1, L=L |
| rank-3 `{0}` | 0 | `(L,C)` | 1 | N | `L*Cp` | rank2, N=L |
| rank-3 `{0,1}` | 1 | `(1,1,C)` | 1 | `N*L` | Cp | rank3, N=1, L=1 |
| rank-2 `{0}` | 1 | `(1,C)` | 1 | N | Cp | rank2, N=1 |

- 所有 NCHW/NLC/NC 物理缓冲里的通道维度保留在 `C/Cp`，padding 列随归约计算但不进入逻辑输出。
- rank-3 `{0}` keepdims=0 的输出逻辑为 `(L,C)`，与 P1 的 rank-2 NC 约定一致；若下游要求
  rank-3 语义，需显式 reshape 回 `(1,L,C)`。
- 现有 `_lower_reduce` 的 `inner > MAX_DIM` 检查同样覆盖新增 batch 组合（例如大空间尺寸的
  rank-4 `{0}`）；此时 fail-closed。

## 3. 实现

只改 `tools/xmnpu_lowering.py` 与 `tools/test_xmnpu_lowering.py`：

- `_lower_reduce`（line 1874 起）：
  - 允许输入 rank 2/3/4，错误文案更新为
    `only rank-4 NCHW / rank-3 NLC / rank-2 NC input reduce supported`；
  - rank-4 输入解析 `N,C,H,W`；rank-3 `N,L,C`；rank-2 `N,C`；
  - rank-4 新分支在既有空间轴分支之后，按 `na` 计算 `exp_shape`、`outer/D/inner` 与
    ready 元数据；
  - rank-3 旧 axis 1 分支保留，新增 `na == {0}`（keep 0/1）与 `na == {0,1}`（keep=1）；
  - 新增 rank-2 分支，仅接受 `na == {0}` 且 keep=1；输入 ready 校验
    `rank==2` 与 `(N,C,Cp)`；
  - rank-4 不支持集合的错误信息保留 `unsupported axes` 与 `keepdims=1` 关键词；
    rank-3 保持 `unsupported rank-3 axes`；rank-2 使用 `unsupported rank-2 ...`。
- `LOWERING_OPS` 的 5 个 Reduce 条目策略文本与 unsupported-op hint 同步；
- 未改 importer/passes/guard/preflight/图编译器/内核/runner；无新 plan/ELF。

## 4. 测试

`tools/test_xmnpu_lowering.py` 新增段落约 lines 1127–1241，共 **17** 个 check：

1. rank-4 `{0}` ReduceMean：`(2,3,2,2)→(1,3,2,2)` 精度、`reduce_ops=1`；
2. rank-4 `{0,2}` ReduceSum（opset-13 axes 输入）：`(2,3,2,2)→(1,3,1,2)` 精度与 stats；
3. rank-4 `{0,2,3}` ReduceProd：`(2,3,2,2)→(1,3,1,1)` 与 NumPy f32 参考；
4. rank-3 `{0}` ReduceMax（全负输入，验证 padding 不泄漏为 0）：`(2,5,3)→(1,5,3)`；
5. rank-3 `{0}` keepdims=0 ReduceMean：`(2,5,3)→(5,3)`（rank-2 NC）；
6. rank-3 `{0,1}` ReduceSum keepdims=1：`(2,5,3)→(1,1,3)`；
7. rank-2 `{0}` ReduceMean keepdims=1：`(4,3)→(1,3)`；
8. 负例：rank-3 `{0,2}` → `unsupported rank-3 axes`；rank-4 `{0}` keepdims=0 →
   `keepdims=1`；rank-2 channel 轴 → `unsupported rank-2 ...`；rank-4 `{0}` 大空间尺寸
   → `MAX_DIM`；以及既有 rank-4/rank-3 负例保持。

测试结果：`SUMMARY 196 passed, 0 failed`（`/tmp/lead_r35_lowering.log`）。
独立只读探针（`/tmp/free_eval/beam_r35/probe.py`）另覆盖全部 4 个 Reduce op、负轴、
节点级 outer/D/inner 断言与不支持组合/越界/inner 超限：**62/62 passed**。

## 5. 回归（仅主机/离线）

时间 2026-12-25 04:20–04:23，日志 `/tmp/round35_regress.log`，各套件 rc 均 0：

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_ir.py` | 35/35 PASS（5.92 s） |
| `tools/test_xmnpu_lowering.py` | **196/196 PASS** |
| `tools/test_xmnpu_passes.py` | 29/29 PASS（25.72 s） |
| `tools/test_xmnpu_compile.py` | 32/32 PASS |
| `tools/test_xmnpu_guard.py` | 209/209 PASS（7.835 s） |
| `tools/test_xmnpu_preflight.py` | 65/65 PASS（2.934 s） |
| `tools/test_xmnpu_robustness.py --no-write` | 40/40 PASS（24.632 s） |
| `artifacts/xmnpu/qa/run_local_tests.py` | 26/26 PASS（34.9 s） |

未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver；**仅主机/离线，未真机验证**。

## 6. 独立复核（free-beam，只读）

- 任务：free-beam 只读复核 `p1-reduce-batch-review`（Timeline）；工作目录
  `/tmp/free_eval/beam_r35/`（`review.md`、`probe.py`）；未修改仓库文件。
- 证据：lead 测试 196/196（5.609 s）；独立探针 62/62 passed，未修改仓库。
- 结论：**PASS**，未发现阻断性 bug。
- 审计确认：新增轴集合的 outer/D/inner 与 NCHW/NLC/NC 布局一致；输出 shape 与 ready
  元数据一致；不支持组合/空 axes/省略 axes/OOB/inner 超限 fail-closed；NHWC 在归约前拒绝。
- 残余风险（低）：仅 inner/Cp 显式由 MAX_DIM 限制，outer*D 依赖 kernel/解释器约束；
  keepdims/noop/重复 axes 依赖 importer 校验；rank-3 batch keepdims=0 输出 rank-2 NC
  需下游显式 reshape；`C=65535` 时 `Cp=65536` 仍会被既有 TMA stride 限制拒绝。
- 建议（未改实现）：以后可在仓库测试中加节点级 outer/D/inner 与负轴断言；本轮独立探针
  已覆盖，仓库测试覆盖全部新增轴集合的精度与诊断。

## 7. 限制与遗留

- 本轮只增加可表示的 batch 轴组合；仍不支持 channel 轴、全轴归约、其它多轴组合、
  rank-4 batch keepdims=0、NHWC 逻辑视图；rank-2/rank-1 的 channel 归约拒绝。
- `rank-3 batch keepdims=0 → rank-2 NC` 是 P1 既有约定；如后续需要 rank-3 结果，应由调用方
  显式 Reshape。
- 真实设备侧未验证；本轮没有新 plan/ELF，也未改动冻结件、guard/preflight 或设备状态。
- 后续可继续 P1 量化/Shape 覆盖、P2 计数循环/TMA/生成内核、P3 runner/融合/内存、P4 模型/CI/文档。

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

复核证据：`/tmp/free_eval/beam_r35/review.md`、`/tmp/free_eval/beam_r35/probe.py`。
后续补充提交信息见 `sdk/xmnpu/CHANGELOG.md` 与同步记录。
