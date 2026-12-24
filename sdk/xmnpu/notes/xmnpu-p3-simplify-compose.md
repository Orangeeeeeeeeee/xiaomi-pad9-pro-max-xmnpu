# xmnpu P3 `simplify` 扩展：相邻 Transpose 任意置换复合

日期：2026-12-25
任务：tree-0660ddd2eb4d0074 → p3-simplify-compose（Round 29，lead）；纯主机/离线，
未触设备/ADB，无新 ELF/plan，无 guard/preflight 规则或 waiver 变更，未做真机验证。

改动文件（本轮）：

- `tools/xmnpu_passes.py`（+51/-12）
- `tools/test_xmnpu_passes.py`（+133/-27）
- `notes/xmnpu-p3-simplify-compose.md`（本文件，新建）
- 文档/同步：`notes/xmnpu-toolchain-status.md` §83、`README.md`、SDK 同步记录

## 1. 规则与结论

在 opt-in 的 `simplify` pass 中新增整数、形状安全的相邻 Transpose 复合规则：

```
y = Transpose(x, p1)
z = Transpose(y, p2)
```

当内层输出 `y` 仅被外层 Transpose 消费、且 `y` 不是图输出/图输入时，

```
z = Transpose(x, comp),  comp[i] = p1[p2[i]]
```

合并为一个 Transpose 并删除内层节点，规则名 `transpose(transpose_compose)`。
原有的 `p2 == inverse(p1)` 对消规则（`transpose(transpose_inv(x))`）优先保留、语义不变。
默认 `compile_model` 不启用 simplify，默认管线输出不变。

## 2. 实现位置与约束

- `tools/xmnpu_passes.py:1410` `_pass_simplify()`；Transpose 分支在原有逆置换对消分支之后
  （约 1532–1589 行），没有改动其它化简规则。
- perm 仍由 `_simplify_transpose_perm()`（`tools/xmnpu_passes.py:1386`）校验：缺省为
  `reversed(range(rank))`，或长度等于 rank 的合法 0..rank-1 不重复 list/tuple；
  非法 perm 直接跳过（不会抛异常或部分改写）。
- 公共前置检查：内层/外层 Transpose 均单输入，节点非自身、不在删除集合中；`x/y/z` metadata
  存在且 dtype 相同（`yv.dtype == xv.dtype` 且 `zv.dtype == xv.dtype`）；
  `yv.shape == permute(xv.shape, p1)`、`zv.shape == permute(yv.shape, p2)`；
  捕获 metadata 缺失/异常并跳过。
- 逆置换分支：`p2 == inv(p1)` 时校验输出 shape 与 layout 后，将外层输出所有使用重定向到 x
  并删除外层；仅在 `y` 无其它消费者、非图输出/图输入时再删除内层（沿用 Round 27 语义）。
- 复合分支：
  - 保护：`y in graph.outputs` 或 `y in graph.inputs` 时跳过；遍历当前图节点检查是否有
    其它未删除节点仍以 `y` 为输入，有则跳过。因此共享中间值和图输出不会被破坏。
  - `comp = [p1[p2[i]] for i in range(rank)]`，并校验 `zv.shape == permute(xv.shape, comp)`；
    any 异常/不匹配跳过。
  - 改写：`outer.inputs[0] = x`，`outer.attrs["perm"] = [int(a) for a in comp]`，
    `drop(inner, "transpose(transpose_compose)")`。
  - 连续多条 Transpose 会按图顺序逐对折叠（仍先尝试逆置换对消，再尝试复合）。
- 不会改动 shape/dtype 不匹配或 metadata 缺失的图；因为外层输出仍是原来的 `out`，其下游使用
  无需重写，最多删除已无消费者的内层值 y。

## 3. 测试

`tools/test_xmnpu_passes.py`：

- `_eval_graph()`（line 51）新增 Transpose 求值分支（缺省 perm 用反序），用于数值前后对比。
- `test_simplify_transpose_inverse_pairs()`（line 587）：移除了旧负例
  “non-inverse permutations are not cancelled”（line 619 附近），因为该情形现由新规则合法复合；
  逆置换/非法 perm/图输出/共享消费者等原有覆盖保留。
- 新增 `test_simplify_transpose_compose()`（line 678），并在 TESTS 列表注册：
  1. 两连非逆：`x` f16 `[2,3,4]`，`p1=[1,2,0]`、`p2=[0,2,1]` → `comp=[1,0,2]`；
     `simplified_nodes=1`，节点数由 3 降为 2（Transpose+Relu），使用随机种子 20261225 的
     f16 输入比较化简前后输出 bytes 完全一致。
  2. 缺省 perm：内层缺省（reverse `[2,1,0]`）+ 外层 `[1,0,2]` → `comp=[1,2,0]`。
  3. 三连链：`[1,2,0]`→`[0,2,1]`→`[2,0,1]` → 单 perm `[2,1,0]`，
     `simplified_nodes=2`、rule 计数 2，数值一致。
  4. 负例：内层输出 `t` 还被 `relu_t` 消费 → 0 化简，两 Transpose 保留；
     内层输出 `t` 直接作为图输出 → 0 化简，两 Transpose 保留。
  - 所有正/负例均检查 `verify_shapes()` 与 `graph.verify()`，正例比较前后输出字节。
- 测试结果：
  - `tools/mlvenv/bin/python -m py_compile tools/xmnpu_passes.py tools/test_xmnpu_passes.py`：通过。
  - `tools/mlvenv/bin/python tools/test_xmnpu_passes.py --only simplify -v`：
    **5/5 passed in 0.01s**。
  - `tools/mlvenv/bin/python tools/test_xmnpu_passes.py`：
    **29/29 passed in 23.55s**（改前 28/28）。
  - runtime warnings（既有 Conv/逐点测试的 f16 overflow/invalid）与本轮规则无关，无失败。

## 4. 主机回归

2026-12-25 01:40–01:43 全套主机/离线回归（`/tmp/round29_regress.log`，全部 rc=0）：

| 套件 | 结果 |
|---|---|
| `tools/test_xmnpu_ir.py` | **35/35**（5.99 s） |
| `tools/test_xmnpu_lowering.py` | **138/138** |
| `tools/test_xmnpu_passes.py` | **29/29**（25.05 s，含本轮新增用例） |
| `tools/test_xmnpu_compile.py` | **30/30** |
| `tools/test_xmnpu_guard.py` | **209/209**（Test 209，7.804 s） |
| `tools/test_xmnpu_preflight.py` | **65/65**（Test 65，2.959 s） |
| `tools/test_xmnpu_robustness.py --no-write` | **40/40** |
| `artifacts/xmnpu/qa/run_local_tests.py` | **26/26**（36.4 s） |

本轮只修改图优化 pass，不涉及设备、ELF/plan、guard/preflight 规则或 waiver；
既有冻结件/未达项不变。

## 5. 边界与限制

- 仅 P3 图优化主机行为；未做真机验证，不涉及 NPU 执行/布局 lowering。
- 仅当 `simplify` opt-in 开启时生效；默认编译路径不变。
- 负轴 perm 不是 ONNX 合法 Transpose 属性，现有拒绝是正确行为，不在本轮扩展范围。
- 两个 Transpose 复合后的 perm 仍需后端 lowering 支持；后端不支持的 perm 限制不变。
- 共享内层输出、内层/外层图输出、dtype/shape/metadata 异常等均保守跳过。
- 既有 AB2b、loop8/TMA 计数循环、S1f/S1e 与 Gate M2/M3 等冻结/未达状态不变。

## 6. 验证结论（未使用外部模型复核）

用户于 2026-12-25 指示 iceman 免费模型不稳定、尽量不使用；本轮不等待也不依赖该
模型复核，结论基于以下本机验证：

- 定向与全量：`--only simplify -v` 5/5（0.01 s）；`tools/test_xmnpu_passes.py`
  29/29（23.55 s）；其余主机回归见 §4。
- 穷举置换：对 rank 3 与 rank 4 的全部置换对（6×6 + 24×24 = 612 组）构造
  `Transpose(p1) → Transpose(p2) → Relu`（Relu 使外层 Transpose 输出不是图输出），
  比较化简前后的输出 bytes、dtype/shape、节点数与规则命中。逆置换对由
  `transpose(transpose_inv(x))` 删除两层（rule 命中 2 次，剩下 Relu）；非逆对由
  `transpose(transpose_compose)` 合并为一层 Transpose（rule 命中 1 次）；全部 612 组
  输出逐字节一致，`verify_shapes` 与 `graph.verify` 通过。
- 保护边界：若两连 Transpose 的外层输出直接是图输出，`_pass_simplify` 的通用
  保护会跳过，这是预期行为；共享内层输出、dtype/shape/metadata 异常同样跳过。
- 语义边界：负轴 perm 不是 ONNX 合法 Transpose 属性，维持拒绝；fp8/bool 不在
  Max/Min 幂等范围；多输出 Abs 仅接受单输出且输出即输入的形态。

## 7. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
$PY tools/test_xmnpu_passes.py --only simplify -v
$PY tools/test_xmnpu_passes.py
```

## 8. 关联文档

- `notes/xmnpu-p3-simplify-ext.md`（Round 27 逆置换对消/幂等规则）
- `notes/xmnpu-p3-simplify-review.md`、`notes/xmnpu-p1-elementwise-ext.md`（既有边界）
- `notes/xmnpu-toolchain-status.md` §83
- SDK 同步记录（见后续 `notes/xmnpu-p3-sdk-sync-20261225-simplify-compose.md`）
