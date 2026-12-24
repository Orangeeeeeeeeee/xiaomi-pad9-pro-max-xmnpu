# P3 simplify 扩展独立复核（2026-12-24）

复核人：kc-model（团队任务 `task-34`，树 `tree-0660ddd2eb4d0074`）。
方式：只读复核源码/测试/笔记 + `tools/mlvenv/bin/python` 独立临时探针；**本次未修改仓库内任何源码、测试或笔记（除本文件）**，未 commit，未触设备/adb。

## 被审对象

| 文件 | sha256 | 行数 | 相对 HEAD 变化 |
|---|---|---:|---|
| `tools/xmnpu_passes.py` | `cf73b8d835f9fdc91e05028d91dc4e2679b99366878bb32315357f53ec3e3a9f` | 2701 | `+118` |
| `tools/test_xmnpu_passes.py` | `dd5e66e264a6262c5dcc30a6e7c7d38c0c26c587fbb07d61e406a26efc5c67b1` | 1474 | `+257` |
| `notes/xmnpu-p3-simplify-ext.md` | `ff916767a67500a4d25c46c61bafed0120d07f0a570f99e6c0e700e86ce187bf` | 111 | 新增 |

- `git diff --numstat -- tools/xmnpu_passes.py tools/test_xmnpu_passes.py`：`118 0`、`257 0`，与自报一致。
- HEAD 测试函数数 24 → 当前 27，与自报一致。
- 工作区另有他人并发的 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py` 修改（不在本次审阅范围、也非工具 pass 变更）；因此“27/27 passed”反映的是当前合并工作树。

## 结论

**FAIL（1 个 MEDIUM 缺陷；最小修复后可转 PASS）**

3 条新规则在 **ONNX 合法单输出节点** 范围内语义正确，默认行为/opt-in 隔离与已有 SHA/e2e 断言未退化；但 `Abs(Abs(x))` 规则缺少与 Transpose 规则同等的“内层节点单输出且输出名就是本次输入”校验，对能通过 `graph.verify()` / `verify_shapes()` 的多输出 Abs IR 图会静默把消费者改接到内层的**另一个输出**，属于真实的图重连错误。正常 ONNX 导入路径上 Abs 只能单输出，不会触发；但这是通用 IR pass，且校验器不拒绝该图，建议合入前修复（一行 guard + 一个回归测试）。

## 严重级别明细

### [MEDIUM] `Abs(Abs)` 幂等规则未校验内层输出，多输出 Abs 会被错误重连

- 位置：`tools/xmnpu_passes.py:1565-1584`；错点在第 1584 行
  `_replace_uses(graph, out, p.outputs[0])`。规则只检查了 `p.op == "Abs"`、`len(p.inputs) == 1`（第 1570-1573 行），没有检查 `len(p.outputs) == 1` 和 `p.outputs[0] == nd.inputs[0]`。对照：Transpose 规则在第 1502 行有
  `if len(inner.outputs) != 1 or inner.outputs[0] != y: continue`。
- 最小复现（临时探针，直接构造 IR；`graph.verify()` 与 `P.verify_shapes()` 均返回 `[]`）：

```python
import sys
sys.path.insert(0, "tools")
import xmnpu_ir as IR, xmnpu_passes as P

g = IR.Graph(name="absmulti")
g.add_input("x", "f16", (2,))
g.add_value("a", "f16", (2,)); g.add_value("b", "f16", (2,))
g.add_node("Abs", ["x"], ["a", "b"], name="abs1")
g.add_value("c", "f16", (2,))
g.add_node("Abs", ["b"], ["c"], name="abs2")
g.add_value("r", "f16", (2,))
g.add_node("Relu", ["c"], ["r"], name="relu")
g.add_output("r")
print("verify:", g.verify(), P.verify_shapes(g))
r = P.algebraic_simplify(g)
print([(n.name, n.op, n.inputs, n.outputs) for n in r.graph.nodes], r.stats["rules"])
```

  实际输出（节选）：

```
verify: [] []
[('abs1', 'Abs', ['x'], ['a', 'b']), ('relu', 'Relu', ['a'], ['r'])] {'abs(abs(x))': 1}
```

  即 `Relu` 原来消费的是 `abs1` 的第二个输出 `b`，化简后被改接到第一个输出 `a`，输出语义改变且不会被校验器报错。
- 影响/严重度：需要直接构造多输出 Abs IR；ONNX 前端导入的 Abs 恒为单输出，因此正常 ONNX 模型路径不触发。按影响面定 **MEDIUM**（若把 IR API 视为对外入口，则等价于静默错配）。`Graph.verify` 不检查节点输出数，`verify_shapes` 的 Abs 分支（`tools/xmnpu_passes.py:1118` 起）只检查第一个输出，所以该缺陷不会被现有校验拦住。
- 最小修复：在 Abs 规则取 `p` 后、替换前加入：

```python
if len(p.outputs) != 1 or p.outputs[0] != nd.inputs[0]:
    continue
```

  这样同时保证 `p.outputs[0]` 是本次的 `y`。建议在 `test_simplify_abs_idempotent` 增加上述多输出负例（断言 `simplified_nodes == 0` 或至少不把 `Relu` 改接到 `a`）。
- 复核人未改动该文件，修复与回归测试需由实现者完成。

### 其余审阅点（无新增缺陷，附 LOW 建议/风险）

- **规则正确性（单输出节点）**：独立探针确认
  - 非自逆置换 `[1,2,3,0]` + `[3,0,1,2]`（rank 4）可正确对消，非逆置换不误删；内层输出为图输出或被其它消费者引用时仅删外层并保留内层；与代码中 `p2 == inv`、shape/dtype/layout 检查一致。
  - NumPy host 侧：f16 全部 65,536 个位型下 `maximum(x,x)`、`minimum(x,x)`、`abs(abs(x)) == abs(x)` 逐位一致；f32 特殊位型（qNaN/sNaN/±Inf/±0）逐位一致；i32 `abs(abs(x))` 含 `INT32_MIN` 一致（按 NumPy 回绕语义）。未找到这三条规则在 host 规则层面的反例。
  - **前提**：这是 host/NumPy 口径；设备 lowering（fp16 `tile_max/min`、`Abs = max(x,-x)+0` 等）在 NaN payload/±0 上是否逐位等价，本次离线审阅无法验证。
- **默认 opt-in 隔离**：`optimize_graph` 只在 `xmnpu_compile.compile_model(optimize=True)` / CLI `--opt` 进入（`tools/xmnpu_compile.py:498-512,1017`），`DEFAULT_PASSES` 含 `simplify` 仅在 opt-in 后生效。`tools/mlvenv/bin/python tools/test_xmnpu_passes.py` → **27/27 PASS（复核运行 25.38s，rc=0；前次 24.90s）**；其中 `test_compile_default_sha_and_optin`（固定 mnist/super_resolution 默认 plan sha）和 `test_e2e_local_models_bitwise`（5 个模型 base/opt 输出比较）通过，与“默认 SHA/e2e 不变”的声称一致；`py_compile` 两文件均 OK。
- **[LOW] Transpose 正例矩阵不足**：`test_simplify_transpose_inverse_pairs` 的两个正例都使用自逆置换（`[0,2,1]` 和 rank3 默认 reverse）；即使实现误写成“两个 perm 相等即可”也会通过。建议补一个非自逆正例（如上面的 `[1,2,3,0]`/`[3,0,1,2]`）。独立探针已验证当前实现对该例正确。
- **[LOW] 新规则缺少真实导入端到端覆盖**：3 个新测试只走手工构造 IR + 局部 `_eval_graph`；现有 5 模型 base/opt e2e 图里没有触发新规则的模式，因此“27/27 通过”不能证明这些模式经 ONNX 导入、optimal pipeline、lowering 后仍成立；Transpose 规则也没有数值等价测试（`_eval_graph` 不支持 Transpose）。建议至少加一个含 `Transpose→逆 Transpose` / `Max(x,x)` / `Abs(Abs(x))` 的小 ONNX 或 `compile_model(optimize=True)` 用例。
- **[LOW] 数值测试覆盖缺口**：Max/Min 测试仅用 f16 与 i32，未测 f32/f64/uint/bool/常量输入/形状不匹配；Abs 的 i32 用例只断言规则命中，未求值验证 `INT32_MIN`（注释声称回绕等价但未断言）。NaN 测试是在 `Add+Relu` 之后比较最终输出，不是逐节点比较。
- **集成前提风险**：`Graph.verify` 对算子输出 arity 无通用约束；本次缺陷正由此暴露。除 Abs 规则修复外，建议后续在 verifier 或通用 pass 前置检查单输出假设，避免其它现有/新增规则出现同类重连。

## 复核命令与证据

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_passes.py
# 27/27 passed in 25.38s, 0 failed (rc=0)

sha256sum tools/xmnpu_passes.py tools/test_xmnpu_passes.py notes/xmnpu-p3-simplify-ext.md
# cf73b8d835f9fdc91e05028d91dc4e2679b99366878bb32315357f53ec3e3a9f  tools/xmnpu_passes.py
# dd5e66e264a6262c5dcc30a6e7c7d38c0c26c587fbb07d61e406a26efc5c67b1  tools/test_xmnpu_passes.py
# ff916767a67500a4d25c46c61bafed0120d07f0a570f99e6c0e700e86ce187bf  notes/xmnpu-p3-simplify-ext.md

git show HEAD:tools/test_xmnpu_passes.py | grep -c '^def test_'   # 24
grep -c '^def test_' tools/test_xmnpu_passes.py                    # 27
git diff --numstat -- tools/xmnpu_passes.py tools/test_xmnpu_passes.py
# 118  0  tools/xmnpu_passes.py
# 257  0  tools/test_xmnpu_passes.py
```

独立探针输出见上文“最小复现”及复核记录（会话 `m03173`/`m03184`/`m03190`，临时脚本未写入仓库）。

## 建议与下一步

1. 实现者补 Abs 内层单输出/输出名校验（最小 diff 1 处）及多输出负例测试；修复合入后可复审转为 PASS。
2. 补非自逆 Transpose 正例、新规则的 ONNX/compile 端到端用例及 f32/f64/uint 覆盖。
3. 本次结论不影响 `xmnpu_passes.py` 之外文件；默认 compile SHA/e2e 未退化。真机逐位行为（尤其 NaN/±0）留待设备窗口验证，本次未触设备。

---

## Delta 复核（2026-12-24 18:53，task-35；tree `tree-0660ddd2eb4d0074`）

### 结论

**PASS** — 原 MEDIUM 缺陷已按建议修复；本次 delta 仅包含 Abs guard、对应负例测试与扩展笔记 §4 记录。上文原 FAIL 结论作为历史保留。

### 复核证据

- **当前被审版本**
  - `tools/xmnpu_passes.py` sha256 `42671e33ea536d0aba942a0dcd927c234c258c02f3912a819a6e42e4d41df1c0`（2703 行）。相对初审版本 `cf73b8d8…`，仅新增 2 行：`tools/xmnpu_passes.py:1573-1574`
    `if len(p.outputs) != 1 or p.outputs[0] != nd.inputs[0]: continue`，位置在 `Abs` 规则 `_replace_uses` 之前。
  - `tools/test_xmnpu_passes.py` sha256 `002ca60cad4e1dac2743410726bf540920ec6464345a6da9894ff2330dff0a70`（1494 行）。`test_simplify_abs_idempotent`（`:735`）新增 `absmulti` 多输出负例（`:774-793`，20 行）：先断言 `g.verify() == []`、`P.verify_shapes(g) == []`，化简后 `simplified_nodes == 0`，节点列表与输入保持 `abs1(x→a,b)`、`abs2(b→c)`、`relu(c→r)`。
  - `notes/xmnpu-p3-simplify-ext.md` sha256 `e204cc3b9f54718160f6f4f7548037b204fb3988b04d5de0dafa4c4092401e20`（127 行），第 113 行起新增 `## 4. 独立复核与修复` 记录。
- **原反例独立复跑**（临时探针，未写仓库）：
  - `g.verify() == []`、`P.verify_shapes(g) == []`；
  - `P.algebraic_simplify(g)` 输出节点仍为 `[Abs1(x→a,b), Abs2(b→c), Relu(c→r)]`，`simplified_nodes == 0`，`rules == {}`，`Relu` 仍消费 `c`，不再错接到 `a`；
  - 化简后 `verify() == []`。
- **全量测试**：
  ```bash
  tools/mlvenv/bin/python tools/test_xmnpu_passes.py
  # PASS 27/27 ... ; 27/27 passed in 24.57s, 0 failed (rc=0, 实际墙钟约 25s)
  grep -c '^def test_' tools/test_xmnpu_passes.py   # 27
  ```
- **delta 范围封闭性（逐字 hash 反推，证明仅改声明处）**：
  - 当前 `tools/xmnpu_passes.py` 删除第 1573-1574 两行 → sha256 恰为初审 `cf73b8d835f9fdc91e05028d91dc4e2679b99366878bb32315357f53ec3e3a9f`；
  - 当前 `tools/test_xmnpu_passes.py` 删除 `:774-793` 的 `absmulti` 块 → sha256 恰为初审 `dd5e66e264a6262c5dcc30a6e7c7d38c0c26c587fbb07d61e406a26efc5c67b1`；
  - 当前 `notes/xmnpu-p3-simplify-ext.md` 删除 §4（第 113 行起）→ sha256 恰为初审 `ff916767a67500a4d25c46c61bafed0120d07f0a570f99e6c0e700e86ce187bf`。
- 工作树当前仍有其他并发任务的改动（`AGENTS.md`、`tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`、`notes/xmnpu-p1-elementwise-ext.md`、`notes/xmnpu-p1-elementwise-review.md`），不在本次修复 delta 内，复核人未触碰。
- 约束：本次复核人仅修改本笔记（追加本段）；未改源码/测试，未 commit，未触 adb/设备。工作树其余差异见上。
- 遗留：原复核中的 LOW 项（Transpose 正例缺非自逆 perm、缺 ONNX→compile 端到端覆盖、f32/f64/uint 数值覆盖不足、设备侧 NaN/±0 未验）仍未处理；本次 MEDIUM 修复不改变这些限制。
