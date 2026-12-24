# xmnpu Round 27 逐点扩展与 simplify 规则 SDK 同步（2026-12-24 18:59）

## 1. 范围与结论

- Round 27（lead / kc-lower / kc-ir / kc-guard3 / kc-model）：
  - P1 逐点主机 lowering 扩展：`Max`、`Min`、`Neg`、`Abs` 走既有 stock
    `tile_max_f16` / `tile_min_f16` / `tile_mul_f16`（neg 用常量）/ `tile_abs_f16`
    路径；扩展 rank-3 输入/输出的 `pack_input` / `unpack_output`，并扩证明与负例。
    独立复核（kc-guard3）PASS，记录既有设备侧 ±0 tie-break 与 padding 限制；**仅主机**。
  - P3 simplify 规则扩展：逆 Transpose 对消、`Max(x,x)`/`Min(x,x)` 幂等、
    `Abs(Abs(x))` 幂等。初审发现多输出 `Abs` 中间结果被错误重连的 MEDIUM；
    修复为只接受单输出且输出即输入的 Abs，并补多输出负例；kc-model delta 复核 PASS。
    **仅主机**。
- **无新 ELF/内核、无 guard/preflight 规则或 waiver 变更、未触设备/ADB、无真机结论**；
  新增 lowering 仅主机验证，不得据此声称设备通过。

## 2. 同步文件（root → `sdk/xmnpu/`，逐字节一致）

| 文件 | 大小 | sha256 | 状态 |
|---|---:|---|---|
| `tools/xmnpu_lowering.py` | 225,695 | `44a5e485a8ea2de91ace663f9964e6d55e97018c7fb583c74747d6204a9cee30` | 更新（+68/-2：逐点/rank-3/I/O） |
| `tools/test_xmnpu_lowering.py` | 66,407 | `82c98be230fd1fc87c06a6b22dfd2b28e3178d51f3d2f30fc811a789e835aab0` | 更新（+115 行测试） |
| `tools/xmnpu_passes.py` | 121,690 | `42671e33ea536d0aba942a0dcd927c234c258c02f3912a819a6e42e4d41df1c0` | 更新（+120 行 simplify 规则） |
| `tools/test_xmnpu_passes.py` | 63,551 | `002ca60cad4e1dac2743410726bf540920ec6464345a6da9894ff2330dff0a70` | 更新（+278 行，含 Abs 多输出负例） |
| `notes/xmnpu-p1-elementwise-ext.md` | 7,099 | `da87dab7b2474695d82bc41b022ef5c27b00376fbf869b3d4db360fffa920161` | 新增 |
| `notes/xmnpu-p1-elementwise-review.md` | 11,322 | `894266bbee9613293b65507826f550ba09e2df29124389a04cfde0ba77113c64` | 新增（独立复核） |
| `notes/xmnpu-p3-simplify-ext.md` | 10,285 | `09be64382b71b52a8ad10f1d7c9d5ab55f3bf7e19983788a7885df89364cb56d` | 新增（含初审 FAIL→修复→delta） |
| `notes/xmnpu-p3-simplify-review.md` | 11,592 | `14e50fd7ed5c7fc869e9e70dbc3177424e460b8057136794807ea2c1b0318471` | 新增（独立复核：初审 FAIL + delta PASS） |
| `notes/xmnpu-lowering.md` | 73,794 | `1dc19da8e5dd262a9de4cc16b4bf8bace3f9bd5d4784a2e781f40c28f20138ec` | 更新（头部 18:59、§19） |
| `notes/xmnpu-toolchain-status.md` | 177,258 | `f8cd800ae66a6c8341f339440bee76c3172896cdba2ecbbea92da672f79d17b5` | 更新（§81；16,7 行笔误已修正） |
| `notes/xmnpu-v1-acceptance.md` | 83,648 | `7786d50c2f1b204d32b55b7ef5bfed0cf65ff25b87b7f8ccbeaa0e9c72210fd7` | 更新（18:59 口径） |

- 同步：更新 4 个工具、3 篇既有 notes，新增 4 篇 notes；无新工具。
- `README.md`、`sdk/README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 为快照说明/计数文档，不在 `sdk/xmnpu/` 文件数之外另列。

## 3. 验证证据

- `tools/test_xmnpu_lowering.py`：**135 passed, 0 failed**（`/tmp/p3_p1_round27_regress.log`）。
- `tools/test_xmnpu_passes.py`：**27 passed, 0 failed**（25.05s；delta 复核 24.57s）。
- `tools/test_xmnpu_ir.py` 34/34、`tools/test_xmnpu_compile.py` 30/30、
  `tools/test_xmnpu_guard.py` 209/209、`tools/test_xmnpu_preflight.py` 65/65、
  `tools/test_xmnpu_robustness.py --no-write` 40/40、
  `artifacts/xmnpu/qa/run_local_tests.py` 26/26（34.8s）。
- 独立复核：
  - elementwise：kc-guard3 PASS；F1（TileIR/legacy ±0 tie-break）、F2（Neg padding -0）、
    F3（测试覆盖）记录为边界，未声称设备位精确 ≤1 ULP；无设备。
  - simplify：kc-model 初审 FAIL（多输出 Abs 错连 MEDIUM）→ 修复
    `if len(p.outputs) != 1 or p.outputs[0] != nd.inputs[0]: continue`
    + `absmulti` 负例 → delta PASS；低风险项（非自逆 Transpose 端到端、
    f32/f64/uint 数值覆盖、设备侧 NaN/±0）记录为未决。

## 4. 文档与计数

- 同步后 `sdk/xmnpu` 元数据：`tools/` 247 个 .py；`notes/` 255 篇 .md（notes/ 共 258 文件）；
  `sdk/xmnpu` 总文件：1,379（旧 1,374 + 新增 4 篇 notes + 本文）；总字节：**296,422,108 B**。
- 旧条目保留为历史，不回改；本轮为最新快照。**未 commit 前不修改既有历史计数**。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
$PY tools/test_xmnpu_lowering.py
$PY tools/test_xmnpu_passes.py
$PY tools/test_xmnpu_ir.py
$PY tools/test_xmnpu_compile.py
$PY tools/test_xmnpu_guard.py
$PY tools/test_xmnpu_preflight.py
$PY tools/test_xmnpu_robustness.py --no-write
$PY artifacts/xmnpu/qa/run_local_tests.py
```

## 6. 未决/后续

- 两项均未做真机验证；设备结论仍仅来自既有 Reduce/CT/ReduceProd/Gather 单窗记录。
- P1 逐点的 `Max`/`Min`/`Neg`/`Abs` 之外仍缺 Softmax 以外更多逐点/广播/rank 泛化；
  P3 simplify 未覆盖一般广播、布局、量化传播与融合；P2/P3 其余总计划条目见
  `README.md` 的 Round 24 大计划。
- 无 GitHub 远端/CI 触发；本地回归与 guard/preflight/QA 全绿。
