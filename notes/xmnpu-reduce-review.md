# P1 Reduce 扩展独立复核（Team task-20 / kc-ir）

- 日期：2026-12-24
- 复核人：kc-ir（独立于实现者）
- 任务：`Team task-20`（rev2）；Timeline `tree=tree-8abd9d7e670bebba`，`tasks=reduce-review`
- 结论：**PASS（核心实现正确、测试通过，建议合入）；发现 1 个 MEDIUM 级边界缺陷（大 `W*Cp` 单轴 H reduce 会以 `SystemExit` 失败而非清晰诊断），建议紧随修复/记录**
- 设备：**未接触任何设备/adb/真机**；未提交；本轮唯一写入为本文件，未修改代码或测试。

## 1. 复核对象与基线

- 基线 HEAD：`41236bcebbdc229f210d9a701469ed8113bc939c`（工作区仅以下 2 个文件有未提交改动）：
  - `tools/xmnpu_lowering.py` diff +130/-32
    - sha256 `76916077727bf963e61a879914118e5bd066cf27ec2a9472955e510b91e8ecfe`
  - `tools/test_xmnpu_lowering.py` diff +87
    - sha256 `9362e322e4a04f6cf8c469068893eee0992e340e27dcbaa40434ac03a41e2ebc`
- 差异摘要：新增 `Lowerer._lower_reduce` 接受 `ReduceMean/ReduceSum/ReduceMax/ReduceMin`；`LOWERING_OPS`/分派/hint 增加 4 个 reduce op；测试新增 14 个 check（99→113）。
- 改动文件内不含 `tools/xmnpu_ir.py` / importer / ops 的改动；P0 gate `P0_LOWERABLE_OPS` 未动。

## 2. 代码复核结论

### 2.1 支持矩阵与几何

`_lower_reduce` 读取 rank-4 逻辑 NCHW 形状、物理 NC/4D NHWC 缓冲（`N,H,W,C,Cp`，`Cp` 为对齐通道）：

| axes | keepdims | `outer` | `D` | `inner` | 输出 logical / physical |
|---|---:|---:|---:|---:|---|
| `{2,3}` | 0 | N | H*W | Cp | `(N,C)` rank2 / `(N,Cp)` |
| `{2,3}` | 1 | N | H*W | Cp | `(N,C,1,1)` / `(N,1,1,Cp)` |
| `{2}` | 1 | N | H | W*Cp | `(N,C,1,W)` / `(N,1,W,Cp)` |
| `{3}` | 1 | N*H | W | Cp | `(N,C,H,1)` / `(N,H,1,Cp)` |

复核几何推导与 `xmnpu_ops.reduce_f16` 的 `[outer, D, inner]` 解释一致，`ready` 的 `H/W/C/Cp` 与物理缓冲布局一致；输出 shape 检查、rank/非正 shape/axis 越界/布局失配均给出 `E_LOWERING`/`E_SHAPE_INFER`/`E_ATTR_VALUE` 诊断。

### 2.2 数值路径

- `sum/mean`：`xmnpu_ops._expand_reduce` 先用 `dense_f16_f32` 升到 f32，再以 `tile_add_f32` 树形累加；`mean` 对 f32 结果乘 `float(np.float32(1/D))`，最后 `dense_f32_f16`；`mean/sum` 精度优于纯 f16 累加（测试容差 2e-2）。
- `max/min`：f16 `tile_max/min` 树形归约，无跨通道混入；输出 f16，测试容差 1e-3。
- `inner % 8`：`inner` 为 `Cp` 或 `W*Cp`，而 `Cp` 已对齐到 8，故正常路径恒满足；无 padding 通道被卷入不同逻辑通道（每个通道独立 reduce）。
- 全负数据 max/min 已实测无零 padding 泄漏（测试与独立探针均覆盖空间/单轴/全负/N=2）。

### 2.3 noop/alias 与统计

- `axes=[]` 且 `noop_with_empty_axes=1`：校验输出 shape==输入 shape 后直接 `self.ready[out] = dict(r, logical_shape=...)` 别名输入，不建节点，`stats["reduce_noop"]++`；下游可透明读取同一缓冲。
- `axes` 缺失：按 all-axis 处理并拒绝（`E_LOWERING`）；单轴 `keepdims=0`、`ReduceProd`、NHWC logical view 均明确拒绝。
- `noop` 为 1 但 axes 非空时按正常 reduce（ONNX 语义正确）。

## 3. 独立执行的测试与结果

全部命令用 `tools/mlvenv/bin/python`，在 `/vol1/1000/DeepSeek 工作区/小米Pad项目` 下执行；日志保存在 `/tmp/reduce_review/`。

| 测试 | 结果 | 日志 |
|---|---|---|
| `tools/test_xmnpu_lowering.py` | **113 passed, 0 failed** | `/tmp/reduce_review/lowering.log` |
| `tools/test_xmnpu_ir.py` | **34/34 passed in 5.59s, 0 failed** | `/tmp/reduce_review/ir.log` |
| `tools/test_xmnpu_guard.py` | **Ran 209 tests, OK** | `/tmp/reduce_review/guard.log` |
| `tools/test_xmnpu_compile.py` | **28 passed, 0 failed** | `/tmp/reduce_review/compile.log` |
| `tools/test_xmnpu_preflight.py` | **Ran 65 tests, OK** | `/tmp/reduce_review/preflight.log` |

附加检查：`py_compile` 两文件 → OK；`git diff --check` → OK；全部测试 rc=0。

日志 sha256：

```
558d180f61619da0caf248aeb5699ee17da6057359b5be4fb592d0592c02178b  lowering.log
d34a38a0175e2ab787169c74577da9e4a5706f988493ee602a6b4ae2fb096676  ir.log
6d2111ed40d6aec86e37e5df10cadd34451e2eb40f9a8c04ec82d9d411b28f52  guard.log
824de624557cd2d0573365d7429628e55a2576b1747391f1b3ce4c5fe97f319b  compile.log
9642ccd876c5c279844813eefd86af68c3dd2e769eb6d84768fc6c2e327adcb0  preflight.log
```

## 4. 独立边界探针（非仓库测试，仅 /tmp）

1. **numpy 对照** `/tmp/reduce_review/probe_reduce.py`：4 个 op × 4 个形状 `(1,3,5,7) (2,1,4,5) (2,8,3,3) (1,8,1,7)` × `{2,3}k0/{2,3}k1/{2}k1/{3}k1` + 负 axes + max/min 全负（N=2、`(2,3,5,7)`），共 **84 cases / 0 fails**。覆盖 N=2、奇数/小 H/W、C padding、单轴 H/W、keepdims、负轴。
2. **ORT 对照** `/tmp/reduce_review/probe_ort_compare.py`：4 op × 4 组 shape/axes/keepdims，共 **16 cases / 0 fails**（f32 ORT vs lowering f16 在约定容差内）。
3. **诊断探针** `/tmp/reduce_review/probe_diag.py`、`/tmp/reduce_review/probe_noop_absent.py`：
   - `ReduceMean axes=[1,2]` → `E_LOWERING` "unsupported axes [1, 2] …"；
   - `ReduceMax axes=[3] keepdims=0` → `E_LOWERING` "… keepdims=0 …"；
   - `ReduceProd` → `E_LOWERING` "… ReduceProd …"；
   - 缺 axes（all-axis）→ `E_LOWERING`；非法轴 → `E_ATTR_VALUE`。
4. **Review 发现（MEDIUM，见 §5）** `/tmp/reduce_review/probe_inner_limit.py`：单轴 H `ReduceMean`（axes=2, keepdims=1）在 `W*Cp=65536`（如 `[1,1024,2,64]`、`[1,512,2,128]`、`[1,256,2,256]`）时 `probe_lowering` 判为 supported，但 `run_lowered` 抛 `SystemExit: xmnpu_ops reduce_f16 out='v_y': inner=65536 > 65535 (TMA row stride limit)`；`inner%8` 本身满足，失败来自 `xmnpu_ops._reduce_rows_inner` 的 TMA 行跨度上限。
5. **noop_with_empty_axes + axes 缺失的 ONNX/ORT 语义探针**：
   - ORT 13（ReduceSum，axes 输入省略，noop=1）返回 identity `(1,3,4,5)`；
   - importer 当前把axes 缺失按 all-axis 处理：声明 `(1,3,4,5)` 时 `E_SHAPE_INFER`，声明 `(1,1,1,1)` 时 lowering 给 `E_LOWERING`。这是 importer 的既有行为（本次 diff 未改 importer），但新 docstring 中 “omitted axes (ONNX all-axis reduction)” 对 `noop=1` 不严格准确；安全方面因 lowering 拒绝，不会生成错误 plan。

## 5. 问题清单（按严重度）

### MEDIUM：单轴 H reduce 未预检 `inner=W*Cp > 65535`

- 位置：`tools/xmnpu_lowering.py:1706` `_lower_reduce` / `_lower_reduce` 中 `na == {2}` 分支。
- 现象：合法 shape `[1,1024,2,64]`、`axes={2}`、`keepdims=1` 通过 `probe_lowering` 并生成 `xops.reduce(inner=65536)`，随后 `xmnpu_ops` 的 expansion（`_reduce_rows_inner`）抛 `SystemExit`（不是 `XmnpuError`，CLI/compile 可能直接以非受控方式退出）。
- 原因：`inner=W*Cp` 可能超过 TMA 行跨度上限 `MAX_DIM=65535`；`xmnpu_ops` 只在 expansion 阶段检查。`inner%8` 由 `Cp` 对齐保证，但 `MAX_DIM` 未在本层检查。
- 建议：在 `_lower_reduce` 的单轴 `{2}` 分支加显式检查（超限给 `E_LOWERING`，说明 `W*Cp` 超 TMA 行跨度），并在 `test_xmnpu_lowering.py` 加一条诊断用例；或提供分块实现。若作为已知平台限制，至少在文档/诊断中显式化。
- 严重度说明：不影响本次测试和常见小 shape 的数学正确性，属 shape 域健壮性/诊断问题。

### LOW：direct-IR 重复 axes / 非 0-1 keepdims 未严格校验

- importer 已拒绝重复轴线并把 `keepdims` 规范化为 0/1；但直接构造 Graph 时 `axes=[2,2]` 会被 set 去重为 `{2}` 接受，`keepdims=2` 会被当作真值。属直接 IR 边界，不影响 ONNX 前端；可在未来加 `len(na)==len(axes)` 与 `keep in (0,1)` 校验。

### LOW（既有/importer）：axes 缺失 + `noop_with_empty_axes=1` 语义偏差

- ONNX Runtime 将其视为 identity；importer 把缺失 axes 汇总为 all-axis（与 noop=0 相同）。新 lowering 对 all-axis 一律拒绝（安全，不产错 plan），但用户会得到 `E_SHAPE_INFER`/`E_LOWERING` 而非成功；docstring “omitted axes (ONNX all-axis reduction)” 在 noop=1 下不准确。
- 未在本 diff 引入；建议后续 importer/noop 统一处理并加 ORT 对照测试。

### 备注（非缺陷）

- 测试数为 113（99+14），与 `LOWERING_OPS` 4 个 op 的提示/策略一致；`test_xmnpu_ir.py` 的 P0 15 项/IR 注册未被破坏，全部通过。
- 未验证真机；本次为纯 host 复核。

## 6. 复核结论

核心数学路径、几何映射、输出布局、全负 max/min padding 安全、noop 别名、测试与诊断均正确；三个独立测试面（numpy 84、ORT 16、正式测试 113/34/209/28/65）全绿。**无阻断性数学/语义错误，建议合入**；请实现方/lead 评估 MEDIUM 的 `W*Cp>65535` 预检修复（或明确记录限制）。

本次复核未修改实现代码、未运行设备/真机、未提交；工作区仅新增本报告文件。

## 7. Delta 复核（Team task-21：inner>MAX_DIM 修复）

- 复核对象：lead 在 task-20 之后的修复 delta（仅 `tools/xmnpu_lowering.py` 与 `tools/test_xmnpu_lowering.py` 未提交改动；基线仍为 HEAD `41236bcebbdc229f210d9a701469ed8113bc939c`）。
- delta 文件 sha256：
  - `tools/xmnpu_lowering.py`：`bdd516940b3bffcccc812424adaaf14e71f3111147b5a2dc0f60760f227c9cfa`
  - `tools/test_xmnpu_lowering.py`：`1d53b778c722904c42fa719932265b1001424a5ee31cb534674e39b1b1823694`
- delta 逻辑：
  - `_lower_reduce` 在完成 axes/shape/输出 shape 校验之后、`_out_buf`/`xops.reduce` 之前统一加入 `if int(inner) > int(xops.MAX_DIM): raise _err("E_LOWERING", ..., MAX_DIM, TMA row-stride limit ...)`；该检查位于 4 个 op 共用的单轴/空间分支之后，覆盖 `{2,3}`、`{2}`、`{3}` 所有支持路径。
  - 测试新增 `reduce_inner_limit_diag`：`ReduceMax`，shape `[1,1024,2,64]`，`axes=[2]`，`keepdims=1`，断言 `probe_lowering()["supported"] is False`、`code == "E_LOWERING"` 且 message 含 `MAX_DIM`。
- 独立边界探针 `/tmp/reduce_review/probe_delta_limit.py`（日志 `/tmp/reduce_review/probe_delta_limit.log`）：
  - `[1,1024,2,64]` axes `{2}` keep=1 → `E_LOWERING`，message `inner=65536 exceeds MAX_DIM=65535 (TMA row-stride limit)`；不再抛 `SystemExit`，`probe_lowering` 判定 unsupported。
  - 边界可接受形状 `[1,16,2,4095]` axes `{2}` keep=1（`W*Cp=4095*16=65520 <= 65535`）→ `probe_lowering` supported True，`run_lowered` 成功，输出 `(1,16,1,4095)`、`reduce_ops=1`；未误伤合法边界。
  - `spatial`（`inner=Cp`）与 `{3}`（`inner=Cp`）在 `C=65536` 时同 guard 给 `E_LOWERING`（覆盖全部共用分支）。
- 回归重跑（独立，`tools/mlvenv/bin/python`，rc=0）：
  - `tools/test_xmnpu_lowering.py`：**114 passed, 0 failed**（+1 check）
  - `tools/test_xmnpu_ir.py`：**34/34 passed in 5.60s**
  - `tools/test_xmnpu_guard.py`：**Ran 209 tests, OK**（7.727s）
  - `tools/test_xmnpu_compile.py`：**28 passed, 0 failed**
  - `tools/test_xmnpu_preflight.py`：**Ran 65 tests, OK**（2.937s）
  - `py_compile` 两文件 OK；`git diff --check` OK。
- 新日志 sha256：
```
b2f18a15ab899db9292671fe043e4c65f50cf8a16a04b5d091cc7e03658ced4d  delta_xmnpu_lowering.log
69f18e2c0ef668534c39322d4a7b6cb20eb9675dc00924b950aef6143c2269e3  delta_xmnpu_ir.log
5e5bf8f038f273fb6b25ddca8798f651ac34e0db76c3d9524bb3c8e9477dd27  delta_xmnpu_guard.log
824de624557cd2d0573365d7429628e55a2576b1747391f1b3ce4c5fe97f319b  delta_xmnpu_compile.log
3911099b907d3cb28995eabfe3a1b4dc212ee3fc259f82a4b58b5d77978e6db3  delta_xmnpu_preflight.log
```
- delta 结论：**PASS**。原 MEDIUM（`inner=W*Cp>65535` 未受控 `SystemExit`）已修复，边界合法形状不受影响；LOW 项按 lead 决定保留为已知限制（direct-IR 重复 axes/keepdims；既有 importer `axes` 缺失 + noop=1 语义），不阻塞合入。本轮未改代码/测试，未触设备，未提交。
