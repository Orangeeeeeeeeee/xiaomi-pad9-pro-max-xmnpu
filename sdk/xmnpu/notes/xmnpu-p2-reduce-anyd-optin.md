# P2：reduce_anyd_v1 图级 opt-in 接入（离线，主机）

日期：2026-12-28（Asia/Shanghai）  
分支/worktree：`ice/p2-reduceanyd`（`/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_p2_reduceanyd`，基线 `260e716`）  
范围：仅主机/离线；**不触设备、不 push、不改 guard/preflight/ELF/阈值**。

## 目标

把已有 `tools/xmnpu_reduce_anyd.py`（P2 reduce_anyd_v1，GC+TileIR 图级组合，非原生循环）以**显式 opt-in** 方式接入 lowering/compile 观测链，默认路径完全不变。

## 接入方式（最小、可回退）

- `tools/xmnpu_lowering.py`
  - `Lowerer(..., reduce_anyd="off")` / `lower_graph(..., reduce_anyd="off")` / `probe_lowering(..., reduce_anyd="off")`。
  - `reduce_anyd` 仅接受 `off|on|reduce_anyd_v1`（及 false/true/0/1/none 空串归一）；非法值报 `E_LOWERING`（不静默）。
  - 仅当 `reduce_anyd` 开启、`reduce` 为 rank-2 `R x D -> R` 且 `rep_inner==1`、非 `repack_rows`/非 rank-2 no-lastline pack 特殊分支时，尝试 `_reduce_anyd_nodes()` 生成 `copy2d + tile_pointwise/tile_reduce` 子图。
  - `make_ir` 不支持的 shape/约束（如 `R>1` 且 `stride_a>65535` 的 TMA u16 限制、max/min tail 对齐限制等）**不报错打断**：记录 `reduce_anyd_fallback` + note，并回退旧 `xops.reduce` 路径（避免 opt-in 误伤旧可处理 case）；默认 off 不进入该分支。
  - 统计：`reduce_anyd_ops/reduce_anyd_nodes/reduce_anyd_fallback`。
- `tools/xmnpu_compile.py`
  - `compile_model(..., reduce_anyd="off")`；CLI `--reduce-anyd {off,on,reduce_anyd_v1}`（默认 off）。
  - `analyze_only` 的 lowering probe 透传 `reduce_anyd`；report 的 `lowering.reduce_anyd` 记录归一后的模式。

## 默认路径不变

- 默认 `reduce_anyd=off`：lowering/compile 行为与原路径一致，不触发 `reduce_anyd_v1` 代码。
- 未启用时不新增诊断；启用但不适配时仅在显式 opt-in 下记录 fallback note 并回退旧路径。
- **不新增/不修改 ELF**；不改 guard/preflight/阈值；不改 ABI。

## 本地证据（2026-12-28）

- `TMPDIR=/tmp tools/mlvenv/bin/python tools/test_xmnpu_reduce_anyd.py --local-only`：`406/406 PASS, 0 FAIL`。
- `TMPDIR=/tmp tools/mlvenv/bin/python tools/test_xmnpu_reduce_anyd_optin.py`：覆盖默认 off 不触发、显式 on 触发图级 reduce_anyd 节点、非法值 E_LOWERING、max/min tail 不支持时 fallback 到旧路径、compile CLI/report 透传（见命令输出）。
- 回归：`tools/test_xmnpu_lowering.py`、`tools/test_xmnpu_compile.py`、`tools/test_xmnpu_ir.py`、相关 reduce 测试与 `artifacts/xmnpu/qa/run_local_tests.py`（见提交/回报中的实际结果）。

## 限制 / 风险

- reduce_anyd_v1 仍是 GC+TileIR 图级组合，不是原生硬件循环；仅覆盖其已声明形状/约束。
- 已知约束来自 `xmnpu_reduce_anyd.validate`：f16/f32、kind sum/mean/max/min；`R>1` 时 `stride_a` 受 TMA u16（<=65535）限制；max/min tail 可能触发对齐约束（`E_ALIGN`）——本次 opt-in 遇到此类情况会 fallback 旧路径并记录 note。
- 真实设备执行未验证（本次无 adb/su/NPU）。
- 当前为最小接入：未做 reduce 前后更广泛 fusion/alias 规则扩展；仅处理 rank-2 单轴内层 reduce 的显式 opt-in 场景。
