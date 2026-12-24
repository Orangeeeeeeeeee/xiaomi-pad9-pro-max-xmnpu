# P1 Transpose：通道轴保持的 rank-4 置换（Round 30，2026-12-25）

- 结论：**仅主机/离线通过**；为非 NHWC 的 rank-4 NCHW 输入、满足 `perm[1] == 1`
  的 6 个逻辑置换新增通用 lowering，复用 `xmnpu_layout_ops.transpose`（相邻 swap + copy2d），
  输出物化到 NHWC(Cp) buffer，保留通道 padding。未真机、未产生新 ELF/plan、
  未改 guard/preflight 规则或 waiver。
- 主笔记：本文件；相关代码 `tools/xmnpu_lowering.py`、`tools/test_xmnpu_lowering.py`；
  回归日志 `/tmp/round30_regress.log`（复核修复前）与 `/tmp/round30_regress2.log`（最终）。

## 1. 背景与范围

- 既有 `_lower_transpose` 支持：identity、`NHWC<->NCHW` 零拷贝视图
  `[0,3,1,2]`/`[0,2,3,1]`、pixel-shuffle 模式、rank-5 ShuffleNet channel shuffle；
  其他置换进入 chain view，最终在物化时 `E_LOWERING` 拒绝。
- 扫描 `models/onnx/*.onnx`（23 个模型）共 6 个模型含 45 个 Transpose：
  32× `(0,2,1,3,4)`（rank-5 channel shuffle）、10× `(0,2,3,1)`（NHWC 视图）、
  1× `(0,3,1,2)`、1× `(0,1,4,2,5,3)`（pixel shuffle）、1× `(1,0)`（tinyyolov3，
  控制流诊断模型）；**没有** `[0,1,3,2]`。因此本轮是通用布局能力补齐，
  不是某个既有 23 模型的解锁。
- 本轮只增加 **逻辑 NCHW、rank-4、`perm[1] == 1`**（输出通道轴仍是原 C）的通用转置。
  `perm[1] != 1`（例如常见的 `[0,2,1,3]`、`[0,3,1,2]` 若走通用路径）仍不在支持范围；
  通道会被空间/批次轴替换，物理 NHWC 布局需要重排/重打包通道，本轮不做。

## 2. 实现

文件：`tools/xmnpu_lowering.py`

- `LOWERING_OPS["Transpose"]` strategy 文本更新（约 line 152）。
- `_lower_transpose`（约 lines 1078-1158）在原 NHWC 视图分支之后、chain view fallback 之前，
  对输入 ready、`not r.get("nhwc")`、`len(p) == 4 and p[1] == 1` 的情形：
  1. 校验输入 `logical_shape` 与 ready 元数据 `(N,C,H,W)` 一致，否则抛 `E_LOWERING`；
  2. 校验 `sorted(p) == [0,1,2,3]`，否则抛 `E_LOWERING`；
  3. 校验 `out_shape == tuple(in_shape[a] for a in p)`，否则抛 `E_LOWERING`；
  4. 要求 `xmnpu_layout_ops.transpose` 与 `expand_ir` 可调用，否则抛 `E_LOWERING` + hint；
  5. 构造物理置换（逻辑 NCHW index → 物理 NHWC index 为
     `{0:0, 1:3, 2:1, 3:2}`）：

     ```
     q = [phys[p[0]], phys[p[2]], phys[p[3]], 3]
     xmnpu_layout_ops.transpose(self, r["buf"], ob, [N, H, W, Cp], q, dtype="f16")
     ```

     `ob` 为输出 buffer（最终输出用 `_out_buf(out_name)`，内部值用 `_scratch("transpose")`）。
     调用前对单节点 dry-run `LO.expand_ir`，捕获 `SystemExit`（TMA stride/4096 节点上限等）
     并转为 `E_LOWERING`，避免错误延迟到 compile_graph/interpret；
  6. 调用 `xmnpu_layout_ops.transpose` 写入 `ob`；
  7. 更新 ready：`buf=ob`，`N=in_shape[p[0]]`，`H=in_shape[p[2]]`，
     `W=in_shape[p[3]]`，`C`/`Cp` 保持，`logical_shape=out_shape`，`layout` 仍为 NCHW
     逻辑视图、物理 NHWC（不置 `nhwc=True`）；`stats["layout_ops"] += 1`，记录 notes。
- 原 identity、NHWC 视图、pixel-shuffle、rank-5 channel-shuffle 路径与失败路径不变；
  p[1]!=1 的 rank-4 置换仍走原 chain fallback，最终报 `E_LOWERING`。

### 支持的 6 个置换与物理 q

`q = [phys(p0), phys(p2), phys(p3), 3]`（identity 走原快速路径）：

| 逻辑 perm p | 物理 q | 说明 |
|---|---|---|
| `[0,1,2,3]` | `[0,1,2,3]` | identity（原路径） |
| `[0,1,3,2]` | `[0,2,1,3]` | H/W 交换 |
| `[2,1,0,3]` | `[1,0,2,3]` | N/H 交换（新 H 来自原 N，新 N 来自原 H） |
| `[2,1,3,0]` | `[1,2,0,3]` | N/H/W 循环 |
| `[3,1,0,2]` | `[2,0,1,3]` | N/H/W 循环 |
| `[3,1,2,0]` | `[2,1,0,3]` | N/H/W 循环 |

## 3. 测试

文件：`tools/test_xmnpu_lowering.py`

- 新增正例（6a 段，lines 约 478-526）：
  - `transpose_r4_hw`：`x[1,2,3,4]` → Transpose `[0,1,3,2]` → `y[1,2,4,3]`；
    检查 accuracy、notes 含 `xmnpu_layout_ops.transpose`、`io_layout`
    logical `[1,2,4,3]` / physical `[1,4,3,16]` / channel_pad 16 / NHWC。
  - `transpose_r4_cycle_relu`：`x[2,3,4,5]` → Transpose `[2,1,3,0]` → Relu（内部消费）→
    `y[4,3,5,2]`；检查 accuracy、layout_ops≥1 与 notes、io_layout
    logical `[4,3,5,2]` / physical `[4,5,2,16]` / NHWC。
  - `transpose_r4_c5`：`x[2,5,3,4]`（C=5 非 16 倍数）→ Transpose `[0,1,3,2]` → `y[2,5,4,3]`，
    检查 accuracy 与 io_layout physical `[2,4,3,16]`/channel_pad 16。
  - 负例：`L.LO=None` 时 `transpose_r4_lo_missing_rejected` 为结构化 `E_LOWERING`；
    `[1,1,4097,4097]` 的 H/W 交换触发 LO 展开上限时 `transpose_r4_lo_limit_rejected`
    在 lowering 阶段即报 `E_LOWERING`（不再漏出 `SystemExit`）。
- 原负例使用的 `perm=[0,1,3,2]` 现已被支持，改为仍不支持的
  `perm=[0,2,1,3]`（输出 `[1,3,2,4]`）：`bad_transpose`（lowering 直接抛错、
  compile_model 报 lowering_unsupported、严格模式抛错）与 `softmax_small`
  （probe/analyze_only 报 lowering_unsupported）的断言保留原测试意图。
- 测试结果：
  - `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py` → **148 passed, 0 failed**
    （原 138，新增 10 个 check）。
  - 附加全置换验证（不写入仓库，临时命令）：rank-4、`p[1] == 1` 的 6 个置换，
    输入 `x=[1,3,2,4]`、C=3、Cp=16，全部误差 0、输出 shape 正确（**6/6**）。
  - 全量主机回归（`/tmp/round30_regress2.log`，复核修复后）：IR **35/35**（5.88 s）、
    lowering **148/0**、passes **29/29**（24.01 s）、compile **30/30**、
    guard **209/209**（7.800 s）、preflight **65/65**（2.956 s）、
    robustness **40/40**（`--no-write`）、QA **26/26**（34.6 s）。
- 复现命令：

  ```bash
  tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
  # 全量回归见 /tmp/round30_regress.log 或按轮次脚本重建
  ```

## 4. 限制与风险

- 仅 f16（host lowering 内部 dtype）；仅 rank-4、非 NHWC ready 输入、`perm[1]==1`。
- 通用转置是**物化 copy**（`layout_transpose` 由 `xmnpu_layout_ops.expand_ir` 展开为
  adjacent swap + copy2d），不是零拷贝视图；大张量触发 `MAX_DIM=65535` 或
  `MAX_TRANSPOSE_NODES=4096` 时，本轮 dry-run 会在 lowering 阶段转成 `E_LOWERING`
  （dry-run 会使规划展开多做一次；其他 layout op 的 `LO.expand_ir` 仍抛 `SystemExit`）。
- 转置会复制完整物理通道 `Cp`，包括 padding 通道；正确性依赖下游只读取前 C 个逻辑通道
  （或对 padding 不敏感）。输入 `pack_input` 与常规 kernel 的 padding 为 0 时无影响。
- p[1] != 1 的置换、NHWC 输入的通用置换、其他 rank 的任意置换仍未支持。
- 仅主机/离线；未触设备、未产生新 ELF/plan、未做真机验证、未改 guard/preflight 规则。
- 仅 f16 硬编码为当前 P1 lowering 通用约束，后续 f32 lowering 复用需参数化。

## 5. 独立复核（free-beam，只读，2026-12-25 02:16）

- Timeline task `p1-transpose-review`（`dsh-opencode-go/beam-contributor`，只写
  `/tmp/free_eval/beam_r30/`）：在修复前时点跑 `tools/test_xmnpu_lowering.py`
  **144 passed, 0 failed**；独立探针覆盖全部 6 个 `p[1]==1` 置换、C=5 非 16 倍数
  （输入 `[2,5,3,4]`），输出误差 `0.000854`（f16 舍入量级），输出/内部消费/
  io_layout/拒绝路径/负例改动均正确。
- 发现项：**Medium 1** layout 展开失败以 `SystemExit` 暴露而非 `XmnpuError`；
  **Medium 2** 新路径未预校验 TMA/节点上限；**Low** f16 硬编码与缺测建议（C 非 16
  倍数、NHWC 输入、LO 不可用、大 dims、更多 consumer）。未发现 q 映射或基础输出 bug。
- 处置：新增 dry-run `LO.expand_ir` 将展开失败转 `E_LOWERING`；新增 C=5 正例与
  LO 缺失/展开上限负例；修复后 lowering **148/148**、全量主机回归全绿。
  复核报告见 `/tmp/free_eval/beam_r30/review.md`（临时目录，不入库）。
- 按用户指示本轮未使用 iceman 复核。
