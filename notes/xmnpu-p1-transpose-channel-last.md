# P1 Transpose 通道轴保持布局扩展（Round 37，仅主机）

- 时间：2026-12-25 05:08–05:26（Asia/Shanghai）
- 基线：`2e5a320`（Round 36，工作树干净）；本轮改动见提交。
- 性质：**仅主机/离线**；未触设备、ADB、guard/preflight 规则或 waiver；未新增 ELF/plan、无新内核；
  未新增依赖。free-beam 只做只读复核（按用户口径未使用 iceman）。
- 触发：Round 30 已支持 rank-4 NCHW `p[1]==1` 的 6 个置换；NHWC 逻辑输入/输出与 rank-3 NLC
  仍主要由 view/chain 处理，非 view 的通道轴保持置换会在 chain 物化阶段失败。

## 1. 结论

`tools/xmnpu_lowering.py::_lower_transpose` 扩展了通道轴保持的布局族（复用
`xmnpu_layout_ops.transpose` + dry-run）：

| 输入逻辑布局 | 置换条件 | 输出逻辑布局 | 物理 `q`（用于物理 `[N,H,W,Cp]`） | 输出 ready |
|---|---|---|---|---|
| NCHW | rank4 `p[1]==1`（Round 30 既有，现统一走 helper） | NCHW | `[phys[p0], phys[p2], phys[p3], 3]`，`phys={0:0,1:3,2:1,3:2}` | NCHW，`N/H/W=out[p0/p2/p3]` |
| NHWC | rank4 `p[1]==3` | NCHW（C 在轴 1） | `[p0, p2, p3, 3]` | NCHW，`C=out[1]=in C` |
| NCHW | rank4 `p[3]==1` | NHWC（C 在末轴） | `[phys[p0], phys[p1], phys[p2], 3]` | NHWC，`C=out[3]=in C` |
| NHWC | rank4 `p[3]==3` | NHWC | `[p0, p1, p2, 3]` | NHWC，`C=out[3]=in C` |
| NLC | rank3 `p[2]==2` | NLC | `p`（物理 `[N,L,Cp]`） | rank-3 NLC，`C=out[2]=in C` |

- 所有新分支先验证输入 `logical_shape` 与 ready 元数据一致、输出 shape 等于 `in_shape` 按 perm
  置换（并验证通道轴长度等于输入 C），再经 `_transpose_via_layout`（line 1101）：
  - 检查 `LO.transpose`/`LO.expand_ir` 存在；
  - 先 dry-run `LO.expand_ir` 的 `layout_transpose` 节点，把布局展开报错（`SystemExit`，例如
    4097×4097 触发 4096 copy2d 节点上限）转成结构化 `E_LOWERING`；
  - `LO.transpose` 实际物化时的 `SystemExit` 同样转 `E_LOWERING`；
  - 更新 ready 的 `N/H/W/C/Cp/nhwc/logical_shape` 与 `layout_ops` 计数；`nhwc` 输出/输入保留
    `Cp` padding，不重排通道。
- 既有零拷贝 view `[0,2,3,1]`/`[0,3,1,2]`、pixel-shuffle、rank-5 channel-shuffle 与 chain
  回退路径保持不变；不属于以上族的置换（如 `[0,2,1,3]`）仍进入 chain 物化或被 `E_LOWERING`
  拒绝。rank-3 仍要求 NLC 且通道轴保持在末轴 `p[2]==2`。
- 顺带修复 `unpack_output`（line 4780）的既有 NHWC 4D 逻辑输出解包 bug：原实现把 NHWC
  逻辑 shape 当 NCHW 解包，输出 shape 错误；现按 `logical_layout=="NHWC"` reshape 物理
  `(N,H,W,Cp)` 后取 `[..., :C]`，NCHW 路径不变。新增 pack/unpack NHWC roundtrip 测试。

## 2. 实现

只改 `tools/xmnpu_lowering.py` 与 `tools/test_xmnpu_lowering.py`：

- `tools/xmnpu_lowering.py`：
  - 模块 docstring 与 `LOWERING_OPS["Transpose"]` 策略更新为四类 rank-4 通道轴保持族 +
    rank-3 NLC 通道末轴族；
  - 新增 `_transpose_via_layout` helper（line 1101），统一 dry-run / `LO.transpose` /
    ready 元数据 / 诊断节点名（`node_label or out_name`）；
  - `_lower_transpose`（line 1158 起）NCHW `p[1]==1` 分支改为调用 helper（消除重复实现），
    新增 NHWC `p[1]==3`、NCHW `p[3]==1`、NHWC `p[3]==3` 与 rank-3 NLC `p[2]==2`
    分支（line 1249/1273/1295/1324 附近）；
  - `unpack_output` NHWC 分支修复并更新 docstring；
  - 未改 importer/passes/guard/preflight/图编译器/内核/runner；无新 plan/ELF；未触设备。
- `tools/test_xmnpu_lowering.py`：
  - `unpack_nhwc_roundtrip`（line 194）；
  - NCHW→NHWC、NHWC→NCHW（含 io_layout 断言）、NHWC→NHWC H/W swap（直接输出 io_layout
    断言）、rank-3 NLC `[1,0,2]` 覆盖 accuracy/stats/io；rank-3 通道非末轴 `[0,2,1]`
    仍 `E_LOWERING`（line 550/566/586/604 附近）；
  - LO 缺失、`expand_ir` 4097×4097 上限拒绝保留；新增 `LO.transpose` 材化阶段
    `SystemExit` 转换测试（231→232 check）。

## 3. 测试与复核

### 3.1 本机测试

- `tools/mlvenv/bin/python -m py_compile tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py`：OK。
- `tools/mlvenv/bin/python tools/test_xmnpu_lowering.py`：**232 passed, 0 failed**
  （Round 36 基线 218 + 13 布局/边界 checks + 1 材化 SystemExit check）。
- 早期开发时新增测试暴露 `unpack_output` NHWC bug，修复后再跑 230→231→复核后 232 全过。

### 3.2 free-beam 只读复核

- 任务：Timeline `p1-transpose-channel-last-review`（只读）；报告 `/tmp/free_eval/beam_r37/review.md`，
  探针 `/tmp/free_eval/beam_r37/probe_transpose.py`；未修改仓库文件。
- 结论：**PASS，无阻断 bug**；复核时点 lowering **231/231**；独立探针遍历 24 个 NCHW-family
  置换，13 条支持路径 max abs ≤ **0.0008120536804199219**，其余均结构化 `E_LOWERING`。
  确认四族 + rank-3 的 q 映射、ready 元数据/Cp 自洽、`unpack_output` NHWC 修复正确、
  LO 缺失/expand_ir 拒绝/shape 元数据不匹配/`bad_transpose` 均结构化拒绝、无 SystemExit 泄漏。
- 复核意见（Low/Medium，非阻断）及本轮处理：
  1. Medium：手动 NCHW `p[1]==1` 分支未 catch `LO.transpose` 的 `SystemExit`、诊断用
     `out_name` 而非 `node_label` → 已重构为统一调用 `_transpose_via_layout`，helper 捕获
     dry-run 与实际材化的 `SystemExit`；
  2. Low：helper rank-3 ready 可能残留 H/W 字段 → 已 `pop("H"/"W")`；
  3. Low：`unpack_output` docstring 仍写 NCHW → 已更新为 NCHW/NHWC/NLC/NC；
  4. 残余风险：各布局族测试以代表性置换为主；C 非 16 倍数只覆盖 C=5；TMA 行步长边界仅
     4097×4097 节点上限用例；不证明 `LO.transpose` 在 dry-run 后独立抛 SystemExit 的具体
     内部原因——已补一条模拟 `SystemExit` 的结构化转换测试以兜底。
- 未使用 iceman（按用户口径）。

## 4. 全量主机回归

命令顺序（无设备/ADB）：`test_xmnpu_ir.py` → `test_xmnpu_lowering.py` →
`test_xmnpu_passes.py` → `test_xmnpu_compile.py` → `test_xmnpu_guard.py` →
`test_xmnpu_preflight.py` → `test_xmnpu_robustness.py --no-write` →
`artifacts/xmnpu/qa/run_local_tests.py`；日志 `/tmp/round37_regress2.log`，**EXIT=0**：

| 套件 | 结果 | 日志行 |
|---|---|---|
| IR | 35/35（5.96 s） | 40 |
| lowering | **232/232** | 284 |
| passes | 29/29（23.86 s） | 332 |
| compile | 32/32 | 369 |
| guard | 209/209（7.777 s） | 671 |
| preflight | 65/65（2.980 s） | 758 |
| robustness | 40/40（`--no-write`） | 802 |
| QA | 26/26（34.3 s） | 830 |

- 首轮回归 `/tmp/round37_regress.log`（复核前 lowering 231/231，EXIT=0）只作历史；
  上述 `/tmp/round37_regress2.log` 为复核后 232 与全部套件的正式结果。
- `models/reports/p4_robustness.json` 未写脏（`--no-write`）；工作树仅两个工具文件改动（另加本文档）。

## 5. 限制与后续

- 仍不支持通道轴被置换的 rank-4 Transpose（如 `[0,2,1,3]` 把 C 换到 H）与 rank-3 通道非末轴；
  NCHW/NHWC 输入的重排不含重新打包通道 padding（`Cp` 原样搬运，layout_ops 负责物理拷贝）。
- 未新增真机验证；新布局族的等价性由主机逐元素误差与独立探针验证；未更改 P2/P3 冻结项。
- 文档/SDK 同步：新增本笔记与 `notes/xmnpu-p1-sdk-sync-20261225-transpose-channel-last.md`；
  更新 `notes/xmnpu-toolchain-status.md` §91、`notes/xmnpu-v1-acceptance.md`、`README.md`、
  `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md` 与 SDK 镜像。
