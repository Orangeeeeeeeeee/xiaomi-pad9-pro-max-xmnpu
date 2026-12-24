# xmnpu SDK 补同步：P1 ReduceProd 主机 lowering（2026-12-24 15:40）

> 事实源：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目`；`sdk/xmnpu/` 为交付快照。
> 本轮为 P1 Reduce 扩展的 **ReduceProd 主机 lowering** 收尾补同步：新增 `ReduceProd`
> 支持（sum/mean/prod f32 累加；prod 用 `tile_mul_f32` 配对树，无 `1/D`），仅主机
> lowering/interpret；未新增 ELF、未改 guard/preflight 规则或 waiver，**未触设备**。

## 1. tools（3：更新）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `tools/xmnpu_lowering.py` | 221631 | `b7954b18cde11064a2822c98d4bbfb701613660ccbf4a62651e66b126689beb4` | `ReduceProd` 注册/`_lower_reduce` mode map/dispatch/诊断 hint；支持边界与既有 Reduce 一致（rank-4 NCHW f16，空间 `{2,3}` keepdims 0/1、单轴 `{2}`/`{3}` keepdims=1、noop 恒等；其余 E_LOWERING） |
| `tools/xmnpu_ops.py` | 59969 | `a6e097287ba7054edb938fe3afb0744c9966496f879ecddf5cd679dec62713c1` | `reduce_f16` 增加 `mode=prod`；sum/mean/prod 统一 f32 累加，prod 用 `tile_mul_f32` 树形配对（无 `1/D`，最后转 f16）；max/min 仍 f16 树形 |
| `tools/test_xmnpu_lowering.py` | 57403 | `4a76a5c8a2b6c7202171d2a4fd2f199fd604e7ea3b835b86230667da7e201306` | 将 `reduce_prod_diag` 改为两个数值用例（空间 `{2,3}` keepdims=1 与单轴 W 负值），4 用例；lowering 117/117 |

## 2. notes（3 更新 + 1 新增 + 本同步记录）

| 文件 | 字节 | sha256 | 说明 |
|---|---:|---|---|
| `notes/xmnpu-p1-reduce.md` | 7682 | `8a9222b0f902e0b6d2580b0dbd792375627a7dafc37bed303c52c16237f47c27` | 更新状态/支持表（五 op）、未支持清单移除 ReduceProd、追加 §5 ReduceProd 主机 lowering（范围/边界/117 测试/独立复核/哈希） |
| `notes/xmnpu-toolchain-status.md` | 161290 | `279dbf5487b9c38a41e16b8b2af6e6fddb25177a6197f71250f4636556f95ff0` | 追加 §75：ReduceProd 主机 lowering、测试、kc-ir 复核 PASS、边界（不改变疑点冻结结论） |
| `notes/xmnpu-v1-acceptance.md` | 76206 | `4ab4638a7dbd1573272e953fb96979dd31784c3243c5a3a8a378394168482237` | 15:40 校准：ReduceProd 主机补齐/测试、§0 行更新（含 ReduceMean 15:14 仅此单 case 真机）、引用 §75 |
| `notes/xmnpu-guard-review-reduceprod.md` | 5994 | `ac2d18b95a76be75cbeb839a76e30f32a5c02b782a51d17a78c627b7cf05a629` | 新增：kc-ir 独立复核报告（78 行；PASS，无 HIGH/MEDIUM；11/11 边界探针、回归与哈希） |
| `notes/xmnpu-p1-sdk-sync-20261224-reduceprod.md` | 本文件 | 见文件 | 本轮同步记录（不参与自哈希） |

## 3. 验证结果与边界

- 主机（2026-12-24 15:40）：`tools/xmnpu_ops.py --selftest` OK；`tools/test_xmnpu_lowering.py`
  **117/117**（114→117；5.33 s）；`test_xmnpu_ir.py` 34/34（5.77 s）；`test_xmnpu_compile.py`
  28/28；`test_xmnpu_guard.py` 209/209；`test_xmnpu_preflight.py` 65/65（2.945 s）；
  `artifacts/xmnpu/qa/run_local_tests.py` 26/26（34.3 s）；`git diff --check` 干净。
- 独立复核：kc-ir（Team task-24，只读仓库，写 scope 仅本复核笔记）**PASS**，无 HIGH/MEDIUM；
  自写 11/11 边界探针（奇 D、全负/负值、零、keepdims=0 拒绝、混合 axes 拒绝、既有
  Mean/Sum/Max/Min 回归），并复跑 4 个数值用例通过；本轮未触设备、未运行真机。
  报告 sha256 见上表。
- 支持边界：rank-4 NCHW f16；`ReduceProd` 与 `ReduceMean/Sum/Max/Min` 一样支持空间
  `{2,3}` keepdims 0/1、单轴 `{2}`/`{3}` keepdims=1、空 axes+`noop_with_empty_axes=1`
  恒等；其他 axes/全轴/单轴 keepdims=0/NHWC logical view 仍受控 `E_LOWERING`。
- 非目标与维持结论：仅主机 lowering/interpret；**ReduceProd 未真机**；Mean/Sum/Max/Min
  的其余 axes/单轴模式未真机；现有 ReduceMean 空间 axes f16 唯一真机单窗（15:14）结论不变；
  AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 仅纯 VMEM
  count∈{0,1,2}、CT16 单 case 边界均不变；无新 ELF/guard 规则/waiver、无设备操作。

## 4. SDK 计数与同步清单

- 同步前：**247 tools / 237 notes.md**（`sdk/xmnpu/notes/` 240 文件），全 SDK
  **1,359 文件 / 296,110,686 B**。
- 本次复制：3 tools（更新）+ 4 notes（3 更新 + 1 新复核笔记）+ 本同步记录 = 8 个文件写入
  `sdk/xmnpu/tools/` 与 `sdk/xmnpu/notes/`；无新工具、无 runner/guard/preflight 源码或规则变更。
- 同步后：**247 tools / 239 notes.md**（`sdk/xmnpu/notes/` 242 文件），全 SDK
  **1,361 文件 / 296,131,774 B**（约 296.1 MB）。
- root 与 SDK 对应 tools/notes 文件 SHA-256 一致；`__pycache__`、ELF/plan、`artifacts/`、
  `models/` 与报告未入 SDK。
- 同步收尾：`sdk/README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md` 与根
  `README.md` 更新计数/时间线与本次记录指针。

## 5. 相关文档

- `notes/xmnpu-p1-reduce.md`；`notes/xmnpu-guard-review-reduceprod.md`；
  `notes/xmnpu-toolchain-status.md` §75；`notes/xmnpu-v1-acceptance.md` 15:40；本同步记录。
