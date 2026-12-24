# xmnpu Round 33 P1 layout 全轴 Concat/Split 与 Slice H/W 主机 lowering SDK 同步（2026-12-25 03:48）

## 1. 范围与结论

- Round 33（lead 实现；free-beam 只读复核）：**P1 布局类（Concat/Split 全轴 + Slice W 修复 + 复核加固），
  仅主机/离线，无新 ELF/plan、未触设备/ADB、未改 guard/preflight 规则或 waiver**。
  - `tools/xmnpu_lowering.py`：`_lower_slice` 修复 W 轴切片 copy2d 宽度（`copy=length*Cp`，原漏乘
    Cp）；`_lower_concat` 增加 rank-4 N/H/W/C 全 4 轴与 rank-3 全 3 轴；`_lower_split` 增加 rank-4
    全 4 轴、rank-3 全 3 轴与 rank-2 双轴；`LOWERING_OPS` 策略文本同步更新。复核后加固零尺寸输入/
    输出拒绝（`E_SHAPE_INFER`）、Slice/Concat 越界 axis（`E_ATTR_VALUE`）、`_ensure_ready` 的
    const_alias 视图物化（新增 `_materialize_const_ready`）及 `_finish` 的 `Cp>MAX_DIM` fail-closed。
  - 测试：`tools/test_xmnpu_lowering.py` 151→**172/172**（新增 19 check 与复核 2 check；含 Slice
    N/H/W、Concat N/H/W、Split N/H/W、rank-3 与 rank-2 轴覆盖、零尺寸拒绝、const_alias）。
  - 全量主机回归：IR 35/35、lowering 172/172、passes 29/29、compile 32/32、guard 209/209、
    preflight 65/65、robustness 40/40（`--no-write`）、QA 26/26；日志 `/tmp/round33_regress2.log`。
  - free-beam 只读复核（task `p1-layout-axes-review`）：复核时点 lowering 170/170、随机差分 130 组
    0 失败；无阻断性 bug。Medium #1 零尺寸输入触发下游 copy2d SystemExit 与 #3 const_alias 视图
    物化失败已修；Medium #2（`conv_affine` 对非 4D NHWC 输入静默忽略）保留为 fail-closed 限制；
    按用户指示未使用 iceman。
- 同步范围：2 个工具文件更新、任务笔记与本文同步记录新增、2 篇 notes 更新；SDK README/
  CHANGELOG/sdk README 与根 README 同步计数。

## 2. 同步文件（root → `sdk/xmnpu/`，逐字节一致）

| 文件 | 状态 |
|---|---|
| `tools/xmnpu_lowering.py` | 更新（Slice W 修复、Concat/Split 全轴、复核加固） |
| `tools/test_xmnpu_lowering.py` | 更新（151→172） |
| `notes/xmnpu-p1-layout-axes.md` | 新增（任务笔记） |
| `notes/xmnpu-toolchain-status.md` | 更新（§87） |
| `notes/xmnpu-v1-acceptance.md` | 更新（Round 33 口径与证据） |
| `notes/xmnpu-p1-sdk-sync-20261225-layout-axes.md` | 本文（同步记录） |

- 工具文件数不变，`.py` 仍 **247** 个；新增 notes 2 篇（任务笔记 + 本文），
  notes `.md` **266→268**、notes/ 文件 **269→271**；`sdk/xmnpu` 总文件 **1,390→1,392**。
- `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md` 与根 `README.md` 同步更新；
  同步范围共享文件（含本文）root/SDK SHA-256 一致（复制后在主机校验）。

## 3. 验证证据（全部主机/离线）

- `PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py`
  → `SUMMARY 172 passed, 0 failed`（`/tmp/round33_lowering3.log`）。
- 全量回归（2026-12-25 03:43–03:47，`/tmp/round33_regress2.log`，EXIT=0）：IR **35/35**（5.87 s）、
  lowering **172/172**（0 failed）、passes **29/29**（24.85 s）、compile **32/32**、guard **209/209**
  （7.798 s）、preflight **65/65**（2.955 s）、robustness **40/40**（`--no-write`）、QA **26/26**
  （34.3 s）。
- free-beam 只读复核独立运行 lowering 170/170 及随机差分 130 组 0 失败；详细结果见
  `/tmp/free_eval/beam_r33/review.md`（临时文件，不入库）。按用户指示未使用 iceman。
- **无真机验证**；没有新 ELF/plan/权重，不需要 guard/preflight 新登记；既有冻结件与 Gate M2/M3
  状态不变。

## 4. SDK 文档与计数

- 同步并写入本文后，`sdk/xmnpu` 元数据：`tools/` 顶层 `.py` **247** 个；`notes/` 顶层 `.md`
  **268** 篇（notes/ 共 **271** 文件）；`sdk/xmnpu` 总文件 **1,392**；总字节
  **296603181 B**（全部常规文件字节求和，与上一轮同口径，包含既有 ignored artifacts/out 目录；
  root/SDK 自动同步范围逐文件 SHA-256 一致）。
- 本轮新增/修改的 notes：`xmnpu-p1-layout-axes.md`、`xmnpu-p1-sdk-sync-20261225-layout-axes.md`、
  `xmnpu-toolchain-status.md`、`xmnpu-v1-acceptance.md`。
- 计数不含根 `README.md` 与 `sdk/README.md`（在 `sdk/xmnpu` 之外，仅同步更新文字与计数）。

## 5. 复现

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

## 6. 未决/后续

- NHWC 输入布局（`conv_affine` 对非 4D 或 NHWC 输入）仍按 fail-closed 保留；Slice/Concat/Split
  其他 dtype/rank、Gather/Scatter 泛化与运行时路径未做。
- 随机差分 130 组为 free-beam 临时探针，未写入仓库测试；如后续加长期回归可收编为固定用例。
- 后续继续总计划：P1 int8/算子覆盖、P2 计数循环/TMA/生成内核、P3 runner/融合/内存、
  P4 模型/CI/文档；设备工作仍按持锁单窗口与失败冻结红线推进。
