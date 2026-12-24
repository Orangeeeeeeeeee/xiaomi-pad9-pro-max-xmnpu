# xmnpu Round 32 P1 Cast 浮点 f16↔f32 主机 lowering SDK 同步（2026-12-25 03:18）

## 1. 范围与结论

- Round 32（lead 实现；free-beam 只读复核）：**P1 Cast 浮点 f16↔f32 主机 lowering（仅主机/离线，
  无新 ELF/plan、未触设备/ADB、未改 guard/preflight 规则或 waiver）**。
  - `tools/xmnpu_lowering.py` 的 `LOWERING_OPS` 与 `lower()` 增加 Cast 分支：仅当源/目标 dtype 均为
    `("f16","f32")`、无 `saturate`、shape 保持一致时作为别名（不发节点）；非常量符号视图复制
    `views`，就绪缓冲复制 `ready` 并保留 `nhwc` 标记；f64/bf16/fp8/整数/bool、`saturate` 或
    shape 改变以 `E_LOWERING` 拒绝。
  - 测试：`tools/test_xmnpu_lowering.py` 148→**151/151**（3 个 Cast 用例）；
    `tools/test_xmnpu_compile.py` 30→**32/32**（公开 `compile_model` 的 Cast→Relu→Cast 图）。
  - 全量主机回归：IR 35/35、lowering 151/151、passes 29/29、compile 32/32、guard 209/209、
    preflight 65/65、robustness 40/40（`--no-write`）、QA 26/26；日志 `/tmp/round32_regress.log`。
  - free-beam 只读复核（task `p1-cast-review`）：独立运行 lowering 151/151、compile 32/32、
    QA 26/26；无阻断性 bug；Low 级建议为补充 ready 分支 nhwc、非法 saturate/shape 直接 IR、
    const 输入、更多 view kind 与 Cast stats/notes 测试，本轮未补，留后续加固。
- 同步范围：3 个工具文件更新、任务笔记与本文同步记录新增、2 篇 notes 更新；SDK README/
  CHANGELOG/sdk README 与根 README 同步计数。

## 2. 同步文件（root → `sdk/xmnpu/`，逐字节一致）

| 文件 | 大小 (B) | sha256 | 状态 |
|---|---:|---|---|
| `tools/xmnpu_lowering.py` | 233,232 | `3be1ba334c095411992b2e15a02755e2a77c9f50f7d34307cf6edbbdee960979` | 更新（Cast 分支、LOWERING_OPS/docstring/hint） |
| `tools/test_xmnpu_lowering.py` | 74,994 | `50a299ce4baf45dd192d31b83dc7226a50ab7ec506aab656e74f0559bf18d5ae` | 更新（新增 3 Cast 检查，148→151） |
| `tools/test_xmnpu_compile.py` | 11,133 | `cd2818e6148dd372dddadb65ea6b512d0d9194bd954ac190c39788e80f55238e` | 更新（公开 API Cast 编译测试，30→32） |
| `notes/xmnpu-p1-cast-float.md` | 6,340 | `c43167f1e87834ea6e86e558fa2ebcb9a885cc3a50d646c611a60418dd732288` | 新增（任务笔记） |
| `notes/xmnpu-toolchain-status.md` | 191,983 | `7ca564f64c6df51bdb3e0ef7d9100d3c0d5f0ed1726fc8fda0f3f5d9991637a5` | 更新（§86） |
| `notes/xmnpu-v1-acceptance.md` | 88,083 | `5ccb753510e5303996d1e7a09564c85a5b77fb74be081ae896f3b7611b30f862` | 更新（Round 32 Cast 口径） |

- 工具文件数不变（3 个更新），`.py` 仍 **247** 个；新增 notes 2 篇（任务笔记 + 本文），
  notes `.md` **264→266**、notes/ 文件 **267→269**；`sdk/xmnpu` 总文件 **1,388→1,390**。
- `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md` 与根 `README.md` 同步更新；
  同步范围共享文件（含本文）root/SDK SHA-256 一致（复制后在主机校验）。

## 3. 验证证据（全部主机/离线）

- `PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py`
  → `SUMMARY 151 passed, 0 failed`；`tools/test_xmnpu_compile.py` → `SUMMARY 32 passed, 0 failed`。
- 全量回归（2026-12-25 03:07–03:09，`/tmp/round32_regress.log`，EXIT=0）：
  IR **35/35**（5.87 s）、lowering **151/151**（0 failed）、passes **29/29**（25.29 s）、
  compile **32/32**、guard **209/209**（7.863 s）、preflight **65/65**（3.142 s）、
  robustness **40/40**（`--no-write`）、QA **26/26**（36.2 s）。
- free-beam 只读复核独立运行 lowering 151/151、compile 32/32、全量 QA 26/26；详细结果见
  `/tmp/free_eval/beam_r32/review.md`（临时文件，不入库）。按用户指示未使用 iceman 复核。
- **无真机验证**；没有新 ELF/plan/权重，不需要 guard/preflight 新登记；既有冻结件与 Gate M2/M3
  状态不变。

## 4. SDK 文档与计数

- 同步并写入本文后，`sdk/xmnpu` 元数据：`tools/` 顶层 `.py` **247** 个；`notes/` 顶层 `.md`
  **266** 篇（notes/ 共 **269** 文件）；`sdk/xmnpu` 总文件 **1,390**；总字节
  **296558188 B**（全部常规文件字节求和，与上一轮同口径，包含既有 ignored artifacts/out 目录；
  root/SDK 自动同步范围逐文件 SHA-256 一致）。
- 本轮新增/修改的 notes：`xmnpu-p1-cast-float.md`、`xmnpu-toolchain-status.md`、
  `xmnpu-v1-acceptance.md`、`xmnpu-p1-sdk-sync-20261225-cast-float.md`。
- 计数不含根 `README.md` 与 `sdk/README.md`（在 `sdk/xmnpu` 之外，仅同步更新文字与计数）。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_lowering.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_compile.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_ir.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_passes.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_guard.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_preflight.py
PYTHONDONTWRITEBYTECODE=1 $PY tools/test_xmnpu_robustness.py --no-write
PYTHONDONTWRITEBYTECODE=1 $PY artifacts/xmnpu/qa/run_local_tests.py
```

## 6. 未决/后续

- 仅支持 f16↔f32；f64/bf16/fp8/整数/bool、`saturate`、shape 改变的非法 Cast 仍拒绝；
  free-beam 提出的 Low 级补测（ready 分支 nhwc 自动用例、const 输入、更多 view kind、
  直接 IR 的非法 saturate/shape、Cast stats/notes）留作后续。
- `CastLike` 由前端分解为 Cast；未扩展其它属性；P1 浮点边界仍为 f16（未做 f32 boundary）。
- 后续继续总计划：P1 int8/算子覆盖、P2 计数循环/TMA/生成内核、P3 runner/融合/内存、
  P4 模型/CI/文档；设备工作仍按持锁单窗口与失败冻结红线推进。
