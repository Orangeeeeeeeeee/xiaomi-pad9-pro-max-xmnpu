# Round 46 P2 TileBackend HardSigmoid 生成 hook 同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 46（P2 TileBackend 新增 HardSigmoid 生成 hook：`lower_hardsigmoid` 单 `tile_pointwise`
  节点，`_lower_hardsigmoid` 在 `tile_backend` 启用时优先产出生成节点，默认 legacy 路径不变）的工具、
  测试与文档同步进 SDK 快照。**仅主机/离线**；未触设备/ADB、无新 ELF/plan、未改 importer/IR/passes/
  `xmnpu_ops`/内核/guard/preflight 规则或 waiver；未使用 iceman。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,418 文件 / 296961864 B**
  （247 tools / 294 notes.md；notes/ 297 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_tilegen.py`（修改：新增 HardSigmoid hook） | 44626 | `2d3dc6a43cba81bc` |
| `tools/xmnpu_lowering.py`（修改：接入 hook、mask/fallback、ready/stats） | 287949 | `166244cca0fec3a9` |
| `tools/test_xmnpu_lowering.py`（修改：新增 4 checks） | 123691 | `ecc3862c5325cb33` |
| `notes/xmnpu-p2-hardsigmoid-tileir.md`（新增主笔记） | 8471 | `46de913075a69eea` |
| `notes/xmnpu-toolchain-status.md`（追 §100） | 240979 | `32e629c870e52b23` |
| `notes/xmnpu-v1-acceptance.md`（08:55 校准） | 101388 | `9af666c951a0e3db` |
| `notes/xmnpu-p2-sdk-sync-20261225-hardsigmoid.md`（新增同步记录） | 见 §3 复制后校验 | — |

- 同步文件数：工具 3 个（均为修改）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/beam_r46/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 247 | 247 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 292 | 294 |
| `sdk/xmnpu/notes/` 中文件数 | 295 | 297 |
| `sdk/xmnpu/` 总文件数 | 1416 | **1418** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 296931399 | **296961864** |

说明：tools 数本轮不变（仅修改）；notes 新增主笔记与同步记录两篇 .md；未新增二进制/模型资产。
字节总数为对 `sdk/xmnpu` 全部普通文件 `stat().st_size` 求和，不含目录项；先把本记录与相关交付说明中的
9 位占位符统一替换为最终值后再复验（替换前后长度相同）。

## 3. 验证证据

- **实现**：`tools/xmnpu_tilegen.py` 新增 `TileBackend.lower_hardsigmoid`（单 `tile_pointwise`，
  f32 affine→clamp；C<Cp 时第二输入为 f16 0/1 mask，C==Cp 单输入）；`tools/xmnpu_lowering.py::_lower_hardsigmoid`
  在 `tile_backend` 启用时先 `_tile_nodes`，成功则 `_emit_tile_nodes` + `_ready_after_f32_activation`
  并返回，否则完整回退 legacy；默认 `tile_backend=None` 路径不变（`tileir_ops=0`）。
- **测试**：`tools/test_xmnpu_lowering.py` 269→**273/273 PASS**（新增 4 checks：C=5 双层 HardSigmoid
  位级 parity、C=5 stats、C=16 单输入 parity/stats、NHWC+rank3+rank2 parity/stats）；
  `tools/test_xmnpu_tilegen.py` **190 checks PASS**；`py_compile` 通过。
- **全量主机回归** `/tmp/round46_regress.log`（`OVERALL_RC=0`）：IR 35/35（5.92s）、lowering 273/273（5s）、
  passes 29/29（25.36s）、compile 32/32（6s）、guard 209/209（7.974s）、preflight 65/65（2.959s）、
  robustness 40/40（`--no-write`，25s）、QA 26/26（36.9s）。
- **独立复核**：free-beam 只读复核 **PASS（无阻断 bug）**，报告 `/tmp/free_eval/beam_r46/review.md`
  （未修改仓库、未触设备/ADB/NPU；未使用 iceman）：lowering 273/273、tilegen 190/190；
  direct generated 4/4 全 65536 f16 位型 bitwise equal；alpha/beta 非默认与 `mask=None` bitwise equal；
  lowering parity C=5/C=16/NHWC/rank-3/rank-2 `mismatch=0`；padded channel（含 NaN，`equal_nan=True`）
  与 legacy 一致；回退探针 backend 缺失/返回 `None`/抛异常时 `tileir_fallback=1`、legacy `tile_ops=4`。
  非阻断项：stats 按 backend 调用次数计数、非有限 alpha/beta 回退 legacy、mask 为 f16 0/1、空张量
  在布局校验处 E_LOWERING；均写入主笔记 §5/§6。
- **NaN 位型说明**：lead 额外对 lowering 全 65536 f16 位型穷举，2044 个 NaN 输入仅 NaN payload 位型
  与 legacy 不同（`equal_nan=True` 数值一致；有限/±Inf 位型全部一致）；direct generated 位级一致。
  该差异不构成阻断，也未固化进正式测试。
- **未触设备/ADB、无新 ELF/plan、未真机**；未改编译器规则或 waiver；只改 TileBackend、lowering 两个
  激活 hook、对应测试与文档。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的 7 个共享文件一致；
  无 9 位占位符残留；`git status` 只包含本轮文档/同步文件与 3 个工具/1 个测试改动；
  `models/reports/p4_robustness.json` 未被写脏。

## 4. SDK 交付说明更新

- `sdk/xmnpu/README.md`：标题追加 Round 46 摘要；顶部新增最新小节并保留 Round 45 及之前条目。
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 Round 46 小节。
- `sdk/README.md`：在 xmnpu 最新更新段前插入 Round 46 摘要；`README.md`（根）line 25 与 line 40
  追加 Round 46 条目（根 README 不进 SDK）。
- 主笔记 `notes/xmnpu-p2-hardsigmoid-tileir.md` 包含实现、测试、复核、回归、限制与复现命令。

## 5. 限制与残余风险

- 仅主机/离线，未真机；未做性能或大图专项压测。
- 仅当 `tile_backend="tileir"`（或 `"auto"`）时生效；默认 legacy 路径不变。
- 仅 P1 lowering f16 逻辑路径；NaN payload 位型不保证与 legacy 一致。
- `alpha`/`beta` 非有限值时 hook 常量校验会抛 `TileIRError` 并回退 legacy；仅承诺有限参数。
- `tileir_ops` 按 backend 调用次数计数；当前固定单节点，未来多节点需调整统计口径。
- 限制详见主笔记 `notes/xmnpu-p2-hardsigmoid-tileir.md`。

## 6. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
sha256sum tools/xmnpu_tilegen.py tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py \
  notes/xmnpu-p2-hardsigmoid-tileir.md notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md notes/xmnpu-p2-sdk-sync-20261225-hardsigmoid.md
sha256sum sdk/xmnpu/tools/xmnpu_tilegen.py sdk/xmnpu/tools/xmnpu_lowering.py \
  sdk/xmnpu/tools/test_xmnpu_lowering.py sdk/xmnpu/notes/xmnpu-p2-hardsigmoid-tileir.md \
  sdk/xmnpu/notes/xmnpu-toolchain-status.md sdk/xmnpu/notes/xmnpu-v1-acceptance.md \
  sdk/xmnpu/notes/xmnpu-p2-sdk-sync-20261225-hardsigmoid.md
find sdk/xmnpu -type f -printf '%s\n' | awk '{s+=$1} END{print s}'
```
