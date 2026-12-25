# Round 45 P2 TileBackend HardSwish/LeakyRelu 生成 hook 同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 45（P2 TileBackend 新增 HardSwish/LeakyRelu 生成 hook：`lower_hardswish`/`lower_leakyrelu`，
  `_lower_hardswish`/`_lower_leakyrelu` 在 `tile_backend` 启用时优先走单 `tile_pointwise` 节点，
  默认 legacy 路径不变）的工具、测试与文档同步进 SDK 快照。**仅主机/离线**；未触设备/ADB、无新
  ELF/plan、未改 importer/IR/passes/`xmnpu_ops`/内核/guard/preflight 规则或 waiver；未使用 iceman。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,416 文件 /
  296931399 B**（247 tools / 292 notes.md；notes/ 295 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_tilegen.py`（修改：新增两个 TileBackend hook 与 docstring） | 43024 | `7cfdee830d69de05` |
| `tools/xmnpu_lowering.py`（修改：接入 hook 与 ready/stats 维护） | 287233 | `f26c2b6669cb30cc` |
| `tools/test_xmnpu_lowering.py`（修改：新增 2 个 check、按复核修注释） | 119399 | `5066e294c8b240ad` |
| `notes/xmnpu-p2-act-tileir.md`（新增主笔记） | 9449 | `fe783ee97afd7691` |
| `notes/xmnpu-toolchain-status.md`（追 §99） | 237555 | `0da0ca6d99835203` |
| `notes/xmnpu-v1-acceptance.md`（08:28 校准） | 100007 | `c7a856170dc09e36` |
| `notes/xmnpu-p2-sdk-sync-20261225-act-tileir.md`（新增同步记录） | 见 §3 复制后校验 | — |

- 同步文件数：工具 3 个（均为修改）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/beam_r43/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 247 | 247 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 290 | 292 |
| `sdk/xmnpu/notes/` 中文件数 | 293 | 295 |
| `sdk/xmnpu/` 总文件数 | 1414 | **1416** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 296903093 | **296931399** |

说明：tools 数本轮不变（仅修改）；notes 新增主笔记与同步记录两篇 .md；未新增二进制/模型资产。
字节总数为对 `sdk/xmnpu` 全部普通文件 `stat().st_size` 求和，不含目录项；先把本记录与相关交付说明中的
9 位占位符统一替换为最终值后再复验（替换前后长度相同）。

## 3. 验证证据

- **实现**：`tools/xmnpu_tilegen.py` 新增 `TileBackend.lower_hardswish`（f32 compute，单 `tile_pointwise`，
  `x*clip(x/6+0.5,0,1)`）与 `lower_leakyrelu`（f16 compute，单 `tile_pointwise`，
  `max(x,0)+min(x,0)*alpha`，alpha 按 f16 舍入）；`tools/xmnpu_lowering.py` 的
  `_lower_hardswish`/`_lower_leakyrelu` 在 `tile_backend` 启用时优先调用 hook，成功则发节点并维护
  ready 元数据/stats，否则保持 legacy 路径；默认 `tile_backend=None` 完全不变（`tileir_ops=0`）。
- **测试**：`tools/test_xmnpu_lowering.py` 267→**269/269 PASS**（新增 `hard_activations_tileir_parity`、
  `hard_activations_tileir_stats`；覆盖 C=5→Cp=16 padding、±0/±6/随机值、HardSwish 位级一致、
  LeakyRelu 数值相等且差异仅 `±0` 符号）；`tools/test_xmnpu_tilegen.py` **190 checks PASS**；
  `py_compile` 通过。复核后按建议修正了测试注释（“bitwise identical”仅指 HardSwish）。
- **全量主机回归** `/tmp/round43_regress.log`（`OVERALL_RC=0`）：IR 35/35（7 s）、lowering 269/269（6 s）、
  passes 29/29（28 s）、compile 32/32（5 s）、guard 209/209（8 s）、preflight 65/65（4 s）、
  robustness 40/40（`--no-write`，25 s）、QA 26/26（37 s）。
- **独立复核**：free-beam 只读复核 **PASS（无阻断 bug）**（报告 `/tmp/free_eval/beam_r43/review.md`，106 行，
  探针 `/tmp/free_eval/beam_r43/probe_tileir.py`；未修改仓库、未触设备/ADB/NPU；未使用 iceman）：
  HardSwish 全部 65536 个 f16 位型一致；LeakyRelu 除输入 `+0.0` 导致的 `±0` 符号差外位型一致；
  `C=5→Cp=16` padding 路径通过；默认 legacy 不变；复核时点 lowering 269/269、tilegen 190/190。
  非阻断发现：LeakyRelu 仍仅 rank-4 NCHW（未支持 NHWC/rank-3/rank-2）、f32 dtype 未接入 lowering、
  stats 依赖单节点、alpha 按 f16 舍入；均写入主笔记 §6/§7。
- **未触设备/ADB、无新 ELF/plan、未真机**；未改编译器规则或 waiver；只改 TileBackend、lowering 两个
  激活 hook 与对应测试。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的 7 个共享文件一致；
  无 9 位占位符残留；`git status` 只包含本轮文档/同步文件与 3 个工具/1 个测试改动；
  `models/reports/p4_robustness.json` 未被写脏。

## 4. SDK 交付说明更新

- `sdk/xmnpu/README.md`：标题追加 Round 45 摘要；顶部新增最新小节并保留 Round 44 及之前条目。
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 Round 45 小节。
- `sdk/README.md`：在 xmnpu 最新更新段前插入 Round 45 摘要；`README.md`（根）line 25 与 line 40
  追加 Round 45 条目（根 README 不进 SDK）。
- 主笔记 `notes/xmnpu-p2-act-tileir.md` 包含实现、测试、复核、回归、限制与复现命令。

## 5. 限制与残余风险

- 仅主机/离线，未真机；未做性能或大图专项压测。
- 仅当 `tile_backend="tileir"`（或 `"auto"`）时生效；默认 legacy 路径不变。
- HardSwish 仅 f16 输出路径被 lowering 接入；LeakyRelu 仍仅 rank-4、NHWC 未支持，
  与 legacy 存在负零符号差异（数值相等，未规避）。
- HardSigmoid 未接入 TileBackend（padding channel 掩码语义限制）。
- 限制详见主笔记 `notes/xmnpu-p2-act-tileir.md`。

## 6. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
sha256sum tools/xmnpu_tilegen.py tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py \
  notes/xmnpu-p2-act-tileir.md notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md notes/xmnpu-p2-sdk-sync-20261225-act-tileir.md
sha256sum sdk/xmnpu/tools/xmnpu_tilegen.py sdk/xmnpu/tools/xmnpu_lowering.py \
  sdk/xmnpu/tools/test_xmnpu_lowering.py sdk/xmnpu/notes/xmnpu-p2-act-tileir.md \
  sdk/xmnpu/notes/xmnpu-toolchain-status.md sdk/xmnpu/notes/xmnpu-v1-acceptance.md \
  sdk/xmnpu/notes/xmnpu-p2-sdk-sync-20261225-act-tileir.md
find sdk/xmnpu -type f -printf '%s\n' | awk '{s+=$1} END{print s}'
```
