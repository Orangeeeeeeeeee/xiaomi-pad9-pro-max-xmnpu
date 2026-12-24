# Round 43 P1 HardSigmoid/HardSwish 主机 lowering 同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：将 Round 43（P1 HardSigmoid/HardSwish 主机 lowering，rank-4 NCHW/NHWC、rank-3 NLC、
  rank-2 NC；f32 计算、单次 f16 输出）的工具、测试与文档同步进 SDK 快照。**仅主机/离线**；
  未触设备/ADB、无新 ELF/plan、未改 guard/preflight 规则或 waiver；未使用 iceman（free-beam 只读复核）。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,412 文件 /
  296870552 B**（247 tools / 288 notes.md；notes/ 291 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_lowering.py`（修改） | 279507 | `252c60be0bea23be` |
| `tools/test_xmnpu_lowering.py`（修改） | 112196 | `1d97c973861acf54` |
| `notes/xmnpu-p1-act-ext.md`（新增） | 7799 | `7642184de412779e` |
| `notes/xmnpu-toolchain-status.md`（追 §97） | 230821 | `29b02cece9cb7515` |
| `notes/xmnpu-v1-acceptance.md`（07:34 校准） | 97497 | `f15f8aec294cedf3` |
| `notes/xmnpu-p1-sdk-sync-20261225-act-ext.md`（新增） | 见 §3 复制后校验 | — |

- 同步文件数：工具 2 个（均为修改）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/beam_r43/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 247 | 247 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 286 | 288 |
| `sdk/xmnpu/notes/` 中文件数 | 289 | 291 |
| `sdk/xmnpu/` 总文件数 | 1410 | **1412** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 296837076 | **296870552** |

说明：tools 数本轮不变（仅修改）；notes 新增主笔记与本同步记录两篇 .md；未新增二进制/模型资产。
字节总数为对 `sdk/xmnpu` 全部普通文件 `stat().st_size` 求和，不含目录项；先把本记录与四篇交付
说明中的 9 位占位符统一替换为最终值后再复验（替换前后长度相同）。

## 3. 验证证据

- **实现/测试**：`tools/test_xmnpu_lowering.py` **253/253 PASS**（新增 5 个检查：
  `hard_activations_r4_accuracy`、`hard_activations_r4_stats`、
  `hard_activations_in_ops_table`、`hard_activations_r3_r2_accuracy`、
  `hard_activations_nhwc_chain_accuracy`）；本机附加探针确认 C=3/5/7/17 padded channels 全 0.0，
  `tile_backend="tileir"` 链路误差 0.0。日志 `/tmp/hard_act_lower.log`。
- **free-beam 只读复核 PASS**（`/tmp/free_eval/beam_r43/review.md`、`probe_hard.py`；未使用 iceman）：
  253/253；24 个 rank-4 NCHW（C∈{1,3,5,7,16,17}、4 组 alpha/beta）+ 大用例、rank-3 NLC、
  rank-2 NC、NHWC 链误差均 0.0；NHWC 链 13 节点、0 copy2d/transpose；空张量
  `(1,3,0,4)` 与 rank-1 `(4,)` 被 `E_LOWERING` 拒绝；C=5 padded channels 全 0.0；代码审计
  无阻断 bug。非阻断建议（NCHW 分支显式拒绝 `nhwc=True`）经核对不可达：rank-4 分支已按
  `r0.get("nhwc")` 分流（line 1869–1887）。
- **主机全量回归** `/tmp/round42_act_regress.log`（`OVERALL_RC=0`）：IR 35/35、lowering 253/253、
  passes 29/29、compile 32/32、guard 209/209（8.281 s）、preflight 65/65（2.934 s）、
  robustness 40/40（`--no-write`）、QA 26/26（37.4 s）；`models/reports/p4_robustness.json` 未写脏。
- **未触设备/ADB、无新 ELF/plan、未真机**；未改编译器/guard/preflight 规则或 waiver（仅
  `tools/xmnpu_lowering.py` 与 `tools/test_xmnpu_lowering.py` 两处工具/测试修改）。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的 6 个共享文件一致；
  未发现 `296870552` 残留；`git status` 只包含本轮文档/工具/测试/同步文件。

## 4. SDK 交付说明更新

- `sdk/xmnpu/README.md`：标题追加 Round 43 摘要；顶部新增最新小节并保留 Round 42 及之前条目。
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 Round 43 小节。
- `sdk/README.md`：在 xmnpu 最新更新段前插入 Round 43 摘要；`README.md`（根）line 25 与 line 40
  追加 Round 43 条目（根 README 不进 SDK）。
- 主笔记 `notes/xmnpu-p1-act-ext.md` 已含实现、测试、复核、回归、限制与复现命令。

## 5. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_lowering.py
# 将 6 个共享文件按上表复制到 sdk/xmnpu（tools/ 与 notes/）后：
sha256sum tools/xmnpu_lowering.py sdk/xmnpu/tools/xmnpu_lowering.py \
  tools/test_xmnpu_lowering.py sdk/xmnpu/tools/test_xmnpu_lowering.py \
  notes/xmnpu-p1-act-ext.md sdk/xmnpu/notes/xmnpu-p1-act-ext.md \
  notes/xmnpu-toolchain-status.md sdk/xmnpu/notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md sdk/xmnpu/notes/xmnpu-v1-acceptance.md \
  notes/xmnpu-p1-sdk-sync-20261225-act-ext.md sdk/xmnpu/notes/xmnpu-p1-sdk-sync-20261225-act-ext.md
```

## 6. 未决/限制

- 仅主机/离线 lowering 与 interpret 验证，未真机；HardSigmoid/HardSwish 使用全长 f32 常量向量
  实现 f32 语义，大特征图会增大 plan 常量与内存；不支持 rank-1/rank-5、tensor-form alpha/beta，
  无 TileIR 标量广播优化。
- 未使用 iceman；free-beam 只读复核未修改仓库。大 plan.xkg/device logs/ELF 不在同步范围。
