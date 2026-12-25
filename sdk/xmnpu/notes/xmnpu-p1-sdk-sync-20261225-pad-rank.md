# Round 44 P1 Pad rank-3/rank-2 零填充 lowering 同步记录（2026-12-25）

- 范围：根工作区 `/vol1/1000/DeepSeek 工作区/小米Pad项目` → `sdk/xmnpu/` 的自动同步范围
  （顶层 `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`）。
- 目的：把 Round 44（P1 Pad 扩展 rank-3 NLC `[N,L,C]` pads 长度 6 与 rank-2 NC `[N,C]` pads 长度 4 的
  constant-zero lowering；channel pad 使用 `Cp_out` 行步长与 `pc0` 偏移；rank-4 行为不变）的工具、
  测试与文档同步进 SDK 快照。**仅主机/离线**；未触设备/ADB、无新 ELF/plan、未改 importer/IR/passes/
  `xmnpu_ops`/内核/guard/preflight 规则或 waiver；未使用 iceman。
- 结论：所有共享文件 root/SDK SHA-256 一致；终版 `sdk/xmnpu` **1,414 文件 /
  296903093 B**（247 tools / 290 notes.md；notes/ 293 文件）。

## 1. 同步文件表（root → sdk/xmnpu，SHA-256 一致）

| 根文件 | 字节 | SHA-256（前 16 位） |
|---|---:|---|
| `tools/xmnpu_lowering.py`（修改；free-beam commit `57fd174`） | 286586 | `4663c5e1666d1da8` |
| `tools/test_xmnpu_lowering.py`（修改；free-beam commit `57fd174`） | 117456 | `df9d92efa6ef639e` |
| `notes/xmnpu-p1-pad-rank.md`（新增主笔记） | 6162 | `c460954af30da476` |
| `notes/xmnpu-toolchain-status.md`（追 §98） | 234467 | `a12f362d3d055dca` |
| `notes/xmnpu-v1-acceptance.md`（07:58 校准） | 98586 | `d038b1365a7ea240` |
| `notes/xmnpu-p1-sdk-sync-20261225-pad-rank.md`（新增同步记录） | 见 §3 复制后校验 | — |

- 同步文件数：工具 2 个（均为修改）、notes 4 篇（新增 2、修改 2）。
- 不在自动同步范围：`README.md`、`sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、
  `sdk/README.md` 为手工维护的交付说明，按本轮结果更新。
- 未同步：`artifacts/`、`models/`、二进制、临时脚本/探针/复核报告（`/tmp/free_eval/beam_pad_rank/`、
  `/tmp/free_eval/beam_pad_review/`）。

## 2. 本轮同步计数

| 项 | 同步前 | 终版 |
|---|---:|---:|
| `sdk/xmnpu/tools/` 中 top-level `.py` 数 | 247 | 247 |
| `sdk/xmnpu/notes/` 中 `.md` 数 | 288 | 290 |
| `sdk/xmnpu/notes/` 中文件数 | 291 | 293 |
| `sdk/xmnpu/` 总文件数 | 1412 | **1414** |
| `sdk/xmnpu/` 总字节（文件大小求和） | 296870552 | **296903093** |

说明：tools 数本轮不变（仅修改）；notes 新增主笔记与本同步记录两篇 .md；未新增二进制/模型资产。
字节总数为对 `sdk/xmnpu` 全部普通文件 `stat().st_size` 求和，不含目录项；先把本记录与相关交付说明中的
9 位占位符统一替换为最终值后再复验（替换前后长度相同）。

## 3. 验证证据

- **实现来源**：用户要求继续使用子代理（m22644）；free-beam 在隔离 worktree `/tmp/free_eval/beam_pad_rank`
  （分支 `free-beam/pad-rank`，基于 `129014d`）实现并提交 `57fd174`（仅改 lowering 与 lowering 测试）；
  lead 复核后 `git merge --ff-only`，main `129014d`→`57fd174`。
- **测试**：`tools/test_xmnpu_lowering.py` 253→**267/267 PASS**（新增 14 个检查：rank3 N/L、rank3 channel
  （含 Cp 元数据）、rank2 N/C 精度/形状，rank3/2 reflect（含零 pad）、负 pad、shape 不匹配、空维、
  N=4096 上限可展开与 N=4097 拒绝诊断；rank4 回归保持）。
- **独立复核**：新子代理 `beam-pad-review`（provider `dsh-opencode-go` / model `beam-contributor`，只读）
  **PASS**（报告 `/tmp/free_eval/beam_pad_review/review.md`，独立探针 `probe_pad.py` **39/39 PASS**）：
  rank3 N/L、rank3 channel+N/L、rank2 有无 channel pad、Cp 对齐过渡、N=4096 上限、错误路径、
  NumPy `np.pad` 对照、ready/io_layout 元数据均通过；未发现阻断性 correctness 问题；未使用 iceman。
- **主机全量回归** `/tmp/round44_regress.log`（`OVERALL_RC=0`）：IR 35/35（6.02 s）、lowering 267/267、
  passes 29/29（25.13 s）、compile 32/32、guard 209/209（ran=209 failures=0 errors=0 skipped=0，8 s）、
  preflight 65/65（2.956 s OK）、robustness 40/40（`--no-write`）、QA 26/26（34.6 s）。
- **未触设备/ADB、无新 ELF/plan、未真机**；未改编译器规则或 waiver；只改 `_lower_pad` 与 lowering 测试。
- 同步校验（复制后）：`sha256sum` 逐文件比较 root 与 `sdk/xmnpu` 的 6 个共享文件一致；
  无 9 位占位符残留；`git status` 只包含本轮文档/同步文件（工具/测试改动已由 free-beam commit `57fd174`
  提交并合入）；`models/reports/p4_robustness.json` 未被写脏。

## 4. SDK 交付说明更新

- `sdk/xmnpu/README.md`：标题追加 Round 44 摘要；顶部新增最新小节并保留 Round 43 及之前条目。
- `sdk/xmnpu/CHANGELOG.md`：顶部新增 Round 44 小节。
- `sdk/README.md`：在 xmnpu 最新更新段前插入 Round 44 摘要；`README.md`（根）line 25 与 line 40
  追加 Round 44 条目（根 README 不进 SDK）。
- 主笔记 `notes/xmnpu-p1-pad-rank.md` 包含实现、测试、复核、回归、限制与复现命令。

## 5. 限制与残余风险

- 仅主机/离线，未真机；未做性能或大图专项压测。
- 不支持 rank-1/5、NHWC 布局、rank3/2 的 reflect/edge、非零 constant、负 pad。
- rank3/2 的 reflect 即使 pads 全 0 也会拒绝，而 rank4 零 pad reflect 走复制（本轮未改 rank4 行为）。
- rank3 channel pad 有 N≤4096 copy2d 节点上限；rank2 与 rank3/2 无 channel pad 无同类固定上限（与既有
  rank4 无 channel pad 情况类似，大型图需注意 plan 体积）。
- 限制详见主笔记 `notes/xmnpu-p1-pad-rank.md`。

## 6. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
sha256sum tools/xmnpu_lowering.py tools/test_xmnpu_lowering.py \
  notes/xmnpu-p1-pad-rank.md notes/xmnpu-toolchain-status.md \
  notes/xmnpu-v1-acceptance.md notes/xmnpu-p1-sdk-sync-20261225-pad-rank.md
sha256sum sdk/xmnpu/tools/xmnpu_lowering.py sdk/xmnpu/tools/test_xmnpu_lowering.py \
  sdk/xmnpu/notes/xmnpu-p1-pad-rank.md sdk/xmnpu/notes/xmnpu-toolchain-status.md \
  sdk/xmnpu/notes/xmnpu-v1-acceptance.md sdk/xmnpu/notes/xmnpu-p1-sdk-sync-20261225-pad-rank.md
find sdk/xmnpu -type f -printf '%s\n' | awk '{s+=$1} END{print s}'
```
