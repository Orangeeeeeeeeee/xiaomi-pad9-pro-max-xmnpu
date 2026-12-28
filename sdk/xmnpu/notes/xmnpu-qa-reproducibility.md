# xmnpu QA 26/26 可复现性与夹具依赖（Q27 文档注记）

> 日期：2026-12-28（Asia/Shanghai）。性质：文档注记——记录本地 QA 26/26 的夹具依赖与当前可复现性缺口；本轮不修改代码/测试/`.gitignore`，不触设备、不 push。
> 工作区：`.worktrees/qwen_docs_fixes`，分支 `qwen/v1-docs-fixes`，基线 main `c648143`（R110 后）。
> 证据来源：Q26 文档一致性审计（`qwen/v1-docs-consistency-audit` @ `7d76bf3`）、Q21 主机侧设备验证审计（`notes/xmnpu-host-only-device-verify-audit.md`，`35ae838`）、Q24 发布说明草稿（`qwen/v1-release-notes` @ `bc06e24`）、R108–R110 同步记录、主仓/worktree 实测（2026-12-28）。
>
> 摘要：QA 26/26 入口 `artifacts/xmnpu/qa/run_local_tests.py` 被 `.gitignore:5` 忽略，干净 checkout 无法直接复现；复现依赖主工作区本地夹具（见第 3 节清单）。本注记仅记录现状与复现/清理方法，不修改 `.gitignore`、不提交夹具、不触设备、未跑测试。

## 1. 背景

- `AGENTS.md` §3 回归底线与 `README.md`/`notes/xmnpu-v1-acceptance.md` 均引用「本地 QA 26/26」；入口为 `artifacts/xmnpu/qa/run_local_tests.py`（26 项 local 模式测试，无 adb/设备，4 线程并发，日志与 `results.json` 写入 `artifacts/xmnpu/qa/`）。
- `.gitignore:5` 忽略 `artifacts/` → 该入口及其日志/结果**不随仓库分发**；干净 checkout 中不存在。
- 因此所有「QA 26/26」声明（R108–R110 同步记录、acceptance、README）都依赖主工作区的该 gitignore 路径。

## 2. 当前可复现性缺口（实测）

- Q26 在干净 worktree 实测：`artifacts/xmnpu/qa/run_local_tests.py` **不存在（MISS）**；主仓存在（2026-12-28 实测 5564 B）。
- 即：从干净 checkout 无法直接复现 26/26；QA 结果依赖主工作区本地夹具。

## 3. 夹具依赖清单（未跟踪或本地生成）

| 夹具 | 位置 | git 状态 | 用途/来源 |
|---|---|---|---|
| QA 入口与结果 | `artifacts/xmnpu/qa/`（含 `logs/`、`results.json`） | ignored（`.gitignore:5`） | QA 驱动与 26/26 结果 |
| fsr4 参考 npz | `tools/fsr4/tests/*.npz`（4 个） | ignored（`.gitignore:40`） | exactconv/fsr402 真值对比（`tools/test_xmnpu_exactconv.py` 引用） |
| 模型库 | `models/prepared/`（23 项） | ignored（`models/.gitignore`） | e2e/registry/IR 测试；可由 `models/download_models.py` 等获取 |
| golden | `models/golden/*.npz`（27 个） | ignored（`models/.gitignore` `golden/*`、`.git/info/exclude:12`） | 对比 golden |
| Python 环境 | `tools/mlvenv/` | ignored | 统一解释器（`AGENTS.md` §3） |
| 内核/tileir/mac-analysis 产物 | `artifacts/xmnpu/kernels/`、`artifacts/xmnpu/tileir/`、`artifacts/mac-analysis/kernels/` | ignored（`artifacts/`） | lowering/bundle/QA 夹具（R110 §5） |
| runner 构建产物 | `tools/npu/out/` | ignored（`.git/info/exclude:14`、`.gitignore:33`） | kgraph bundle/lifecycle 夹具（R109 §3） |

- Q21 记录（`notes/xmnpu-host-only-device-verify-audit.md`:62/:115）：QA 首跑 25/26，缺夹具 `fsr4_real_capture/r1080`，补只读链接后 26/26；该路径在当前主仓/工作区搜索未见（以 Q21 记录为准，本轮未复核其生成方式）。
- R108/R109/R110 同步记录均采用「临时只读 symlink 指向主仓夹具、跑后清理」的方式跑 QA（R109 §3：QA 26/26，36.5s；R110 §5：QA 26/26，36.1s）。

## 4. 复现方法

### 4.1 主工作区（推荐）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
export TMPDIR="/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/_tmp"   # TMPDIR 须在 /vol1 下（R109/R110 先例）
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

预期 `SUMMARY 26/26 PASS, FAILS: []`（耗时约 36s，见 R109/R110 记录）。本注记为文档任务，**本轮未执行**该命令、未触设备。

### 4.2 干净 worktree（临时 symlink 方案，必须用后清理）

1. 新建 worktree（无 `artifacts/` 与上述夹具）；
2. 将主仓 `artifacts/xmnpu/qa` 及第 3 节夹具目录以只读 symlink 链入 worktree（如 `ln -s "<主仓路径>" "<worktree 路径>"`）；
3. 运行 QA（命令同 4.1，TMPDIR 在 `/vol1` 下）；
4. **运行后清理全部 symlink**；不提交夹具/大文件/symlink 入仓库（`artifacts/` 已被 `.gitignore:5` 忽略，但 `tools/fsr4/tests/`、`models/prepared` 等也应以 `git status` 确认无新增跟踪）。

此为当前状态说明；本注记**不修改 `.gitignore`**、不提交任何夹具。

## 5. 发布前建议（后续任务，本轮不做）

- 发布说明注明：QA 26/26 依赖主工作区 `artifacts/` 与第 3 节本地夹具，干净 checkout 不可独立复核。
- 补最小夹具清单或复现脚本（如列出必需路径/生成方式），使 26/26 可从仓库独立复核——作为后续任务。
- 证据引用：Q26 P3（`7d76bf3`）、Q21 :62/:115（`35ae838`）、Q24 §2/§3（`bc06e24`）、R108–R110 同步记录 §3/§5。

## 6. 相关注记

- **P1（未改）**：`AGENTS.md:14`/`AGENTS.md:78` 浮点「≤1–2 ULP」措辞仍与 Path C 验收口径（roadmap §0/acceptance §0 的 atol/rtol 0.02/0.02）冲突，需用户授权修改；本轮不改 `AGENTS.md`。
- **P8（信息项）**：Q21 设备审计基线 `243a8f7` 已过期——`qwen/maxmin-ncl1d`/`qwen/softmax-ncl-axis2` 已由 R109 集成（`a0135b8`/`748711b`）；发布口径以 Q24 §7 与 R110 记录为准；不改 Q21 笔记。

## 7. 本注记所用校验命令（可复核）

```bash
# 在 worktree（qwen/v1-docs-fixes，基线 c648143），标准 git/ls 命令：
git ls-tree -r --name-only HEAD -- models/reports/ | grep -c 'm1_.*\.json'    # = 93
ls models/reports/m1_*.json | grep -vc '_history_'                             # = 18（非 history 主报告）
ls models/reports/m1_*.json | grep -c '_history_'                              # = 75（history/evidence 变体）
git check-ignore -v artifacts/ tools/fsr4/tests/ tools/mlvenv models/prepared  # 确认忽略规则
# doc_counts（解释器为主仓 mlvenv，gitignore 不在 worktree 内）：
"/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python" tools/xmnpu_doc_counts.py --json
```

## 8. 限制

- 本注记为文档任务：未执行测试、未触设备（无 adb/su/NPU/重启）、未 push；所有计数/路径以现有文档与主仓/worktree 实测为准（2026-12-28，main `c648143`）。
- 26/26 结果引自 R109/R110 同步记录与 Q21，本轮未重跑。

## 9. QA 夹具预检工具 `tools/xmnpu_qa_repro.py`（Q28，2026-12-28）

为让发布/评审者快速、只读地检查 QA 26/26 夹具是否齐备，新增 `tools/xmnpu_qa_repro.py`
（纯只读：不创建/修改/删除任何文件或 symlink；`--print-setup` 仅打印建议命令、不执行）。
检查 11 项（脚本 `CHECKS` 表，路径与最低要求均有代码/文档引用）：QA 驱动入口、QA 目录（可写）、
26 个测试脚本、`tools/mlvenv/bin/python`、`tools/fsr4/tests/*.npz`（实测 4 个）、
`tools/npu/out/xmnpu_kgraph_run`、`artifacts/xmnpu/kernels/`、`artifacts/mac-analysis/kernels/`、
`artifacts/xmnpu/tileir/`、`models/prepared`（实测 23 项）、`models/golden/*.npz`（实测 27 个）。
计数实测于主仓 `a67c175`（2026-12-28）；fsr4 npz 中 2 个 wgsl 文件当前代码无引用（见 §3 注记）。

```bash
# 主仓或任意仓库根（--root 默认按脚本位置推断仓库根）：
tools/mlvenv/bin/python tools/xmnpu_qa_repro.py             # 人类可读摘要（OK/MISSING+计数/期望）
tools/mlvenv/bin/python tools/xmnpu_qa_repro.py --json      # 稳定 JSON（schema "xmnpu.qa_repro.v1"）
# 干净 worktree：--fixtures-root 指向主仓夹具目录（仅只读解析，不写入）：
tools/mlvenv/bin/python tools/xmnpu_qa_repro.py --root . --fixtures-root "/vol1/1000/DeepSeek 工作区/小米Pad项目"
# 打印夹具补齐建议（只打印 ln -s/清理命令，不执行；target 为要补齐的 worktree）：
tools/mlvenv/bin/python tools/xmnpu_qa_repro.py --print-setup --target-root . --fixtures-root "/vol1/1000/DeepSeek 工作区/小米Pad项目"
# 自测（合成仓库树，不依赖真实大夹具；TMPDIR 建议在 /vol1 下，用后清理）：
tools/mlvenv/bin/python tools/test_xmnpu_qa_repro.py --smoke-main-repo
```

退出码：0=全部齐备（含经 `--fixtures-root` 只读可用，状态 `ok_via_fixtures`）；1=存在缺失/计数不足；
2=用法错误（如 `--print-setup` 缺 `--target-root`）。目录权限/读取异常记为 `error`，不崩溃。

限制与说明：

- 本工具只检查与提示，**不替代真实 QA 运行**（26/26 须实跑，命令见 §4）；也不自动补齐任何夹具。
- 夹具均被 gitignore（`artifacts/`、`tools/fsr4/tests/`、`tools/npu/out/`、`models/prepared/`、
  `models/golden/`），QA 驱动本身亦被忽略——干净 worktree 无法仅凭仓库独立复现 QA，
  须从主仓获取（优先只读 symlink、用后清理，见 §4.2 与 `--print-setup` 输出）。
- `models/prepared` 可经 `models/download_models.py`（已跟踪）获取；`models/golden` 为本地生成、无获取脚本。
- `tools/mlvenv` 为二进制环境，不可由仓库重建，只能整体 symlink；`--fixtures-root` 仅用于依赖夹具
  （artifacts/models/fsr4/npu/out/mlvenv），26 个测试脚本必须在目标 root（git 跟踪内容）。
- 本工具不修改 `.gitignore`、不提交夹具/symlink；运行后以 `git status --short` 确认无新增跟踪。