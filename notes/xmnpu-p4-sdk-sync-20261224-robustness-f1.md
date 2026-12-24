# P4 健壮性 F1 收尾补同步（2026-12-24 16:43）

> 触发：Round 23 F1 收尾（lead 实现；kc-guard3 Team task-26 只读独立复核 **PASS**，
> 无阻断）；`--out` 下 `<out_dir>/compile_report.json` 与自动分段
> `<out_dir>/segmentation.json` 写失败由 best-effort 改为 typed `E_REPORT`
> （`--json` 时错误 JSON 到 stdout，非 JSON 到 stderr）。同步范围按 SDK 约定：
> `tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`（不含 artifacts/models/
> 二进制/tmp）。**未触设备、未新增 ELF/plan、未改 guard/preflight 规则或 waiver。**
>
> 本轮更新 3 工具、4 篇 notes，新增 1 篇复核笔记与本同步记录；root 与 SDK SHA-256
> 一致；终版 **247 tools / 243 notes.md**（notes/ 246 文件），全 SDK
> **1,365 文件 / 296,184,927 B**。

## 1. 同步文件（SHA-256）

| 文件 | 字节 | SHA-256（前 16） | 动作 |
|---|---:|---|---|
| `tools/xmnpu_compile.py` | 54112 | `824dc0b4eccd7996` | 更新（out_dir compile_report / 自动 segmentation E_REPORT） |
| `tools/test_xmnpu_robustness.py` | 17867 | `3575c99885ff8fed` | 更新（39→40 例，新增 compile_report 目录负例） |
| `tools/test_xmnpu_compile.py` | 10059 | `c5d324af767a6379` | 更新（新增 API segmentation_summary_dir 断言，29→30） |
| `notes/xmnpu-p4-robustness.md` | 7109 | `2a80da796368c670` | 更新（40/40、F1 修复与残余边界） |
| `notes/xmnpu-compile-cli.md` | 4674 | `015e4c09b5647f01` | 更新（out_dir 报告/分段 E_REPORT 说明） |
| `notes/xmnpu-toolchain-status.md` | 166884 | `80e66daa63c9f616` | 更新（追加 §77） |
| `notes/xmnpu-v1-acceptance.md` | 78569 | `19890129001335d4` | 更新（§0 16:40/F1、§3.3、§3.9） |
| `notes/xmnpu-guard-review-p4-robustness-f1.md` | 8074 | `0cc25e13ff351d3d` | 新增（kc-guard3 只读复核，112 行） |

同步前 root 与 SDK 已同步文件逐字节 `cmp` 一致；范围仅上表 3 tools + 4 notes 更新与
1 篇 review 新增（另加本同步记录）。`models/reports/p4_robustness.json` 由根仓库持有
（40/40，fuzz 15/15），按约定不复制进 SDK；README/SDK README/CHANGELOG 仅根仓库或
SDK 文档层更新。

## 2. 实现与验证

- `tools/xmnpu_compile.py`：`compile_model` 的自动分段 summary 写失败（原 `except OSError:
  pass`）改为抛 `XmnpuError(E_REPORT, ...)`；CLI `<out_dir>/compile_report.json`
  写失败通过 `_emit_report_error` 输出（`--json` 时 stdout 为结构化错误 JSON、退出 2；
  文本模式 stderr）。编译失败路径的 `--report` 仍 best-effort（不覆盖主错误；F2 备注）。
- `tools/test_xmnpu_robustness.py`：40/40（25 定向 + 15 固定种子 fuzz）；新增
  `--out` 下 compile_report 目录负例；fuzz 15/15（13 `E_MODEL_PARSE`、1 `E_SSA`、
  1 `E_UNSUPPORTED_OP`），无 traceback、JSON 可解析、无 null 可选键。
- `tools/test_xmnpu_compile.py`：30/30；新增 `api_segmentation_summary_dir`
  （monkeypatch 触发 segmentation + 预建 `segmentation.json` 目录，API 抛 typed `E_REPORT`）。
- 回归（16:39–16:41）：robustness **40/40**、compile **30/30**、IR **34/34**、
  lowering **117/117**、guard **209/209**、preflight **65/65**、QA **26/26**
  （37.3 s）；`models/reports/p4_robustness.json` 重新生成 40/40。
- 独立复核：kc-guard3 Team task-26 **PASS**，无阻断（`notes/xmnpu-guard-review-p4-robustness-f1.md`
  112 行，sha256 `0cc25e13ff351d3d21db0e03fc1fba54ba8ce1dca76f0c6b5249a11c7d7f5f39`）；
  独立跑 compile 30/30、robustness 40/40、IR 34/34，手工验证 JSON/文本/`--split-nodes 1`
  的分段写失败均 rc=2/E_REPORT。非阻断备注：编译失败路径 `--report` 仍 best-effort、
  out_dir 可能残留部分产物、文本模式新增负例未自动测试。

## 3. 边界（不夸大）

仅 CLI/报告错误路径与负例容错；不改 lowering/生成内核/运行期设备协议，不改 guard/
preflight 规则或 waiver；不证明随机算子组合正确性或运行期故障注入；既有设备结论
（ReduceMean 单 case 15:14、Gather K>64 单窗 K=70、CT16 唯一单窗、E1 纯 VMEM count
0/1/2、AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN）均不变。
详见 `notes/xmnpu-p4-robustness.md`、toolchain §76–§77、`notes/xmnpu-v1-acceptance.md`
16:40 口径。
