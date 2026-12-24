# P4 健壮性诊断补同步（2026-12-24 16:20）

> 触发：Round 22 `tree-65740fd06fa97ecf`（P4 健壮性：`E_REPORT`、错误 JSON 去 null、
> `test_xmnpu_robustness.py` 23→39 例含 15 fuzz）；lead 实现；kc-guard3 Team task-25
> 只读独立复核 **PASS**（无 HIGH/MEDIUM，`notes/xmnpu-guard-review-p4-robustness-r22.md`）。
> 同步范围按 SDK 约定：`tools/xmnpu_*.py`、`tools/test_xmnpu_*.py`、`notes/*.md`
> （不含 artifacts/models/二进制/tmp）。**未触设备、未新增 ELF/plan、未改 guard/preflight
> 规则或 waiver。**
>
> 本轮更新 4 个工具、更新 5 篇 notes、新增 1 篇复核笔记与本同步记录；root 与 SDK
> SHA-256 一致；终版 **247 tools / 241 notes.md**（notes/ 244 文件），全 SDK
> **1,363 文件 / 296,163,129 B**（约 296.2 MB）。

## 1. 同步文件（SHA-256）

| 文件 | 字节 | SHA-256（前 16） | 动作 |
|---|---:|---|---|
| `tools/xmnpu_compile.py` | 53594 | `c303dddde70bc095` | 更新（E_REPORT + --json 错误输出） |
| `tools/xmnpu_ir.py` | 47727 | `94b02f2d0534250f` | 更新（to_dict 省略 None 可选键） |
| `tools/test_xmnpu_robustness.py` | 17473 | `ba2a3cd13a3901c7` | 更新（23→39 例、fuzz、null 检查） |
| `tools/test_xmnpu_compile.py` | 9145 | `226738503e5d5354` | 更新（API segment_report 目录断言，28→29） |
| `notes/xmnpu-p4-robustness.md` | 6180 | `04333c8a1b4d83f5` | 更新（39 例矩阵/剩余缺口） |
| `notes/xmnpu-ir-v2.md` | 33307 | `c3da5d57fb05bdb8` | 更新（§2.4 可选键省略/E_REPORT 层说明） |
| `notes/xmnpu-v1-acceptance.md` | 77618 | `a55a6ee1473be592` | 更新（§0 16:18 口径、§3.3、§3.9） |
| `notes/xmnpu-toolchain-status.md` | 164234 | `ae0360353937eaec` | 更新（§76 本轮记录） |
| `notes/xmnpu-compile-cli.md` | 4515 | `51e558dd85bbaa35` | 更新（E_REPORT/可选键说明） |
| `notes/xmnpu-guard-review-p4-robustness-r22.md` | 11226 | `6c56e7c1787c28ae` | 新增（kc-guard3 只读复核，150 行） |

同步前 root 与 SDK 文件逐字节 `cmp` 一致；范围仅上表 4 tools + 5 notes 更新与
1 篇 review 新增（另加本同步记录）。`models/reports/p4_robustness.json` 由根仓库
持有（39/39，fuzz 15/15），按约定不复制进 SDK。

## 2. 实现与验证

- `--report` 与 `--segment-report` 写 OSError → `E_REPORT`（原 `E_INTERNAL`）；`--json`
  时错误 JSON 输出 stdout（无 `--json` 时 `[E_REPORT]` stderr）。API `compile_model(...,
  segment_report=<目录>)` 抛 typed `XmnpuError.code=="E_REPORT"`。
- `Diagnostic.to_dict` / `XmnpuError.to_dict` 仅在非 None 时输出可选 `node/op/hint`；
  错误 JSON 不再有可选键 `null`。`DIAGNOSTIC_CODES` 12 个 IR 诊断码不变，`E_REPORT`
  属 CLI/报告层（同 `E_INTERNAL`）。
- `tools/test_xmnpu_robustness.py`：24 个定向负例（新增 `--segment-report` 目录）+
  15 个固定种子 `0x584D4E5055` ONNX 变异 fuzz（5 截断/拼接 + 10 单字节翻转），
  `--no-write` 实测 **39/39 PASS**（~24 s）；fuzz 全 rc=2，13 `E_MODEL_PARSE`、
  1 `E_SSA`、1 `E_UNSUPPORTED_OP`，无 traceback、JSON 可解析、无 null 可选键。
  默认运行写根 `models/reports/p4_robustness.json`（`cases_total=39`, `ok=true`,
  `fuzz.cases=15/15`）。
- 回归（2026-12-24 16:07–16:15）：compile **29/29**、IR **34/34**（5.77 s）、
  guard **209/209**、preflight **65/65**（3.089 s）、QA **26/26**（36.4 s）。
- 独立复核：kc-guard3 task-25 **PASS**（150 行 notes sha256
  `6c56e7c1787c28aea0052d9a8ae9aa51b5faae1b9e12d380912198155b34999a`）；独立运行
  compile 29/29、IR 34/34、robustness 39/39；Low 发现 F1（`<out_dir>/compile_report.json`
  与自动分段 `<out_dir>/segmentation.json` 写入仍 `except OSError: pass`，best-effort，
  非本轮引入、已在 `notes/xmnpu-p4-robustness.md` §3 记录）、F2（可选键省略是有意 schema
  收敛）、F3（旧笔记 E_INTERNAL/E_REPORT_IO 表述已同步）、F4（fuzz 不覆盖 rc=0 与
  plan/ELF 变异）。

## 3. 边界（不夸大）

仅 CLI/报告错误路径与负例容错；不改 lowering/生成内核/运行期设备协议，不改 guard/
preflight 规则/waiver；不证明随机算子组合正确性或运行期故障注入；不改变既有设备结论
（ReduceMean 单 case、Gather K>64 单窗、CT16、E1 纯 VMEM、AB2b blocker、loop8/TMA
计数循环冻结）。详见 `notes/xmnpu-p4-robustness.md`、toolchain §76、
`notes/xmnpu-v1-acceptance.md` 16:18 口径。
