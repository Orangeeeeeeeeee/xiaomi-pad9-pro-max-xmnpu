# P4 失败路径/健壮性诊断矩阵

> 更新时间：2026-12-24（lead，Round 22；独立复核 kc-guard3 task-25 PASS）。
> `tools/test_xmnpu_robustness.py` 真实 subprocess 执行 **39 个用例**（24 个定向负例 +
> 15 个确定性 ONNX 变异 fuzz），结果 `models/reports/p4_robustness.json`
> （`ok=true`, `cases_passed=39/39`, `fuzz.cases=15/15`, seed `0x584D4E5055`）。
> 所有用例断言：非零/受控 rc、无 traceback、明确 `E_*` 错误码（有 JSON 时解析
> `error.code`）、不触设备。相较 12-22 的 23 例：新增 `--segment-report` 目录负例，
> 并把报告错误归类为 `E_REPORT`、错误/诊断 JSON 省略值为 None 的可选键。

## 1. 39 用例矩阵

| 类别 | 用例（数量） | 期望/实际 rc | 实际诊断/行为（均无 traceback） |
|---|---|---:|---|
| 模型解析 | missing file、corrupt ONNX、empty ONNX（3） | 2 / 2 | `E_MODEL_PARSE`（JSON error.code） |
| opset / 动态形状 | opset 9、动态 batch 模型（2） | 2 / 2 | `E_UNSUPPORTED_OPSET`（提示 13–17）/`E_DYNAMIC_SHAPE`（要求静态 shape） |
| 不支持的算子 / P1 缺口 | FakeOp、Sin（P1 不支持）（2） | 2/2、3/3 | FakeOp=`E_UNSUPPORTED_OP`（JSON）；Sin 走 P1 lowering `rc=3`（诊断 JSON） |
| 前端校验 | Conv bad shape、undefined tensor（ghost）、坏 shape/未知 shape key/重复 shape、default dims（6） | 2 / 2 | Conv=`E_SHAPE_INFER`；ghost=`E_SSA`；其余 shape 系列诊断报文含 `[E_SHAPE_INFER]` |
| CLI 参数 | 未知 `--out-dir`、未知 `--local-only`、非法 `--precision`（3） | 2 / 2 | argparse 用法/错误（`rc=2`，无 traceback）；无 `--out-dir`/`--local-only` 选项 |
| 精度/路径组合 | P1 + f32、`--bundle-only` 缺 dir、tileir + p0（3） | 2 / 2 | `E_DTYPE`/`[E_BUNDLE]`/`E_LOWERING`（结构化诊断） |
| 报告/设备前安全 | `--report <目录> --json`、`--segment-report <目录> --json`（2） | 2 / 2 | `E_REPORT`，stdout JSON 可解析；`error.code=E_REPORT`；可选键省略；preflight/guard 坏 plan/ELF 保持 `ok=false`、`errors=1`、`rc=1`；均未调用 adb |
| 确定性 ONNX 变异 fuzz | `trunc_50`、`trunc_75`、`drop_last_byte`、`append_ff16`、`append_zero32` + 10 个固定种子单字节 flip（15） | 2 / 2 | 13×`E_MODEL_PARSE`、1×`E_SSA`、1×`E_UNSUPPORTED_OP`；15/15 JSON 可解析、`rc∈{0,2}`、diagnostics 非空、无 null 可选键、无 traceback |

完整逐案 argv、rc、stdout/stderr head 与 JSON code 见 `models/reports/p4_robustness.json`；
测试只使用临时目录与合成 ONNX/plan/ELF，**无 adb/设备命令**。fuzz 用固定种子
`random.Random(0x584D4E5055)` 在 `valid_add` ONNX 上生成变异（5 个截断/拼接 + 10 个
字节翻转），走 `--analyze-only --precision f16 --json`；`_fuzz_case` 不是要求一定非零：
rc 允许 0（`status=analyze_only` 且 JSON 通过）或 2（`error.code` 为 `E_*` 且 diagnostics 非空），
拒绝 traceback、非 JSON、rc 其它值与可选键为 null。

## 2. 已覆盖的错误码

`E_MODEL_PARSE`、`E_UNSUPPORTED_OPSET`、`E_DYNAMIC_SHAPE`、`E_UNSUPPORTED_OP`、
`E_SHAPE_INFER`、`E_SSA`、`E_DTYPE`、`E_BUNDLE`、`E_LOWERING`、`E_INTERNAL`、`E_REPORT`；
preflight/guard 坏 plan/ELF 以 JSON `ok=false` + rc=1 报告。CLI/编译错误均清晰诊断，
无 Python traceback。

- `E_REPORT` 是 CLI/报告落盘层错误码：`--report` 与 `--segment-report` 的 OSError；
  `--json` 时错误 JSON 到 stdout，非 JSON 时 `[E_REPORT] ...` 到 stderr；已由编译 API
  （`segment_report` 传目录）测试 `test_xmnpu_compile.py:api_segment_report_dir` 断言 typed 异常。
- 错误/诊断 JSON 的 `node`/`op`/`hint` 仅在非 None 时出现（`XmnpuError.to_dict` /
  `Diagnostic.to_dict`）；有效对象不再出现这些键的 `null`。这是有意的 schema 收敛：
  消费者若严格 schema 应接受可选键缺省。
- `E_INTERNAL` 仍保留给未预期内部异常（CLI 兜底）；`E_REPORT` 不加入 `DIAGNOSTIC_CODES`
  的 12 个 IR diagnostics 表（与 `E_INTERNAL` 相同），属于 CLI/报告层 code。

## 3. 仍存在的缺口（如实记录；本轮不扩大范围）

1. **异常边界剩余**：真实内部 bug（除零、None 解引用等）仍可能落到 `E_INTERNAL`；
   本轮确定性 fuzz 只覆盖 ONNX 损坏/变异输入，未做随机 plan/ELF 变异（guard/preflight
   仅定向负例）。
2. **out_dir 报告写入仍 best-effort**：自动分段触发的 `<out_dir>/segmentation.json`
   （`xmnpu_compile.py:718-723`）和 `<out_dir>/compile_report.json`（`:1124-1129`）遇
   OSError 仍是 `except OSError: pass`（独立复核 F1；本轮非阻断、非本轮引入）；
   若 P4 要承诺“report 失败必可见”，应统一改为 `E_REPORT` 并新增用例。
3. **编译错误 + 报告落盘失败**：编译失败前写 `--report`（`:1097-1103`）失败被吞掉，
   主错误仍保留；文本（非 JSON）`--report` 失败分支仅人工验证，未进入 39 例自动化。
4. **运行期诊断**：真机 `StreamSync=10/14`、`rc=8/139` 等由 E2E/guard 报告呈现；
   本脚本不触设备，未覆盖超时/段错误等运行期故障注入的自动化回归。
5. **不重叠的 v1 范围**：非 v1 算子（Loop/NonMaxSuppression/QLinear 等）仍明确拒绝；
   int8 两整图真机 PASS 由独立 int8 证据链记录，不在本矩阵数值回归内；模型/算子正确性
   也不由本负例矩阵替代。

## 4. 复现

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_robustness.py              # 39/39 PASS；写 models/reports/p4_robustness.json
tools/mlvenv/bin/python tools/test_xmnpu_robustness.py --no-write   # 不写报告，约 24s
tools/mlvenv/bin/python tools/xmnpu_compile.py --help               # CLI 诊断入口
```

复核：`notes/xmnpu-guard-review-p4-robustness-r22.md`（150 行，sha256
`6c56e7c1787c28aea0052d9a8ae9aa51b5faae1b9e12d380912198155b34999a`），独立运行
compile 29/29、IR 34/34、robustness 39/39，无 HIGH/MEDIUM；发现均为 Low，F1/F3 已列入
上述缺口或由文档同步处理。
